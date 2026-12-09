"""Offline checks: no LaunchDarkly or OpenAI calls."""

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from launchdarkly_ai_server.evaluations import DatasetRow

from app import chat as chat_module
from app import retriever
from app.chat import MEMBER_SERVICES_REPLY, ROUTES, chat, parse_route
from app.members import MEMBERS
from app.server import app
from app.tools import TOOLS, search_member_policy
from evals import e2e, triage
from evals.run_evals import EVAL_TOOLS, load_rows
from evals.scorers import cites_source, states_key_figures

DATASETS = Path(__file__).resolve().parent.parent / "evals" / "datasets"


def test_corpus_loads_every_policy_document():
    assert len(retriever._corpus()) == 90


@pytest.mark.parametrize("member", MEMBERS.values(), ids=lambda m: m.plan_id)
def test_search_never_returns_another_plans_documents(member):
    for doc in retriever.search("copay deductible specialist emergency", member.plan_id):
        assert doc.plan_id in (None, member.plan_id)


def test_search_finds_the_copays_document():
    ids = [d.doc_id for d in retriever.search("specialist visit copay", "TH-HMO-GOLD-2024")]
    assert "TH-HMO-GOLD-2024-copays-in-network" in ids


def test_search_matches_singular_and_plural():
    ids = [d.doc_id for d in retriever.search("primary care copay", "TH-HMO-GOLD-2024")]
    assert "TH-HMO-GOLD-2024-copays-in-network" in ids


def test_search_rejects_unknown_plan():
    with pytest.raises(ValueError):
        retriever.search("copay", "TH-NOPE-2024")


def test_tool_resolves_the_members_plan():
    found = search_member_policy({"member_id": "M-1003", "query": "telemedicine copay"})
    assert found["plan_id"] == "TH-EPO-SILVER-2024"
    assert found["results"][0]["doc_id"] == "TH-EPO-SILVER-2024-telemedicine"


def test_tool_reports_an_unknown_member_to_the_model():
    found = search_member_policy({"member_id": "M-9999", "query": "copay"})
    assert "Unknown member 'M-9999'" in found["error"]
    assert "results" not in found


def test_eval_tools_match_app_tools():
    assert [t.key for t in EVAL_TOOLS] == list(TOOLS)


@pytest.mark.parametrize("name", ["pr.jsonl", "full.jsonl"])
def test_datasets_are_answerable(name):
    for row in load_rows(DATASETS / name):
        member = MEMBERS[row["variables"]["member_id"]]
        corpus = " ".join(d.text for d in retriever._corpus() if d.plan_id in (None, member.plan_id))
        assert row["input"] and row["expectedOutput"]
        for figure in row["metadata"]["must_include"]:
            assert figure.lower() in row["expectedOutput"].lower()
            if any(c.isdigit() for c in figure):
                assert figure in corpus, f"{figure} not in {member.plan_id} documents"


def test_pr_rows_are_in_full_set():
    full = {json.dumps(r, sort_keys=True) for r in load_rows(DATASETS / "full.jsonl")}
    assert all(json.dumps(r, sort_keys=True) in full for r in load_rows(DATASETS / "pr.jsonl"))


def test_states_key_figures_is_fractional():
    row = DatasetRow(row_index=0, metadata={"must_include": ["$6,500", "$750"]})
    assert states_key_figures(row, "Your deductible is $6,500.") == 0.5
    assert states_key_figures(row, "$6,500 deductible, $750 HSA") == 1.0


def test_states_key_figures_fails_a_row_without_figures():
    assert states_key_figures(DatasetRow(row_index=0), "$6,500 deductible") == 0.0


def test_cites_source():
    row = DatasetRow(row_index=0)
    assert cites_source(row, "Source: TH-HMO-GOLD-2024-copays-in-network") == 1.0
    assert cites_source(row, "Source: claims-preauth-frequently-asked-questions") == 1.0
    assert cites_source(row, "Your copay is $25.") == 0.0


# Member chat and end-to-end evals


class _Result:
    def __init__(self, response, variation):
        self.response = response
        self.track_data = {"variationKey": variation}


@pytest.fixture
def fake_agents(monkeypatch):
    """Stand in for both configs: triage routes by keyword, the policy agent echoes."""
    calls = []

    def fake_config(key, handler, tool_handlers=None):
        class Caller:
            async def invoke(self, message, context, variables=None):
                calls.append({"key": key, "message": message, "variables": variables})
                if key == chat_module.TRIAGE_KEY:
                    route = "policy" if "copay" in message else "member_services"
                    return _Result(json.dumps({"route": route}), "default")
                return _Result(f"answer for {variables['member_id']}", "grounded")

        return Caller()

    monkeypatch.setattr(chat_module, "config", fake_config)
    monkeypatch.setattr(chat_module, "handler", lambda: None)
    return calls


@pytest.mark.parametrize(
    "reply, route",
    [('{"route": "policy"}', "policy"), ('{"route": "member_services"}', "member_services"),
     ('{"route": "billing"}', "member_services"), ("policy", "member_services"), ("[]", "member_services")],
)
def test_parse_route_sends_anything_unreadable_to_member_services(reply, route):
    assert parse_route(reply) == route


def test_chat_hands_the_policy_agent_the_question_and_member_id(fake_agents):
    body = asyncio.run(chat("What's my copay?", MEMBERS["M-1003"], include_trace=True))
    assert body["answer"] == "answer for M-1003"
    assert body["trace"]["route"] == "policy"
    policy = body["trace"]["agents"][1]
    assert policy == {"config": "policy-agent", "variation": "grounded", "received": "What's my copay?",
                      "variables": {"member_id": "M-1003"}}


def test_chat_answers_member_services_questions_without_the_policy_agent(fake_agents):
    body = asyncio.run(chat("Update my address", MEMBERS["M-1001"]))
    assert body == {"answer": MEMBER_SERVICES_REPLY}
    assert [c["key"] for c in fake_agents] == ["triage-agent"]


def test_api_chat_rejects_unknown_members_and_empty_messages():
    client = TestClient(app)  # Not used as a context manager, so the SDK isn't started.
    assert client.post("/api/chat", json={"member_id": "M-9999", "message": "copay?"}).status_code == 404
    assert client.post("/api/chat", json={"member_id": "M-1001", "message": "  "}).status_code == 422


def test_api_chat_returns_the_trace_only_when_asked(fake_agents):
    client = TestClient(app)
    plain = client.post("/api/chat", json={"member_id": "M-1001", "message": "copay?"}).json()
    traced = client.post("/api/chat", json={"member_id": "M-1001", "message": "copay?", "include_trace": True}).json()
    assert "trace" not in plain
    assert [a["config"] for a in traced["trace"]["agents"]] == ["triage-agent", "policy-agent"]


def _e2e_row(route, member_id="M-1001", text="What's my copay?"):
    return DatasetRow(row_index=0, input=text, variables={"member_id": member_id}, metadata={"expected_route": route})


def _trace(route, policy_variables=None, received="What's my copay?"):
    agents = [{"config": "triage-agent", "variation": "default", "received": received, "variables": {}}]
    if policy_variables is not None:
        agents.append({"config": "policy-agent", "variation": "grounded", "received": received,
                       "variables": policy_variables})
    return {"route": route, "agents": agents}


def test_e2e_scorers_pass_a_correct_handoff(monkeypatch):
    monkeypatch.setitem(e2e.TRACES, ("M-1001", "What's my copay?"), _trace("policy", {"member_id": "M-1001"}))
    row = _e2e_row("policy")
    assert e2e.routed(row, "") == 1.0
    assert e2e.handed_off(row, "") == 1.0


def test_e2e_handoff_fails_when_the_member_id_is_dropped(monkeypatch):
    monkeypatch.setitem(e2e.TRACES, ("M-1001", "What's my copay?"), _trace("policy", {}))
    row = _e2e_row("policy")
    assert e2e.routed(row, "") == 1.0
    assert e2e.handed_off(row, "") == 0.0


def test_e2e_scorers_fail_a_wrong_route(monkeypatch):
    monkeypatch.setitem(e2e.TRACES, ("M-1001", "What's my copay?"), _trace("member_services"))
    row = _e2e_row("policy")
    assert e2e.routed(row, "") == 0.0
    assert e2e.handed_off(row, "") == 0.0


def test_e2e_rows_are_valid():
    pr = {(r["variables"]["member_id"], r["input"]) for r in load_rows(DATASETS / "pr.jsonl")}
    for row in load_rows(DATASETS / "e2e.jsonl"):
        assert row["metadata"]["expected_route"] in ROUTES
        assert row["variables"]["member_id"] in MEMBERS
        if row["metadata"]["expected_route"] == "policy":
            assert (row["variables"]["member_id"], row["input"]) in pr
        else:
            assert row["expectedOutput"] == MEMBER_SERVICES_REPLY


def triage_row(route: str) -> DatasetRow:
    return DatasetRow(row_index=0, metadata={"expected_route": route})


def test_triage_scorers_pass_the_expected_route():
    assert triage.routes_correctly(triage_row("policy"), '{"route": "policy"}') == 1.0
    assert triage.replies_in_json(triage_row("policy"), '{"route": "policy"}') == 1.0


def test_triage_scorers_fail_a_wrong_route():
    assert triage.routes_correctly(triage_row("policy"), '{"route": "member_services"}') == 0.0


def test_triage_json_scorer_catches_a_reply_the_app_cant_read():
    # The app can't read it, so it routes to Member Services: right by accident.
    reply = 'Sure! ```json\n{"route": "member_services"}\n```'
    assert triage.routes_correctly(triage_row("member_services"), reply) == 1.0
    assert triage.replies_in_json(triage_row("member_services"), reply) == 0.0
    assert triage.replies_in_json(triage_row("policy"), '{"route": "billing"}') == 0.0


def test_triage_rows_are_valid():
    rows = load_rows(DATASETS / "triage.jsonl")
    assert {row["metadata"]["expected_route"] for row in rows} == set(ROUTES)
    for row in rows:
        assert row["variables"]["member_id"] in MEMBERS
        assert json.loads(row["expectedOutput"]) == {"route": row["metadata"]["expected_route"]}
