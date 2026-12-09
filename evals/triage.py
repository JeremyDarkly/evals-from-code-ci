"""Config-level evals for the triage agent: does it send each message to the right place?

Like the policy-agent evals, these run the triage-agent config on its own, one
evaluation per served variation, so a prompt or model change to triage gets its
own result. The end-to-end evals in e2e.py check routing too, but only as one
step of the whole chat.
"""

import json

from launchdarkly_ai_server.evaluations import DatasetRow, Scorer

from app.chat import ROUTES, parse_route


def routes_correctly(row: DatasetRow, output: str | None) -> float:
    """1.0 when the app would send this reply where the row expects."""
    return 1.0 if parse_route(output or "") == (row.metadata or {}).get("expected_route") else 0.0


def replies_in_json(_row: DatasetRow, output: str | None) -> float:
    """1.0 when the reply is the bare JSON the app reads.

    The app sends anything it can't read to Member Services, so a reply wrapped
    in prose or a code fence still scores as a correct route on a Member
    Services row. This scorer catches it there.
    """
    try:
        reply = json.loads(output or "")
    except ValueError:
        return 0.0
    return 1.0 if isinstance(reply, dict) and reply.get("route") in ROUTES else 0.0


CRITERIA = [
    Scorer("routes-correctly", routes_correctly),
    Scorer("replies-in-json", replies_in_json),
]
