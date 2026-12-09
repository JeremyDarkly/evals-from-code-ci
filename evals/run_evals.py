"""Run the policy agent against a dataset and gate CI on the result.

    python -m evals.run_evals --dataset evals/datasets/pr.jsonl
    python -m evals.run_evals --dataset-key policy-agent-full --variation grounded --blocking
    python -m evals.run_evals --triage --dataset evals/datasets/triage.jsonl
    python -m evals.run_evals --e2e --dataset evals/datasets/e2e.jsonl

With --triage, the rows run against the triage-agent config instead, scored on
the route it picks. See evals/triage.py.

With --e2e, each row goes through the running app's /api/chat instead (start it
with `uvicorn app.server:app`), and one evaluation covers the whole chat. See
evals/e2e.py.

Each member in the dataset is a LaunchDarkly context, so different members can
be served different variations. The script asks LaunchDarkly which
variation of the config each member gets and runs one evaluation per variation, using the
same handler and tool implementations the app uses in production.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from launchdarkly_ai_server import init_client, inspect_config, shutdown
from launchdarkly_ai_server.evaluations import (
    AIConfig,
    EvalRunResult,
    EvalTool,
    Judge,
    init_evaluations,
)

from app.agent import CONFIG_KEY, handler
from app.chat import TRIAGE_KEY
from app.members import get_member
from app.tools import TOOLS

from . import e2e, triage
from .scorers import SCORERS

EVAL_TOOLS = [
    EvalTool(key, tool["implementation"], schema=tool["schema"], description=tool["description"])
    for key, tool in TOOLS.items()
]
CRITERIA = [Judge("policy-accuracy"), Judge("policy-tool-use"), *SCORERS]


def load_rows(path: Path) -> list[dict]:
    """Read a JSONL dataset in upload shape and return inline rows in wire shape."""
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows.append(
                {
                    "input": row["input"],
                    "expectedOutput": row.get("expected_output"),
                    "variables": row.get("variables", {}),
                    "metadata": row.get("metadata", {}),
                }
            )
    return rows


async def served_variation(config_key: str, member_id: str) -> str:
    inspected = await inspect_config(config_key, get_member(member_id).context())
    if not inspected["enabled"] or not inspected["meta"]:
        raise SystemExit(f"{config_key} is off or unreachable for member {member_id}")
    return inspected["meta"]["variationKey"]


async def group_by_variation(config_key: str, rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    variations = {}
    for row in rows:
        member_id = row["variables"]["member_id"]
        if member_id not in variations:
            variations[member_id] = await served_variation(config_key, member_id)
        groups[variations[member_id]].append(row)
    return groups


def report(results: dict[str, EvalRunResult], blocking: bool, title: str = "Policy agent evals") -> str:
    passed = all(r.passed for r in results.values())
    mode = "blocking" if blocking else "advisory"
    lines = [f"## {title}: {'passed' if passed else 'failed'} ({mode})", ""]
    lines.append("| Variation | Result | Passed | Failed | Errored | Run |")
    lines.append("|---|---|---|---|---|---|")
    for variation, r in results.items():
        s = r.summary
        verdict = "pass" if r.passed else "fail"
        lines.append(
            f"| `{variation}` | {verdict} | {s.passed_rows}/{s.total_rows} | {s.failed_rows} "
            f"| {s.error_rows} | [results]({r.url}) |"
        )
    return "\n".join(lines) + "\n"


async def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="local JSONL file, sent as inline rows")
    source.add_argument("--dataset-key", help="key of a dataset stored in LaunchDarkly")
    parser.add_argument("--variation", help="variation to run a hosted dataset against")
    parser.add_argument("--blocking", action="store_true", help="exit 1 when the evaluation fails")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--triage", action="store_true", help="run the rows against the triage-agent config")
    mode.add_argument("--e2e", action="store_true", help="send each row through the running app's /api/chat")
    args = parser.parse_args()
    if args.e2e and not args.dataset:
        parser.error("--e2e needs --dataset: the end-to-end rows are local")
    if args.dataset_key and not args.variation:
        parser.error("--dataset-key needs --variation: every row of a hosted dataset runs against one variation")

    await init_client({"sdkKey": os.environ["LD_SDK_KEY"]})
    evals = init_evaluations()
    # Run keys must be unique, and a re-run of a workflow keeps its GITHUB_RUN_ID.
    run_id = "-".join(
        filter(None, [os.environ.get("GITHUB_RUN_ID"), os.environ.get("GITHUB_RUN_ATTEMPT")])
    ) or str(int(time.time()))
    try:
        if args.e2e:
            # The app picks each agent's variation per member, as it does for real
            # traffic, so one run covers every row. The OpenAI handler is there for
            # the policy-accuracy judge.
            results = {
                "chat (end to end)": await evals.run(
                    key=f"chat-e2e-{run_id}",
                    dataset=load_rows(args.dataset),
                    generation=e2e.GENERATION,
                    handlers=[e2e.handler, handler()],
                    tools=[],
                    criteria=e2e.CRITERIA,
                )
            }
            title = "Member chat evals (end to end)"
        else:
            if args.triage:
                # Triage has no tools: it only replies with the route.
                config_key, tools, criteria, title = TRIAGE_KEY, [], triage.CRITERIA, "Triage agent evals"
            else:
                config_key, tools, criteria, title = CONFIG_KEY, EVAL_TOOLS, CRITERIA, "Policy agent evals"
            if args.dataset:
                groups = await group_by_variation(config_key, load_rows(args.dataset))
            else:
                groups = {args.variation: args.dataset_key}
            results = {}
            for variation, dataset in groups.items():
                results[variation] = await evals.run(
                    key=f"{config_key}-{variation}-{run_id}",
                    dataset=dataset,
                    handler=handler(),
                    ai_config=AIConfig(config_key, variation),
                    tools=tools,
                    criteria=criteria,
                )
    finally:
        await shutdown()

    return finish(results, args.blocking, title)


def finish(results: dict[str, EvalRunResult], blocking: bool, title: str = "Policy agent evals") -> int:
    summary = report(results, blocking, title)
    print(summary)
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(step_summary, "a") as f:
            f.write(summary)
    passed = all(r.passed for r in results.values())
    return 1 if blocking and not passed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
