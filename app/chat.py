"""The member chat: a triage agent decides who answers, then hands the question off.

This is the path /api/chat serves. The config-level evals test the policy-agent
config on its own, with each dataset row supplying the prompt variables. The
end-to-end evals send each row through /api/chat instead, so they also test the
code between the agents: the route triage picks and what the policy agent is
handed.
"""

import json
import os
from typing import Any

from launchdarkly_ai_server import config

from .agent import CONFIG_KEY, handler
from .members import Member
from .tools import TOOL_HANDLERS

TRIAGE_KEY = os.environ.get("LD_TRIAGE_CONFIG_KEY", "triage-agent")
ROUTES = ("policy", "member_services")
MEMBER_SERVICES_REPLY = (
    "I can answer questions about your plan's coverage and costs. For anything else, "
    "call ToggleHealth Member Services at 1-800-555-0199."
)


def parse_route(response: str) -> str:
    """Read the route from the triage agent's JSON reply.

    Anything unreadable goes to Member Services, so a malformed triage reply
    never reaches the policy agent.
    """
    try:
        route = json.loads(response).get("route")
    except (ValueError, AttributeError):
        return "member_services"
    return route if route in ROUTES else "member_services"


def policy_variables(member: Member) -> dict[str, str]:
    """The prompt variables the policy agent needs: its prompt and its tool call
    both use member_id."""
    return {"member_id": member.member_id}


def agent_step(config_key: str, result: Any, received: str, variables: dict[str, str]) -> dict[str, Any]:
    """One trace entry: which config ran, the variation it was served, and what it was handed."""
    track = result.track_data or {}
    return {
        "config": config_key,
        "variation": track.get("variationKey", ""),
        "received": received,
        "variables": variables,
    }


async def chat(message: str, member: Member, include_trace: bool = False) -> dict[str, Any]:
    context = member.context()
    triage = await config(key=TRIAGE_KEY, handler=handler()).invoke(message, context)
    route = parse_route(triage.response)
    trace = {"route": route, "agents": [agent_step(TRIAGE_KEY, triage, message, {})]}

    if route == "policy":
        variables = policy_variables(member)
        policy = await config(key=CONFIG_KEY, handler=handler(), tool_handlers=TOOL_HANDLERS).invoke(
            message, context, variables=variables
        )
        answer = policy.response
        trace["agents"].append(agent_step(CONFIG_KEY, policy, message, variables))
    else:
        answer = MEMBER_SERVICES_REPLY

    body: dict[str, Any] = {"answer": answer}
    if include_trace:
        body["trace"] = trace
    return body
