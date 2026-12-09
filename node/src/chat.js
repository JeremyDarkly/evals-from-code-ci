/**
 * The member chat: a triage agent decides who answers, then hands the question off.
 *
 * This is the path /api/chat serves. The config-level evals test the policy-agent
 * config on its own, with each dataset row supplying the prompt variables. The
 * end-to-end evals send each row through /api/chat instead, so they also test the
 * code between the agents: the route triage picks and what the policy agent is
 * handed.
 */

import { config } from '@launchdarkly/ai-node';

import { CONFIG_KEY, handler } from './agent.js';
import { TOOL_HANDLERS } from './tools.js';

export const TRIAGE_KEY = process.env.LD_TRIAGE_CONFIG_KEY ?? 'triage-agent';
export const ROUTES = ['policy', 'member_services'];
export const MEMBER_SERVICES_REPLY =
  "I can answer questions about your plan's coverage and costs. For anything else, " +
  'call ToggleHealth Member Services at 1-800-555-0199.';

/**
 * Read the route from the triage agent's JSON reply.
 *
 * Anything unreadable goes to Member Services, so a malformed triage reply
 * never reaches the policy agent.
 */
export function parseRoute(response) {
  let route;
  try {
    route = JSON.parse(response)?.route;
  } catch {
    return 'member_services';
  }
  return ROUTES.includes(route) ? route : 'member_services';
}

/** The prompt variables the policy agent needs: its prompt and its tool call both use member_id. */
export function policyVariables(member) {
  return { member_id: member.memberId };
}

/** One trace entry: which config ran, the variation it was served, and what it was handed. */
function agentStep(configKey, result, received, variables) {
  return { config: configKey, variation: result.trackData?.variationKey ?? '', received, variables };
}

/** Invoke one config the way production does. Tests pass their own `invoke`. */
async function invokeConfig(key, message, context, variables) {
  const toolHandlers = key === CONFIG_KEY ? TOOL_HANDLERS : undefined;
  return config({ key, handler: handler(), toolHandlers }).invoke(message, context, variables);
}

export async function chat(message, member, { includeTrace = false, invoke = invokeConfig } = {}) {
  const context = member.context();
  const triage = await invoke(TRIAGE_KEY, message, context, undefined);
  const route = parseRoute(triage.response);
  const trace = { route, agents: [agentStep(TRIAGE_KEY, triage, message, {})] };

  let answer = MEMBER_SERVICES_REPLY;
  if (route === 'policy') {
    const variables = policyVariables(member);
    const policy = await invoke(CONFIG_KEY, message, context, variables);
    answer = policy.response;
    trace.agents.push(agentStep(CONFIG_KEY, policy, message, variables));
  }

  return includeTrace ? { answer, trace } : { answer };
}
