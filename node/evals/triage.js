/**
 * Config-level evals for the triage agent: does it send each message to the right place?
 *
 * Like the policy-agent evals, these run the triage-agent config on its own, one
 * evaluation per served variation, so a prompt or model change to triage gets its
 * own result. The end-to-end evals in e2e.js check routing too, but only as one
 * step of the whole chat.
 */

import { Scorer } from '@launchdarkly/ai-node';

import { parseRoute, ROUTES } from '../src/chat.js';

/** 1 when the app would send this reply where the row expects. */
export function routesCorrectly(row, output) {
  return parseRoute(output ?? '') === row.metadata?.expected_route ? 1 : 0;
}

/**
 * 1 when the reply is the bare JSON the app reads.
 *
 * The app sends anything it can't read to Member Services, so a reply wrapped
 * in prose or a code fence still scores as a correct route on a Member
 * Services row. This scorer catches it there.
 */
export function repliesInJson(_row, output) {
  let reply;
  try {
    reply = JSON.parse(output ?? '');
  } catch {
    return 0;
  }
  return reply !== null && typeof reply === 'object' && ROUTES.includes(reply.route) ? 1 : 0;
}

export const CRITERIA = [new Scorer('routes-correctly', routesCorrectly), new Scorer('replies-in-json', repliesInJson)];
