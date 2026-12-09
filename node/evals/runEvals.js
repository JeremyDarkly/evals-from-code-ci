/**
 * Run the policy agent against a dataset and gate CI on the result.
 *
 *   npm run evals -- --dataset ../evals/datasets/pr.jsonl
 *   npm run evals -- --dataset-key policy-agent-full --variation grounded --blocking
 *   npm run evals -- --triage --dataset ../evals/datasets/triage.jsonl
 *   npm run evals -- --e2e --dataset ../evals/datasets/e2e.jsonl
 *
 * With --triage, the rows run against the triage-agent config instead, scored on
 * the route it picks. See evals/triage.js.
 *
 * With --e2e, each row goes through the running app's /api/chat instead (start it
 * with `npm run server`), and one evaluation covers the whole chat. See
 * evals/e2e.js.
 *
 * Each member in the dataset is a LaunchDarkly context, so different members can
 * be served different variations. The script asks LaunchDarkly which
 * variation of the config each member gets and runs one evaluation per variation, using the
 * same handler and tool implementations the app uses in production.
 */

import { appendFileSync, readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

import { EvalTool, initClient, initEvaluations, inspectConfig, Judge, shutdown } from '@launchdarkly/ai-node';

import { CONFIG_KEY, handler } from '../src/agent.js';
import { TRIAGE_KEY } from '../src/chat.js';
import { isMain, loadEnv } from '../src/env.js';
import { getMember } from '../src/members.js';
import { TOOLS } from '../src/tools.js';
import * as e2e from './e2e.js';
import { SCORERS } from './scorers.js';
import * as triage from './triage.js';

export const EVAL_TOOLS = Object.entries(TOOLS).map(
  ([key, tool]) => new EvalTool(key, tool.implementation, tool.schema, tool.description),
);
const CRITERIA = [new Judge('policy-accuracy'), new Judge('policy-tool-use'), ...SCORERS];

/** Read a JSONL dataset in upload shape and return inline rows in wire shape. */
export function loadRows(path) {
  return readFileSync(path, 'utf8')
    .split('\n')
    .filter((line) => line.trim())
    .map((line) => {
      const row = JSON.parse(line);
      return {
        input: row.input,
        expectedOutput: row.expected_output,
        variables: row.variables ?? {},
        metadata: row.metadata ?? {},
      };
    });
}

async function servedVariation(configKey, memberId) {
  const inspected = await inspectConfig(configKey, getMember(memberId).context());
  if (!inspected.enabled || !inspected.meta) {
    throw new Error(`${configKey} is off or unreachable for member ${memberId}`);
  }
  return inspected.meta.variationKey;
}

async function groupByVariation(configKey, rows) {
  const groups = new Map();
  const variations = new Map();
  for (const row of rows) {
    const memberId = row.variables.member_id;
    if (!variations.has(memberId)) variations.set(memberId, await servedVariation(configKey, memberId));
    const variation = variations.get(memberId);
    if (!groups.has(variation)) groups.set(variation, []);
    groups.get(variation).push(row);
  }
  return groups;
}

function report(results, blocking, title = 'Policy agent evals') {
  const passed = [...results.values()].every((r) => r.passed);
  const lines = [
    `## ${title} (Node.js): ${passed ? 'passed' : 'failed'} (${blocking ? 'blocking' : 'advisory'})`,
    '',
    '| Variation | Result | Passed | Failed | Errored | Run |',
    '|---|---|---|---|---|---|',
  ];
  for (const [variation, r] of results) {
    const s = r.summary;
    lines.push(
      `| \`${variation}\` | ${r.passed ? 'pass' : 'fail'} | ${s.passedRows}/${s.totalRows} | ${s.failedRows} ` +
        `| ${s.errorRows} | [results](${r.url}) |`,
    );
  }
  return `${lines.join('\n')}\n`;
}

async function main() {
  loadEnv();
  const { values: args } = parseArgs({
    options: {
      dataset: { type: 'string' },
      'dataset-key': { type: 'string' },
      variation: { type: 'string' },
      blocking: { type: 'boolean', default: false },
      triage: { type: 'boolean', default: false },
      e2e: { type: 'boolean', default: false },
    },
  });
  if (args.triage && args.e2e) throw new Error('Pass at most one of --triage and --e2e');
  if (args.e2e && !args.dataset) throw new Error('--e2e needs --dataset: the end-to-end rows are local');
  if (Boolean(args.dataset) === Boolean(args['dataset-key'])) {
    throw new Error('Pass exactly one of --dataset and --dataset-key');
  }
  if (args['dataset-key'] && !args.variation) {
    throw new Error('--dataset-key needs --variation: every row of a hosted dataset runs against one variation');
  }

  await initClient({ sdkKey: process.env.LD_SDK_KEY });
  const evals = initEvaluations();
  // Run keys must be unique, and a re-run of a workflow keeps its GITHUB_RUN_ID.
  const runId =
    [process.env.GITHUB_RUN_ID, process.env.GITHUB_RUN_ATTEMPT].filter(Boolean).join('-') ||
    String(Math.floor(Date.now() / 1000));
  const results = new Map();
  let title = 'Policy agent evals';
  try {
    if (args.e2e) {
      // The app picks each agent's variation per member, as it does for real
      // traffic, so one run covers every row. The OpenAI handler is there for
      // the policy-accuracy judge.
      title = 'Member chat evals (end to end)';
      results.set(
        'chat (end to end)',
        await evals.run({
          key: `chat-e2e-node-${runId}`,
          dataset: loadRows(args.dataset),
          generation: e2e.GENERATION,
          handlers: [e2e.handler, handler()],
          tools: [],
          criteria: e2e.CRITERIA,
        }),
      );
    } else {
      // Triage has no tools: it only replies with the route.
      const [configKey, tools, criteria] = args.triage
        ? [TRIAGE_KEY, [], triage.CRITERIA]
        : [CONFIG_KEY, EVAL_TOOLS, CRITERIA];
      if (args.triage) title = 'Triage agent evals';
      const groups = args.dataset
        ? await groupByVariation(configKey, loadRows(args.dataset))
        : new Map([[args.variation, args['dataset-key']]]);

      for (const [variation, dataset] of groups) {
        results.set(
          variation,
          await evals.run({
            key: `${configKey}-${variation}-node-${runId}`,
            dataset,
            handler: handler(),
            aiConfig: { key: configKey, variation },
            tools,
            criteria,
          }),
        );
      }
    }
  } finally {
    await shutdown();
  }

  const summary = report(results, args.blocking, title);
  console.log(summary);
  if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, summary);
  const passed = [...results.values()].every((r) => r.passed);
  return args.blocking && !passed ? 1 : 0;
}

if (isMain(import.meta.url)) {
  process.exitCode = await main();
}
