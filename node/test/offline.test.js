// Offline checks: no LaunchDarkly or OpenAI calls.

import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';

import { handedOff, routed, TRACES } from '../evals/e2e.js';
import { EVAL_TOOLS, loadRows } from '../evals/runEvals.js';
import { citesSource, statesKeyFigures } from '../evals/scorers.js';
import { repliesInJson, routesCorrectly } from '../evals/triage.js';
import { chat, MEMBER_SERVICES_REPLY, parseRoute, ROUTES, TRIAGE_KEY } from '../src/chat.js';
import { getMember, MEMBERS } from '../src/members.js';
import { loadCorpus, search } from '../src/retriever.js';
import { handle } from '../src/server.js';
import { searchMemberPolicy, TOOLS } from '../src/tools.js';

const dataset = (name) => fileURLToPath(new URL(`../../evals/datasets/${name}`, import.meta.url));

test('corpus loads every policy document', () => {
  assert.equal(loadCorpus().length, 90);
});

for (const member of MEMBERS.values()) {
  test(`search never returns another plan's documents: ${member.planId}`, () => {
    for (const doc of search('copay deductible specialist emergency', member.planId)) {
      assert.ok(doc.planId === null || doc.planId === member.planId);
    }
  });
}

test('search finds the copays document', () => {
  const ids = search('specialist visit copay', 'TH-HMO-GOLD-2024').map((d) => d.docId);
  assert.ok(ids.includes('TH-HMO-GOLD-2024-copays-in-network'));
});

test('search matches singular and plural', () => {
  const ids = search('primary care copay', 'TH-HMO-GOLD-2024').map((d) => d.docId);
  assert.ok(ids.includes('TH-HMO-GOLD-2024-copays-in-network'));
});

test('search rejects unknown plan', () => {
  assert.throws(() => search('copay', 'TH-NOPE-2024'));
});

test("tool resolves the member's plan", () => {
  const found = searchMemberPolicy({ member_id: 'M-1003', query: 'telemedicine copay' });
  assert.equal(found.plan_id, 'TH-EPO-SILVER-2024');
  assert.equal(found.results[0].doc_id, 'TH-EPO-SILVER-2024-telemedicine');
});

test('tool reports an unknown member to the model', () => {
  const found = searchMemberPolicy({ member_id: 'M-9999', query: 'copay' });
  assert.match(found.error, /Unknown member 'M-9999'/);
  assert.equal(found.results, undefined);
});

test('eval tools match app tools', () => {
  assert.deepEqual(
    EVAL_TOOLS.map((t) => t.key),
    Object.keys(TOOLS),
  );
});

for (const name of ['pr.jsonl', 'full.jsonl']) {
  test(`dataset is answerable: ${name}`, () => {
    for (const row of loadRows(dataset(name))) {
      const member = MEMBERS.get(row.variables.member_id);
      const corpus = loadCorpus()
        .filter((d) => d.planId === null || d.planId === member.planId)
        .map((d) => d.text)
        .join(' ');
      assert.ok(row.input && row.expectedOutput);
      for (const figure of row.metadata.must_include) {
        assert.ok(row.expectedOutput.toLowerCase().includes(figure.toLowerCase()));
        if (/\d/.test(figure)) assert.ok(corpus.includes(figure), `${figure} not in ${member.planId} documents`);
      }
    }
  });
}

test('PR rows are in the full set', () => {
  const full = new Set(loadRows(dataset('full.jsonl')).map((r) => JSON.stringify(r)));
  for (const row of loadRows(dataset('pr.jsonl'))) assert.ok(full.has(JSON.stringify(row)));
});

test('states-key-figures is fractional', () => {
  const row = { metadata: { must_include: ['$6,500', '$750'] } };
  assert.equal(statesKeyFigures(row, 'Your deductible is $6,500.'), 0.5);
  assert.equal(statesKeyFigures(row, '$6,500 deductible, $750 HSA'), 1);
});

test('states-key-figures fails a row without figures', () => {
  assert.equal(statesKeyFigures({}, '$6,500 deductible'), 0);
});

test('cites-source', () => {
  assert.equal(citesSource({}, 'Source: TH-HMO-GOLD-2024-copays-in-network'), 1);
  assert.equal(citesSource({}, 'Source: claims-preauth-frequently-asked-questions'), 1);
  assert.equal(citesSource({}, 'Your copay is $25.'), 0);
});

// Member chat and end-to-end evals

/** Stand in for both configs: triage routes by keyword, the policy agent echoes. */
function fakeAgents() {
  const calls = [];
  const invoke = async (key, message, _context, variables) => {
    calls.push({ key, message, variables });
    if (key === TRIAGE_KEY) {
      const route = message.includes('copay') ? 'policy' : 'member_services';
      return { response: JSON.stringify({ route }), trackData: { variationKey: 'default' } };
    }
    return { response: `answer for ${variables.member_id}`, trackData: { variationKey: 'grounded' } };
  };
  return { calls, invoke };
}

for (const [reply, route] of [
  ['{"route": "policy"}', 'policy'],
  ['{"route": "member_services"}', 'member_services'],
  ['{"route": "billing"}', 'member_services'],
  ['policy', 'member_services'],
  ['[]', 'member_services'],
]) {
  test(`parseRoute(${reply}) is ${route}`, () => {
    assert.equal(parseRoute(reply), route);
  });
}

test('chat hands the policy agent the question and member ID', async () => {
  const { invoke } = fakeAgents();
  const body = await chat("What's my copay?", getMember('M-1003'), { includeTrace: true, invoke });
  assert.equal(body.answer, 'answer for M-1003');
  assert.equal(body.trace.route, 'policy');
  assert.deepEqual(body.trace.agents[1], {
    config: 'policy-agent',
    variation: 'grounded',
    received: "What's my copay?",
    variables: { member_id: 'M-1003' },
  });
});

test('chat answers member services questions without the policy agent', async () => {
  const { calls, invoke } = fakeAgents();
  const body = await chat('Update my address', getMember('M-1001'), { invoke });
  assert.deepEqual(body, { answer: MEMBER_SERVICES_REPLY });
  assert.deepEqual(
    calls.map((c) => c.key),
    ['triage-agent'],
  );
});

/** Call the server's request handler with a fake request and capture the response. */
async function request(method, url, body, chatFn) {
  const req = Object.assign(
    (async function* () {
      if (body !== undefined) yield Buffer.from(JSON.stringify(body));
    })(),
    { method, url },
  );
  let status;
  let text;
  const res = { writeHead: (s) => (status = s), end: (t) => (text = t) };
  await handle(req, res, { chatFn });
  return { status, body: JSON.parse(text) };
}

test('/api/chat rejects unknown members and empty messages', async () => {
  assert.equal((await request('POST', '/api/chat', { member_id: 'M-9999', message: 'copay?' })).status, 404);
  assert.equal((await request('POST', '/api/chat', { member_id: 'M-1001', message: '  ' })).status, 422);
});

test('/api/chat returns the trace only when asked', async () => {
  const { invoke } = fakeAgents();
  const chatFn = (message, member, options) => chat(message, member, { ...options, invoke });
  const plain = await request('POST', '/api/chat', { member_id: 'M-1001', message: 'copay?' }, chatFn);
  const traced = await request(
    'POST',
    '/api/chat',
    { member_id: 'M-1001', message: 'copay?', include_trace: true },
    chatFn,
  );
  assert.equal(plain.body.trace, undefined);
  assert.deepEqual(
    traced.body.trace.agents.map((a) => a.config),
    ['triage-agent', 'policy-agent'],
  );
});

const e2eRow = (route) => ({
  rowIndex: 0,
  input: "What's my copay?",
  expectedOutput: null,
  variables: { member_id: 'M-1001' },
  metadata: { expected_route: route },
});

function setTrace(route, policyVariables) {
  const agents = [{ config: 'triage-agent', variation: 'default', received: "What's my copay?", variables: {} }];
  if (policyVariables) {
    agents.push({ config: 'policy-agent', variation: 'grounded', received: "What's my copay?", variables: policyVariables });
  }
  TRACES.clear();
  TRACES.set(JSON.stringify(['M-1001', "What's my copay?"]), { route, agents });
}

test('e2e scorers pass a correct handoff', () => {
  setTrace('policy', { member_id: 'M-1001' });
  assert.equal(routed(e2eRow('policy')), 1);
  assert.equal(handedOff(e2eRow('policy')), 1);
});

test('e2e handoff fails when the member ID is dropped', () => {
  setTrace('policy', {});
  assert.equal(routed(e2eRow('policy')), 1);
  assert.equal(handedOff(e2eRow('policy')), 0);
});

test('e2e scorers fail a wrong route', () => {
  setTrace('member_services');
  assert.equal(routed(e2eRow('policy')), 0);
  assert.equal(handedOff(e2eRow('policy')), 0);
});

test('e2e rows are valid', () => {
  const pr = new Set(loadRows(dataset('pr.jsonl')).map((r) => JSON.stringify([r.variables.member_id, r.input])));
  for (const row of loadRows(dataset('e2e.jsonl'))) {
    assert.ok(ROUTES.includes(row.metadata.expected_route));
    assert.ok(MEMBERS.has(row.variables.member_id));
    if (row.metadata.expected_route === 'policy') {
      assert.ok(pr.has(JSON.stringify([row.variables.member_id, row.input])));
    } else {
      assert.equal(row.expectedOutput, MEMBER_SERVICES_REPLY);
    }
  }
});

const triageRow = (route) => ({ rowIndex: 0, metadata: { expected_route: route } });

test('triage scorers pass the expected route', () => {
  assert.equal(routesCorrectly(triageRow('policy'), '{"route": "policy"}'), 1);
  assert.equal(repliesInJson(triageRow('policy'), '{"route": "policy"}'), 1);
});

test('triage scorers fail a wrong route', () => {
  assert.equal(routesCorrectly(triageRow('policy'), '{"route": "member_services"}'), 0);
});

test("triage JSON scorer catches a reply the app can't read", () => {
  // The app can't read it, so it routes to Member Services: right by accident.
  const reply = 'Sure! ```json\n{"route": "member_services"}\n```';
  assert.equal(routesCorrectly(triageRow('member_services'), reply), 1);
  assert.equal(repliesInJson(triageRow('member_services'), reply), 0);
  assert.equal(repliesInJson(triageRow('policy'), '{"route": "billing"}'), 0);
});

test('triage rows are valid', () => {
  const rows = loadRows(dataset('triage.jsonl'));
  assert.deepEqual(new Set(rows.map((r) => r.metadata.expected_route)), new Set(ROUTES));
  for (const row of rows) {
    assert.ok(MEMBERS.has(row.variables.member_id));
    assert.deepEqual(JSON.parse(row.expectedOutput), { route: row.metadata.expected_route });
  }
});
