/**
 * The HTTP API for the member chat.
 *
 *   npm run server
 *
 * POST /api/chat with {"member_id": "M-1001", "message": "..."}. Add
 * "include_trace": true to also get which agents ran, the variation each was
 * served, and what each was handed. The end-to-end evals use the trace; the app
 * leaves it off.
 */

import { createServer } from 'node:http';

import { initClient, shutdown } from '@launchdarkly/ai-node';

import { chat } from './chat.js';
import { isMain, loadEnv } from './env.js';
import { getMember } from './members.js';

function send(res, status, body) {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(body));
}

async function readJson(req) {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  return JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
}

/** Handle one request. Exported so the offline tests can call it with their own `chat`. */
export async function handle(req, res, { chatFn = chat } = {}) {
  if (req.method === 'GET' && req.url === '/health') return send(res, 200, { status: 'ok' });
  if (req.method !== 'POST' || req.url !== '/api/chat') return send(res, 404, { detail: 'not found' });

  let body;
  try {
    body = await readJson(req);
  } catch {
    return send(res, 400, { detail: 'body is not JSON' });
  }
  if (typeof body.message !== 'string' || !body.message.trim()) {
    return send(res, 422, { detail: 'message is empty' });
  }
  let member;
  try {
    member = getMember(body.member_id);
  } catch (err) {
    return send(res, 404, { detail: err.message });
  }
  try {
    return send(res, 200, await chatFn(body.message, member, { includeTrace: body.include_trace === true }));
  } catch (err) {
    return send(res, 500, { detail: err.message });
  }
}

if (isMain(import.meta.url)) {
  loadEnv();
  await initClient({ sdkKey: process.env.LD_SDK_KEY });
  const port = Number(process.env.PORT ?? 8000);
  const server = createServer((req, res) => handle(req, res));
  server.listen(port, () => console.log(`ToggleHealth member chat on http://localhost:${port}`));
  for (const signal of ['SIGINT', 'SIGTERM']) {
    process.on(signal, () => server.close(async () => {
      await shutdown();
      process.exit(0);
    }));
  }
}
