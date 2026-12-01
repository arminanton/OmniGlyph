import { describe, it, expect, vi, afterEach } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { gunzipSync } from 'node:zlib';
import { createProxy } from '../src/core/proxy.js';
import { PreviousRequestStore } from '../src/core/failure-capture.js';
import { createFailureWriter, enforceCap } from '../src/failure-writer.js';
import type { FailureCapture } from '../src/core/failure-capture.js';

const body = (text: string, model = 'claude-haiku-5-5') => JSON.stringify({
  model, max_tokens: 16, messages: [{ role: 'user', content: 'first message' }, { role: 'assistant', content: 'ok' }, { role: 'user', content: text }],
});
const req = (b: string) => new Request('http://127.0.0.1/v1/messages', {
  method: 'POST', headers: { 'content-type': 'application/json', 'x-api-key': 'sk-secret-1234', 'x-claude-code-session-id': 'S1' }, body: b,
});

afterEach(() => vi.unstubAllGlobals());

describe('failure-only capture', () => {
  it('captures nothing on success, and failing + previous request on failure', async () => {
    const caps: FailureCapture[] = [];
    let n = 0;
    vi.stubGlobal('fetch', vi.fn(async (u: string | URL | Request) => {
      if (String(u).includes('count_tokens')) return new Response(JSON.stringify({ input_tokens: 5 }), { status: 200, headers: { 'content-type': 'application/json' } });
      n++;
      return n === 1
        ? new Response(JSON.stringify({ type: 'message', content: [], usage: { input_tokens: 1, output_tokens: 1 } }), { status: 200, headers: { 'content-type': 'application/json' } })
        : new Response(JSON.stringify({ type: 'error', error: { type: 'invalid_request_error', message: 'boom' } }), { status: 400, headers: { 'content-type': 'application/json' } });
    }));
    const handle = createProxy({ apiKey: 'sk-secret-1234', onFailureCapture: (c) => caps.push(c), transform: { compress: false } });
    const r1 = await handle(req(body('turn one')));
    await r1.text();
    expect(caps).toHaveLength(0);
    const r2 = await handle(req(body('turn two')));
    expect(r2.status).toBe(400);
    expect(await r2.text()).toContain('boom');
    expect(caps).toHaveLength(1);
    const c = caps[0];
    expect(c.status).toBe(400);
    expect(c.errorBody).toContain('boom');
    expect(c.requestIn).toContain('turn two');
    expect(c.previous?.requestIn).toContain('turn one');
    expect(c.previous?.status).toBe(200);
    expect(JSON.stringify(c)).not.toContain('sk-secret-1234');
  });

  it('RAM store is bounded', () => {
    const s = new PreviousRequestStore(2, 100);
    s.set('a', { ts: '', status: 200, body: new Uint8Array(40), headers: {} });
    s.set('b', { ts: '', status: 200, body: new Uint8Array(40), headers: {} });
    s.set('c', { ts: '', status: 200, body: new Uint8Array(40), headers: {} });
    expect(s.size).toBe(2);
    expect(s.get('a')).toBeUndefined();
    expect(s.totalBytes).toBeLessThanOrEqual(100);
  });

  it('writer keeps folder under the size cap, deleting oldest first', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'og-fail-'));
    const write = createFailureWriter(dir, 3000);
    for (let i = 0; i < 10; i++) {
      write({ ts: new Date(Date.UTC(2026, 0, 1, 0, 0, i)).toISOString(), method: 'POST', path: '/v1/messages', status: 400, headers: {}, requestIn: `${i}:` + Math.random().toString(36).repeat(200) });
    }
    const files = fs.readdirSync(dir);
    const total = files.reduce((t, f) => t + fs.statSync(path.join(dir, f)).size, 0);
    expect(total).toBeLessThanOrEqual(3000);
    expect(files.length).toBeGreaterThan(0);
    const newest = files.sort().at(-1)!;
    const c = JSON.parse(gunzipSync(fs.readFileSync(path.join(dir, newest))).toString());
    expect(c.requestIn.startsWith('9:')).toBe(true);
    expect(fs.statSync(path.join(dir, newest)).mode & 0o777).toBe(0o600);
    enforceCap(dir, 0);
    expect(fs.readdirSync(dir)).toHaveLength(0);
  });
});
