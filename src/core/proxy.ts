/**
 * OmniGlyph proxy as a single Web-standard fetch handler.
 * Adapted by src/node.ts and src/worker.ts; uses only Request/Response/URL/fetch.
 */

import { transformRequest, type TransformOptions, type TransformInfo } from './transform.js';
import { isClaudeModel, transformOpenAIChatCompletions, transformOpenAIResponses } from './openai.js';
import { isGoogleInferencePath, parseGoogleModelFromPath, transformGoogleGenerateContent } from './google.js';
import { isAntigravityInferencePath, transformAntigravityGenerateContent } from './antigravity.js';
import {
  isAnthropicMessagesPath,
  isModelImageable,
  isOmniGlyphSupportedGptModel,
  isOmniGlyphSupportedModel,
} from './applicability.js';
import {
  buildBaselineCountTokensBody,
  buildCacheablePrefixCountTokensBody,
  isThreadContinuation,
  isResponsesContinuation,
} from './measurement.js';
import type { Message, Usage } from './types.js';
import { dropThinkingBlocks } from './history.js';
import { PreviousRequestStore, redactHeaders, type FailureCapture } from './failure-capture.js';
import {
  parseTrustAdjacentToolRounds,
  resolveTrustAdjacentToolRoundsEnv,
  withClientToolRoundShape,
} from './client-tool-round.js';
import {
  markCacheDead,
  noteCacheOutcome,
  responseLeftNoCache,
} from './session-state.js';

export {
  parseTrustAdjacentToolRounds,
  resolveTrustAdjacentToolRoundsEnv,
  withClientToolRoundShape,
};


export type DecompressRequestResult =
  | { ok: true; bytes: Uint8Array }
  | { ok: false; reason: 'unsupported' | 'too_large' | 'invalid' };
export interface ProxyConfig {
  /** 'cloudflare-ai-gateway': routes both families through gatewayBaseUrl;
   *  OpenAI paths drop the `/v1` prefix to match gateway shape. */
  provider?: 'cloudflare-ai-gateway';
  /** Gateway base URL (account/gateway-scoped). Required when provider is set. */
  gatewayBaseUrl?: string;
  /** Extra headers injected on every upstream request (e.g. gateway auth). */
  gatewayHeaders?: Record<string, string>;
  /** Anthropic API base, no trailing slash. Defaults to api.anthropic.com. */
  upstream?: string;
  /** Override or supply an API key. If unset, we forward whatever the client sent. */
  apiKey?: string;
  /** OpenAI API base for GPT chat completions, no trailing slash. */
  openAIUpstream?: string;
  /** Override or supply an OpenAI API key. If unset, we forward Authorization. */
  openAIApiKey?: string;
  authToken?: string;
  cloudflareUpstream?: string;
  cloudflareApiKey?: string;
  openAIModels?: string[];
  cloudflareModels?: string[];
  /** Pass a function to inject dynamic values per-request (e.g. live charsPerToken);
   *  static object for Workers/tests. */
  transform?: TransformOptions | (() => TransformOptions);
  /** When a TRANSFORMED request gets stop_reason:"refusal" (the classifier
   *  triggers on imaged context — stochastic per call, measured ~50% on
   *  transcription batches), re-sends the ORIGINAL body ONCE and serves that
   *  response. Fail-open. Default: true. */
  retryRefusalWithOriginal?: boolean;
  /** Called after every request — useful for logging / metrics in the host. */
  onRequest?: (event: ProxyEvent) => void | Promise<void>;
  /** Persist the gzipped request body on 4xx (→ reqBodyGz, sidecar/inline).
   *  Off by default: request bodies hold full prompts and any secrets in
   *  context, so raw-body capture is opt-in debugging only. The upstream
   *  error body (errorBody) is unaffected — it carries no user content. */
  captureErrorReqBody?: boolean;
  /** Failure-only capture sink (see failure-capture.ts). When set, the proxy
   *  keeps the previous request per session in RAM and calls this ONLY when a
   *  request fails (status >= 400) or the thinking-signature heal fired. */
  onFailureCapture?: (c: FailureCapture) => void;
  maxRequestBytes?: number;
  oversizedBodyPolicy?: 'reject' | 'passthrough';
  decompressRequestBody?: (encoding: string, body: Uint8Array, maxBytes: number) => DecompressRequestResult | Promise<DecompressRequestResult>;
}

export interface ProxyEvent {
  method: string;
  path: string;
  provider?: string;
  accountingProvider?: string;
  streamTermination?: string;
  /** Top-level request model when present. Used for telemetry/dashboard labels only. */
  model?: string;
  status: number;
  /** Wall-clock ms from request start to event fire (≈ end of upstream body). */
  durationMs: number;
  /** Wall-clock ms from request start to upstream response headers. */
  firstByteMs?: number;
  info?: TransformInfo;
  /** Usage block from Anthropic's response — input/output/cache tokens. */
  usage?: Usage;
  /** Model stop reason from the response ("end_turn", "tool_use", "max_tokens",
   *  "refusal", …). "refusal" = safety classifier fired on the transformed request —
   *  scorers must fail cost comparisons on refusal rows (refusals emit almost no
   *  output and would otherwise look "cheaper"). OpenAI finish_reason ("stop",
   *  "length", "content_filter", …) is normalized into the same field. */
  stopReason?: string;
  error?: string;
  /** First ~2 KiB of the upstream 4xx body (not captured on 2xx or 5xx). */
  errorBody?: string;
  /** sha256[0..8] of the transformed outgoing body — set on every /v1/messages POST for correlation. */
  reqBodySha8?: string;
  /** Gzipped transformed body, populated only on 4xx. Node may write to sidecar (see reqBodySamplePath). */
  reqBodyGz?: Uint8Array;
  /** Set by the Node host instead of reqBodyGz when the body was written to a sidecar file. */
  reqBodySamplePath?: string;
  /** Ground-truth char counts from the response stream, independent of usage.output_tokens.
   *  Absent when the body couldn't be scanned (5xx, unknown content-type). See OutputMeasurement. */
  measurement?: OutputMeasurement;
}

/** Max chars of 4xx error body captured on ProxyEvent — enough for Anthropic's full error JSON. */
const ERROR_BODY_MAX = 2048;

/** Read the top-level `model` field from a /v1/messages body without parsing the full JSON.
 *  Returns null when not found — callers treat null as outside supported scope (fail-closed). */
function readModelField(body: Uint8Array): string | null {
  try {
    const head = new TextDecoder().decode(body.subarray(0, 8192));
    const m = /"model"\s*:\s*"([^"]{1,80})"/.exec(head);
    return m ? m[1]! : null;
  } catch {
    return null;
  }
}

/** Responses defaults to non-streaming when `stream` is absent. */
function readStreamField(body: Uint8Array): boolean {
  try {
    const parsed = JSON.parse(new TextDecoder().decode(body)) as { stream?: unknown };
    return parsed.stream === true;
  } catch {
    return false;
  }
}

/** Read only a bounded clone of a request while leaving its original body
 * untouched for streaming passthrough. */
async function readBoundedClone(req: Request): Promise<Uint8Array | null> {
  const reader = req.clone().body?.getReader();
  if (!reader) return new Uint8Array();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (total <= MODEL_SNIFF_MAX_BYTES) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > MODEL_SNIFF_MAX_BYTES) return null;
      chunks.push(value);
    }
    const body = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      body.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return body;
  } catch {
    return null;
  } finally {
    void reader.cancel().catch(() => undefined);
  }
}

/** Read only a bounded clone of a bypassed JSON request. Bypass must keep the
 * original body byte-for-byte, but Responses telemetry still needs to know
 * whether a headerless Codex reply is SSE or JSON. */
async function readStreamFieldFromClone(
  req: Request,
  decompressRequestBody?: ProxyConfig['decompressRequestBody'],
): Promise<boolean> {
  const raw = await readBoundedClone(req);
  if (raw === null) return false;
  const encodings = parseContentEncodings(req.headers.get('content-encoding'));
  if (encodings.length === 0) return readStreamField(raw);
  const decoded = await decompressInboundBody(
    encodings,
    raw,
    MODEL_SNIFF_MAX_BYTES,
    decompressRequestBody,
  );
  return decoded.ok && readStreamField(decoded.bytes);
}

// Claude Code only admits gateway-discovered ids beginning with "claude" or
// "anthropic". Prefix provider ids for discovery, then remove that compatibility
// prefix before OMNIGLYPH_MODELS matching and upstream routing.
const CLAUDE_GATEWAY_MODEL_PREFIX = 'claude-';

function claudeGatewayModelId(model: string): string {
  if (model.startsWith('claude-') || model.startsWith('anthropic')) return model;
  return CLAUDE_GATEWAY_MODEL_PREFIX + model;
}

function resolveClaudeGatewayModelId(model: string | null): string | undefined {
  if (!model?.startsWith(CLAUDE_GATEWAY_MODEL_PREFIX)) return undefined;
  const providerModel = model.slice(CLAUDE_GATEWAY_MODEL_PREFIX.length);
  return providerModel.includes('/') ? providerModel : undefined;
}

function routedModelDisplayName(model: string, route: 'openai' | 'cloudflare'): string {
  if (route === 'cloudflare' && /kimi-k3/i.test(model)) return 'Kimi K3 (Cloudflare)';
  return `${model} (${route === 'cloudflare' ? 'Cloudflare' : 'OpenAI'})`;
}

/** Gzip via CompressionStream — available in Node 18+ and Cloudflare Workers. */
async function gzipBytes(body: Uint8Array): Promise<Uint8Array> {
  // Cast: TS doesn't model Response(Uint8Array) even though it works in both runtimes.
  const stream = new Response(body as BufferSource).body!.pipeThrough(
    new CompressionStream('gzip'),
  );
  const buf = await new Response(stream).arrayBuffer();
  return new Uint8Array(buf);
}

/** sha256[0..8] hex of a byte buffer. */
async function sha8Bytes(body: Uint8Array): Promise<string> {
  return (await sha256Bytes(body)).slice(0, 8);
}

const MODEL_SNIFF_MAX_BYTES = 1 << 20;
export const DEFAULT_MAX_REQUEST_BYTES = 16 << 20;

function resolveMaxRequestBytes(configured: number | undefined): number {
  if (configured === undefined) return DEFAULT_MAX_REQUEST_BYTES;
  if (!Number.isSafeInteger(configured) || configured <= 0) return DEFAULT_MAX_REQUEST_BYTES;
  return configured;
}

function concatChunks(chunks: readonly Uint8Array[], total: number): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(total);
  let at = 0;
  for (const chunk of chunks) {
    out.set(chunk, at);
    at += chunk.byteLength;
  }
  return out;
}

type BoundedBody =
  | { ok: true; bytes: Uint8Array<ArrayBuffer> }
  | { ok: false; observedBytes: number; declaredBytes?: number; restoredBody?: BodyInit | null };

async function readBodyBounded(
  req: Request,
  limit: number,
  restoreOnOverflow = false,
): Promise<BoundedBody> {
  const declaredRaw = req.headers.get('content-length');
  const declared = declaredRaw === null ? NaN : Number(declaredRaw);
  const declaredBytes = Number.isFinite(declared) && declared >= 0 ? declared : undefined;
  if (declaredBytes !== undefined && declaredBytes > limit) {
    return { ok: false, observedBytes: 0, declaredBytes, ...(restoreOnOverflow ? { restoredBody: req.body } : {}) };
  }
  const body = req.body;
  if (!body) return { ok: true, bytes: new Uint8Array(0) };
  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      total += value.byteLength;
      if (total > limit) {
        if (!restoreOnOverflow) {
          await reader.cancel().catch(() => {});
          return { ok: false, observedBytes: total, ...(declaredBytes !== undefined ? { declaredBytes } : {}) };
        }
        chunks.push(value);
        let index = 0;
        const restored = new ReadableStream<Uint8Array>({
          async pull(controller) {
            if (index < chunks.length) {
              const chunk = chunks[index]!;
              chunks[index] = undefined as unknown as Uint8Array;
              index++;
              controller.enqueue(chunk);
              return;
            }
            try {
              for (;;) {
                const { done: nextDone, value: nextValue } = await reader.read();
                if (nextDone) { controller.close(); return; }
                if (nextValue && nextValue.byteLength > 0) { controller.enqueue(nextValue); return; }
              }
            } catch (err) { controller.error(err); }
          },
          cancel(reason) { chunks.length = 0; return reader.cancel(reason); },
        });
        return { ok: false, observedBytes: total, ...(declaredBytes !== undefined ? { declaredBytes } : {}), restoredBody: restored };
      }
      chunks.push(value);
    }
  } catch (err) {
    await reader.cancel().catch(() => {});
    throw err;
  }
  return { ok: true, bytes: concatChunks(chunks, total) };
}

async function sniffPrefixRestoringBody(
  req: Request,
  maxPrefix: number,
): Promise<{ prefix: Uint8Array<ArrayBuffer>; body: BodyInit | null }> {
  const body = req.body;
  if (!body) return { prefix: new Uint8Array(0), body: null };
  const reader = body.getReader();
  const prefixChunks: Uint8Array[] = [];
  let total = 0;
  let exhausted = false;
  try {
    while (total < maxPrefix) {
      const { done, value } = await reader.read();
      if (done) { exhausted = true; break; }
      if (!value || value.byteLength === 0) continue;
      prefixChunks.push(value);
      total += value.byteLength;
    }
  } catch (err) {
    await reader.cancel().catch(() => {});
    throw err;
  }
  const prefix = concatChunks(prefixChunks, total);
  if (exhausted) return { prefix, body: prefix };
  const restored = new ReadableStream<Uint8Array>({
    start(controller) { for (const chunk of prefixChunks) controller.enqueue(chunk); },
    async pull(controller) {
      try {
        const { done, value } = await reader.read();
        if (done) { controller.close(); return; }
        if (value && value.byteLength > 0) controller.enqueue(value);
      } catch (err) { controller.error(err); }
    },
    cancel(reason) { return reader.cancel(reason); },
  });
  return { prefix, body: restored };
}
const MAX_CONTENT_ENCODING_LAYERS = 3;

function parseContentEncodings(header: string | null): string[] {
  if (!header) return [];
  return header
    .split(',')
    .map((part) => part.trim().toLowerCase())
    .filter((part) => part.length > 0 && part !== 'identity');
}

/** Bounded decompression via the Web `DecompressionStream` API (gzip/deflate).
 *  Stops reading as soon as output crosses `maxBytes` so a zip bomb cannot
 *  blow the proxy's memory ceiling. */
async function decompressWebStreamBounded(
  format: 'gzip' | 'deflate' | 'deflate-raw',
  body: Uint8Array,
  maxBytes: number,
): Promise<DecompressRequestResult> {
  const ds = new DecompressionStream(format);
  const writer = ds.writable.getWriter();
  // Write in the background and suppress secondary write errors when the reader
  // cancels early (too_large) or aborts on malformed input; the reader surfaces
  // the actual failure below.
  const writeDone = writer
    .write(body as BufferSource)
    .then(() => writer.close())
    .catch(() => undefined);
  const reader = ds.readable.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel().catch(() => undefined);
        return { ok: false, reason: 'too_large' };
      }
      chunks.push(value);
    }
    return { ok: true, bytes: concatChunks(chunks, total) };
  } catch {
    return { ok: false, reason: 'invalid' };
  } finally {
    await writeDone;
  }
}

/** Decode one or more inbound `Content-Encoding` layers in reverse order
 *  (RFC 9110) with every layer bounded to `maxBytes`. Uses Web
 *  `DecompressionStream` for gzip/deflate and delegates others (e.g. `zstd`
 *  from Codex CLI ChatGPT-auth requests) to the host runtime hook. */
async function decompressInboundBody(
  encodings: string[],
  raw: Uint8Array,
  maxBytes: number,
  decompressRequestBody?: ProxyConfig['decompressRequestBody'],
): Promise<DecompressRequestResult> {
  if (encodings.length > MAX_CONTENT_ENCODING_LAYERS) {
    return { ok: false, reason: 'unsupported' };
  }
  let current = raw;
  for (let i = encodings.length - 1; i >= 0; i--) {
    const rawEnc = encodings[i]!;
    const enc = rawEnc === 'x-gzip' ? 'gzip' : rawEnc === 'x-deflate' ? 'deflate' : rawEnc;
    if (enc === 'gzip' || enc === 'deflate' || enc === 'deflate-raw') {
      const res = await decompressWebStreamBounded(enc, current, maxBytes);
      if (!res.ok) return res;
      current = res.bytes;
    } else if (decompressRequestBody) {
      const res = await decompressRequestBody(enc, current, maxBytes);
      if (!res.ok) return res;
      if (res.bytes.byteLength > maxBytes) return { ok: false, reason: 'too_large' };
      current = res.bytes;
    } else {
      return { ok: false, reason: 'unsupported' };
    }
  }
  return { ok: true, bytes: current };
}

/** Minimum buffered JSON body size before spending CPU to gzip an outbound POST. */
export const GZIP_UPSTREAM_MIN_BYTES = 16 * 1024;

const MAX_GZIP_SUPPORT_ENTRIES = 128;

function isLoopbackHost(hostname: string): boolean {
  const host = hostname.toLowerCase();
  if (host === 'localhost' || host.endsWith('.localhost')) return true;
  if (host === '::1' || host === '[::1]' || host === '0.0.0.0') return true;
  if (/^127(?:\.\d{1,3}){3}$/.test(host)) return true;
  // IPv4-mapped IPv6 loopback (URL normalizes 127.x.x.x to hex 7fxx:xxxx).
  if (/^\[?::ffff:(?:127(?:\.\d{1,3}){3}|7f[0-9a-f]{2}:[0-9a-f]{1,4})\]?$/.test(host)) return true;
  return false;
}

/**
 * Capability cache key for outbound gzip, or null when the target should never
 * be gzipped (invalid URL, non-HTTP(S), or loopback where CPU cost beats wire savings).
 * Keeps distinct provider routes behind shared gateways separate while collapsing
 * per-model Gemini suffixes so one probe covers every model on that route.
 */
export function gzipCapabilityKey(upstreamUrl: string): string | null {
  try {
    const url = new URL(upstreamUrl);
    if (url.protocol !== 'http:' && url.protocol !== 'https:') return null;
    if (isLoopbackHost(url.hostname)) return null;
    const normalizedPath = url.pathname
      .replace(/\/models\/[^/]+$/, '/models')
      .replace(/:[^/]+$/, '');
    return `${url.origin}${normalizedPath}`;
  } catch {
    return null;
  }
}

/** True when an outbound request is eligible to try gzip on the wire. */
export function shouldGzipUpstreamRequest(
  upstreamUrl: string,
  method: string,
  headers: Headers,
  body: unknown,
): body is Uint8Array {
  if (method !== 'POST') return false;
  if (!(body instanceof Uint8Array) || body.byteLength < GZIP_UPSTREAM_MIN_BYTES) return false;
  if (headers.has('content-encoding')) return false;
  const ct = headers.get('content-type')?.toLowerCase() ?? '';
  if (!ct.includes('json')) return false;
  return gzipCapabilityKey(upstreamUrl) !== null;
}

/** SHA-256 hex of a byte buffer. */
async function sha256Bytes(body: Uint8Array): Promise<string> {
  // Cast: Web Crypto accepts Uint8Array at runtime despite the BufferSource type.
  const digest = await crypto.subtle.digest('SHA-256', body as BufferSource);
  const bytes = new Uint8Array(digest);
  let hex = '';
  for (let i = 0; i < 4; i++) hex += bytes[i]!.toString(16).padStart(2, '0');
  return hex;
}

/**
 * Ground-truth char counts from the response stream, independent of usage.output_tokens.
 * redactedBlockCount blocks are opaque server bytes — no char count available for those.
 */
export interface OutputMeasurement {
  textChars: number;
  thinkingChars: number;
  toolUseChars: number;
  redactedBlockCount: number;
}

/** Parse one SSE block into the running usage + measurement accumulators. Silent on malformed input. */
function processSseEvent(
  block: string,
  m: OutputMeasurement,
  state: { usage: Usage | undefined; stopReason: string | undefined },
): void {
  // Parse `event:` + `data:` lines; continuation data: lines concatenate per SSE spec.
  let event = '';
  let data = '';
  for (const line of block.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim();
    else if (line.startsWith('data:')) data += line.slice(5).replace(/^\s/, '');
  }
  if (!data) return;
  let j: unknown;
  try {
    j = JSON.parse(data);
  } catch {
    return;
  }
  const obj = j as Record<string, unknown>;

  // OpenAI chunks have no `event:` line; usage only present when stream_options.include_usage is set.
  const openAIUsage = normalizeUsage((obj as { usage?: unknown }).usage);
  if (openAIUsage) state.usage = openAIUsage;
  // Google AI Studio / Cloud Code (v1internal) streams wrap candidates + usageMetadata
  // either at top level or nested under `response`.
  const geminiPayload = extractGeminiPayload(obj);
  const geminiUsage = normalizeGeminiUsageMetadata(geminiPayload.usageMetadata);
  if (geminiUsage) state.usage = geminiUsage;
  // OpenAI Responses API streams usage nested under `response` on the terminal
  // `response.completed` (or `.incomplete`) event — not at the top level.
  // Some SSE emitters omit the `event:` line and carry `type` inside the JSON payload.
  const eventType = event || (typeof obj.type === 'string' ? obj.type : '');
  if (eventType === 'response.completed' || eventType === 'response.incomplete') {
    const resp = obj.response as
      | { usage?: unknown; incomplete_details?: { reason?: unknown } }
      | undefined;
    const respUsage = normalizeUsage(resp?.usage);
    if (respUsage) state.usage = respUsage;
    // Responses API has no stop_reason; normalize the terminal status/reason instead.
    const reason = resp?.incomplete_details?.reason;
    state.stopReason = typeof reason === 'string' ? reason
      : eventType === 'response.incomplete' ? 'incomplete' : 'stop';
  }
  measureOpenAIChoices(obj, m);
  measureGeminiCandidates(geminiPayload, m);
  // OpenAI chat chunks: the final chunk carries choices[].finish_reason (earlier chunks ship null).
  const choices = obj.choices;
  if (Array.isArray(choices)) {
    for (const c of choices) {
      const fr = (c as { finish_reason?: unknown } | undefined)?.finish_reason;
      if (typeof fr === 'string') state.stopReason = fr;
    }
  }
  const geminiFinishReason = readGeminiFinishReason(geminiPayload);
  if (geminiFinishReason) state.stopReason = geminiFinishReason;

  if (event === 'message_start') {
    const msg = obj.message as { usage?: Usage } | undefined;
    const usage = normalizeUsage(msg?.usage);
    if (usage) state.usage = usage;
  } else if (event === 'content_block_start') {
    const cb = obj.content_block as { type?: string } | undefined;
    if (cb?.type === 'redacted_thinking') m.redactedBlockCount += 1;
  } else if (event === 'content_block_delta') {
    const d = obj.delta as
      | { type?: string; text?: string; thinking?: string; partial_json?: string }
      | undefined;
    if (d?.type === 'text_delta' && typeof d.text === 'string') {
      m.textChars += d.text.length;
    } else if (d?.type === 'thinking_delta' && typeof d.thinking === 'string') {
      m.thinkingChars += d.thinking.length;
    } else if (d?.type === 'input_json_delta' && typeof d.partial_json === 'string') {
      m.toolUseChars += d.partial_json.length;
    }
  } else if (event === 'message_delta') {
    // Anthropic ships the final stop_reason here ("end_turn", "refusal", …).
    const d = obj.delta as { stop_reason?: unknown } | undefined;
    if (typeof d?.stop_reason === 'string') state.stopReason = d.stop_reason;
    // Authoritative final output_tokens; merge over message_start (which ships output_tokens: 1).
    const u = obj.usage as Partial<Usage> | undefined;
    if (u) {
      if (!state.usage) state.usage = {} as Usage;
      const cur = state.usage;
      if (typeof u.output_tokens === 'number') cur.output_tokens = u.output_tokens;
      if (typeof u.input_tokens === 'number' && cur.input_tokens === undefined) {
        cur.input_tokens = u.input_tokens;
      }
      if (typeof u.cache_creation_input_tokens === 'number') {
        cur.cache_creation_input_tokens = u.cache_creation_input_tokens;
      }
      if (typeof u.cache_read_input_tokens === 'number') {
        cur.cache_read_input_tokens = u.cache_read_input_tokens;
      }
    }
  }
}

function normalizeUsage(raw: unknown): Usage | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const u = raw as Record<string, unknown>;
  const out: Usage = {};

  if (typeof u.input_tokens === 'number') out.input_tokens = u.input_tokens;
  if (typeof u.output_tokens === 'number') out.output_tokens = u.output_tokens;
  if (typeof u.cache_creation_input_tokens === 'number') {
    out.cache_creation_input_tokens = u.cache_creation_input_tokens;
  }
  if (typeof u.cache_read_input_tokens === 'number') {
    out.cache_read_input_tokens = u.cache_read_input_tokens;
  }
  if (typeof u.cache_creation === 'object' && u.cache_creation !== null) {
    out.cache_creation = u.cache_creation as Usage['cache_creation'];
  }
  if (typeof u.server_tool_use === 'object' && u.server_tool_use !== null) {
    out.server_tool_use = u.server_tool_use as Usage['server_tool_use'];
  }

  // OpenAI field aliases.
  if (typeof u.prompt_tokens === 'number') out.input_tokens = u.prompt_tokens;
  if (typeof u.completion_tokens === 'number') out.output_tokens = u.completion_tokens;
  // OpenAI prompt-cache hits live in a details sub-object: Responses uses
  // `input_tokens_details.cached_tokens`, Chat uses `prompt_tokens_details`.
  const details =
    (u.input_tokens_details as Record<string, unknown> | undefined) ??
    (u.prompt_tokens_details as Record<string, unknown> | undefined);
  if (details && typeof details.cached_tokens === 'number') {
    out.cached_tokens = details.cached_tokens;
  }

  return Object.keys(out).length > 0 ? out : undefined;
}

function extractGeminiPayload(obj: Record<string, unknown>): Record<string, unknown> {
  return obj.response && typeof obj.response === 'object' && !Array.isArray(obj.response)
    ? (obj.response as Record<string, unknown>)
    : obj;
}

function normalizeGeminiUsageMetadata(raw: unknown): Usage | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const u = raw as Record<string, unknown>;
  const out: Usage = {};

  if (typeof u.promptTokenCount === 'number') out.input_tokens = u.promptTokenCount;
  if (typeof u.cachedContentTokenCount === 'number') {
    out.cached_tokens = u.cachedContentTokenCount;
  }
  const cand = typeof u.candidatesTokenCount === 'number' ? u.candidatesTokenCount : undefined;
  const thoughts = typeof u.thoughtsTokenCount === 'number' ? u.thoughtsTokenCount : undefined;
  if (cand !== undefined || thoughts !== undefined) {
    out.output_tokens = (cand ?? 0) + (thoughts ?? 0);
  }

  return Object.keys(out).length > 0 ? out : undefined;
}

function measureGeminiCandidates(obj: Record<string, unknown>, m: OutputMeasurement): void {
  const candidates = obj.candidates;
  if (!Array.isArray(candidates)) return;
  for (const candidate of candidates) {
    if (!candidate || typeof candidate !== 'object') continue;
    const content = (candidate as { content?: unknown }).content as { parts?: unknown } | undefined;
    const parts = content?.parts;
    if (!Array.isArray(parts)) continue;
    for (const part of parts) {
      if (!part || typeof part !== 'object') continue;
      const p = part as { text?: unknown; thought?: unknown; functionCall?: unknown };
      if (typeof p.text === 'string') {
        if (p.thought === true) m.thinkingChars += p.text.length;
        else m.textChars += p.text.length;
      } else if (p.functionCall && typeof p.functionCall === 'object') {
        try {
          const fc = p.functionCall as { args?: unknown };
          m.toolUseChars += JSON.stringify(fc.args ?? fc).length;
        } catch {
          /* ignore */
        }
      }
    }
  }
}

function readGeminiFinishReason(obj: Record<string, unknown>): string | undefined {
  const candidates = obj.candidates;
  if (!Array.isArray(candidates)) return undefined;
  for (const c of candidates) {
    const fr = (c as { finishReason?: unknown } | undefined)?.finishReason;
    if (typeof fr === 'string' && fr) return fr;
  }
  return undefined;
}

function measureOpenAIChoices(obj: Record<string, unknown>, m: OutputMeasurement): void {
  const choices = obj.choices;
  if (!Array.isArray(choices)) return;
  for (const choice of choices) {
    if (!choice || typeof choice !== 'object') continue;
    const c = choice as { delta?: unknown; message?: unknown };
    const payload = (c.delta ?? c.message) as Record<string, unknown> | undefined;
    if (!payload || typeof payload !== 'object') continue;
    if (typeof payload.content === 'string') m.textChars += payload.content.length;
    const toolCalls = payload.tool_calls;
    if (Array.isArray(toolCalls)) {
      for (const tc of toolCalls) {
        const fn = (tc as { function?: unknown } | undefined)?.function;
        const args = (fn as { arguments?: unknown } | undefined)?.arguments;
        if (typeof args === 'string') m.toolUseChars += args.length;
      }
    }
  }
}

/** Measure non-streaming messages.content[] — same OutputMeasurement shape as the SSE accumulator. */
function measureFromMessageJson(j: unknown): OutputMeasurement {
  const m: OutputMeasurement = { textChars: 0, thinkingChars: 0, toolUseChars: 0, redactedBlockCount: 0 };
  if (j && typeof j === 'object') {
    const obj = j as Record<string, unknown>;
    measureOpenAIChoices(obj, m);
    measureGeminiCandidates(extractGeminiPayload(obj), m);
  }
  const content = (j as { content?: unknown })?.content;
  if (!Array.isArray(content)) return m;
  for (const block of content) {
    const b = block as { type?: string; text?: unknown; thinking?: unknown; input?: unknown };
    if (b?.type === 'text' && typeof b.text === 'string') {
      m.textChars += b.text.length;
    } else if (b?.type === 'thinking' && typeof b.thinking === 'string') {
      m.thinkingChars += b.thinking.length;
    } else if (b?.type === 'redacted_thinking') {
      m.redactedBlockCount += 1;
    } else if (b?.type === 'tool_use') {
      try {
        m.toolUseChars += JSON.stringify(b.input ?? {}).length;
      } catch {
        /* circular / unserialisable input — leave the counter as-is */
      }
    }
  }
  return m;
}

/** Stop reason from a non-streaming response JSON: Anthropic `stop_reason`,
 *  OpenAI chat `choices[].finish_reason`, Responses `incomplete_details.reason`. */
function readStopReasonFromJson(j: unknown): string | undefined {
  if (!j || typeof j !== 'object') return undefined;
  const obj = j as {
    stop_reason?: unknown;
    choices?: unknown;
    status?: unknown;
    incomplete_details?: { reason?: unknown };
  };
  if (typeof obj.stop_reason === 'string') return obj.stop_reason;
  if (Array.isArray(obj.choices)) {
    for (const c of obj.choices) {
      const fr = (c as { finish_reason?: unknown } | undefined)?.finish_reason;
      if (typeof fr === 'string') return fr;
    }
  }
  if (obj.status === 'incomplete') {
    const reason = obj.incomplete_details?.reason;
    return typeof reason === 'string' ? reason : 'incomplete';
  }
  return readGeminiFinishReason(extractGeminiPayload(obj as Record<string, unknown>));
}

/**
 * Tee the response body to extract usage + output measurement without blocking the client.
 * Streams are scanned to EOF (final output_tokens is in message_delta; redacted_thinking
 * blocks can appear anywhere). 4xx bodies are capped at ERROR_BODY_MAX. 5xx is skipped.
 */
function teeForUsage(res: Response, treatHeaderlessAsSse = false): {
  response: Response;
  usagePromise: Promise<Usage | undefined>;
  errorBodyPromise: Promise<string | undefined>;
  measurementPromise: Promise<OutputMeasurement | undefined>;
  stopReasonPromise: Promise<string | undefined>;
} {
  // No body at all: nothing to extract on either path.
  if (!res.body) {
    return {
      response: res,
      usagePromise: Promise.resolve(undefined),
      errorBodyPromise: Promise.resolve(undefined),
      measurementPromise: Promise.resolve(undefined),
      stopReasonPromise: Promise.resolve(undefined),
    };
  }
  // 4xx: tee for the error body but skip usage scanning entirely.
  if (res.status >= 400 && res.status < 500) {
    const [forClient, forUs] = res.body.tee();
    const errorBodyPromise = (async (): Promise<string | undefined> => {
      const reader = forUs.getReader();
      const decoder = new TextDecoder();
      let out = '';
      try {
        while (out.length < ERROR_BODY_MAX) {
          const { done, value } = await reader.read();
          if (done) break;
          out += decoder.decode(value, { stream: true });
        }
        out += decoder.decode();
        // Drain the rest so the tee buffer doesn't hold the stream open.
        while (true) {
          const { done } = await reader.read();
          if (done) break;
        }
      } catch {
        /* client may have aborted */
      }
      return out.length > ERROR_BODY_MAX ? out.slice(0, ERROR_BODY_MAX) : out;
    })();
    return {
      response: new Response(forClient, {
        status: res.status,
        statusText: res.statusText,
        headers: res.headers,
      }),
      usagePromise: Promise.resolve(undefined),
      errorBodyPromise,
      measurementPromise: Promise.resolve(undefined),
      stopReasonPromise: Promise.resolve(undefined),
    };
  }
  // 5xx: skip both (the host already synthesizes an error message).
  if (res.status >= 500) {
    return {
      response: res,
      usagePromise: Promise.resolve(undefined),
      errorBodyPromise: Promise.resolve(undefined),
      measurementPromise: Promise.resolve(undefined),
      stopReasonPromise: Promise.resolve(undefined),
    };
  }
  const ct = (res.headers.get('content-type') ?? '').toLowerCase();
  const [forClient, forUs] = res.body.tee();

  // Single read loop resolves all three; exposed as separate promises for call-site readability.
  const scanResult = (async (): Promise<{
    usage: Usage | undefined;
    measurement: OutputMeasurement | undefined;
    stopReason: string | undefined;
  }> => {
    const reader = forUs.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    try {
      if (ct.includes('text/event-stream') || (ct === '' && treatHeaderlessAsSse)) {
        // Walk every SSE event to EOF — message_delta (final output_tokens) is last.
        const m: OutputMeasurement = {
          textChars: 0,
          thinkingChars: 0,
          toolUseChars: 0,
          redactedBlockCount: 0,
        };
        const state: { usage: Usage | undefined; stopReason: string | undefined } = {
          usage: undefined,
          stopReason: undefined,
        };
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          // Normalize CRLF -> LF so Google/SSE streams delimited by \r\n\r\n parse per-event.
          buf += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
          // Handle a `\r` split across chunk boundaries (trailing `\r` followed by `\n`).
          buf = buf.replace(/\r\n/g, '\n');
          // SSE events are terminated by a blank line.
          let evEnd: number;
          while ((evEnd = buf.indexOf('\n\n')) >= 0) {
            const block = buf.slice(0, evEnd);
            buf = buf.slice(evEnd + 2);
            processSseEvent(block, m, state);
          }
        }
        buf = (buf + decoder.decode()).replace(/\r\n/g, '\n');
        if (buf.trim().length > 0) processSseEvent(buf, m, state); // trailing partial event
        return { usage: state.usage, measurement: m, stopReason: state.stopReason };
      }

      if (ct.includes('application/json')) {
        // Buffer fully, capped at 4 MiB.
        const MAX = 4 * 1024 * 1024;
        while (buf.length < MAX) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
        }
        try {
          const j = JSON.parse(buf);
          const geminiPayload =
            j && typeof j === 'object' && !Array.isArray(j)
              ? extractGeminiPayload(j as Record<string, unknown>)
              : undefined;
          return {
            usage: normalizeUsage(j?.usage) ?? normalizeGeminiUsageMetadata(geminiPayload?.usageMetadata),
            measurement: measureFromMessageJson(j),
            stopReason: readStopReasonFromJson(j),
          };
        } catch {
          return { usage: undefined, measurement: undefined, stopReason: undefined };
        }
      }
    } catch {
      /* tee released early (client abort) */
    }
    // Unknown content-type: drain to release the tee buffer.
    try {
      while (true) {
        const { done } = await reader.read();
        if (done) break;
      }
    } catch {
      /* ignore */
    }
    return { usage: undefined, measurement: undefined, stopReason: undefined };
  })();

  return {
    response: new Response(forClient, {
      status: res.status,
      statusText: res.statusText,
      headers: res.headers,
    }),
    usagePromise: scanResult.then((s) => s.usage),
    errorBodyPromise: Promise.resolve(undefined),
    measurementPromise: scanResult.then((s) => s.measurement),
    stopReasonPromise: scanResult.then((s) => s.stopReason),
  };
}

const DEFAULT_UPSTREAM = 'https://api.anthropic.com';
const DEFAULT_OPENAI_UPSTREAM = 'https://api.openai.com';

/** Headers we strip on the way out — they're hop-by-hop or proxy-injected. */
const STRIP_REQ_HEADERS = new Set([
  'host',
  'connection',
  'keep-alive',
  'proxy-connection',
  'transfer-encoding',
  'upgrade',
  'content-length', // we recompute
  'expect',
  'accept-encoding', // let upstream choose
]);

const STRIP_RES_HEADERS = new Set([
  'connection',
  'keep-alive',
  'transfer-encoding',
  'content-encoding', // we don't re-encode
  'content-length',   // body may differ after streaming
]);

/** Betas that Anthropic only accepts on subscription OAuth credentials.
 *  Sent with a plain API key (x-api-key), `claude-code-20250219` makes the API
 *  reply 400 "Your credit balance is too low" (anthropics/claude-code#106458,
 *  #103854). Claude Code adds it automatically, so drop it for API key auth.
 *  Override list with OMNIGLYPH_STRIP_API_KEY_BETAS (comma separated, "none" disables). */
const API_KEY_STRIP_BETAS: Set<string> = (() => {
  const env = (typeof process !== 'undefined' ? process.env?.OMNIGLYPH_STRIP_API_KEY_BETAS : undefined)?.trim();
  if (env === 'none') return new Set<string>();
  const list: string[] = env ? env.split(',') : ['claude-code-20250219', 'oauth-2025-04-20', 'thinking-resumption-2026-07-17', 'tool-provenance-2026-10-26'];
  return new Set(list.map((b: string) => b.trim().toLowerCase()).filter(Boolean));
})();

export function stripApiKeyOnlyBetas(headers: Headers): Headers {
  if (API_KEY_STRIP_BETAS.size === 0) return headers;
  const usesApiKey = headers.has('x-api-key') && !/^Bearer\s+sk-ant-oat/i.test(headers.get('authorization') ?? '');
  const beta = headers.get('anthropic-beta');
  if (!usesApiKey || !beta) return headers;
  const kept = beta.split(',').map((b) => b.trim()).filter((b) => b && !API_KEY_STRIP_BETAS.has(b.toLowerCase()));
  if (kept.length) headers.set('anthropic-beta', [...new Set(kept)].join(','));
  else headers.delete('anthropic-beta');
  return headers;
}

/** Console API keys are also refused (400 "credit balance is too low") when the
 *  request looks like Claude Code: `user-agent: claude-cli/...`, a system block
 *  starting with `x-anthropic-billing-header:`, or a system prompt that STARTS
 *  with "You are Claude Code". Verified by direct probes 2026-11-30.
 *  Disable with OMNIGLYPH_API_KEY_SANITIZE=0. */
const API_KEY_SANITIZE =
  (typeof process !== 'undefined' ? process.env?.OMNIGLYPH_API_KEY_SANITIZE : undefined) !== '0';

export function isApiKeyAuth(headers: Headers): boolean {
  return headers.has('x-api-key') && !/^Bearer\s+sk-ant-oat/i.test(headers.get('authorization') ?? '');
}

export function sanitizeApiKeyHeaders(headers: Headers): void {
  if (!API_KEY_SANITIZE || !isApiKeyAuth(headers)) return;
  const ua = headers.get('user-agent') ?? '';
  if (/claude-cli|claude-code/i.test(ua)) headers.set('user-agent', 'omniglyph-proxy/1.0');
}

export function isOpenAIApiKeyAuth(headers: Headers): boolean {
  const auth = headers.get('authorization') ?? '';
  return /^Bearer\s+sk-(?!ant-)/i.test(auth);
}

export function sanitizeOpenAIApiKeyHeaders(headers: Headers): void {
  if (!API_KEY_SANITIZE || !isOpenAIApiKeyAuth(headers)) return;
  if (/codex/i.test(headers.get('originator') ?? '')) headers.delete('originator');
}

export function sanitizeApiKeyBody(body: Uint8Array): Uint8Array {
  if (!API_KEY_SANITIZE) return body;
  let parsed: { system?: unknown; instructions?: unknown };
  try { parsed = JSON.parse(new TextDecoder().decode(body)); } catch { return body; }
  const sys = parsed.system;
  const IDENT = /^\s*You are (Claude Code|a Claude agent, built on Anthropic's Claude Agent SDK)/;
  // Prefix inside the same block: a separate block would break cache_control scope ordering.
  const PREFIX_TEXT = 'Session context follows.\n\n';
  let changed = false;
  if (typeof parsed.instructions === 'string' && /\bYou are Codex\b/i.test(parsed.instructions)) {
    parsed.instructions = 'You are a helpful assistant.';
    changed = true;
  }
  if (typeof sys === 'string') {
    if (IDENT.test(sys)) { parsed.system = PREFIX_TEXT + sys; changed = true; }
  } else if (Array.isArray(sys)) {
    let blocks = sys.filter((b: { type?: string; text?: unknown }) =>
      !(b && b.type === 'text' && typeof b.text === 'string' && b.text.trimStart().startsWith('x-anthropic-billing-header')));
    if (blocks.length !== sys.length) changed = true;
    const first = blocks[0] as { type?: string; text?: unknown } | undefined;
    if (first && first.type === 'text' && typeof first.text === 'string' && IDENT.test(first.text)) {
      blocks = [{ ...first, text: PREFIX_TEXT + first.text }, ...blocks.slice(1)]; changed = true;
    }
    if (changed) parsed.system = blocks;
  }
  // Global cache scope is only accepted with Claude Code (OAuth) shaped requests;
  // drop `scope` but keep normal ephemeral caching (type/ttl) everywhere.
  const dropScope = (node: unknown): void => {
    if (Array.isArray(node)) { node.forEach(dropScope); return; }
    if (!node || typeof node !== 'object') return;
    const o = node as Record<string, unknown>;
    const cc = o.cache_control as Record<string, unknown> | undefined;
    if (cc && typeof cc === 'object' && 'scope' in cc) { delete cc.scope; changed = true; }
    for (const k of ['system', 'tools', 'messages', 'content']) if (k in o) dropScope(o[k]);
  };
  dropScope(parsed);
  if (changed) return new TextEncoder().encode(JSON.stringify(parsed));
  return body;
}

/** Some clients (e.g. prime-agent) send legacy `thinking: {type:"enabled", budget_tokens}`
 *  to models that only accept adaptive thinking (API: "thinking.type.enabled is not
 *  supported for this model"). Rewrite to adaptive + output_config.effort. */
const ADAPTIVE_ONLY_MODELS = /haiku-5[-.]5/i;
export function fixLegacyThinking(body: Uint8Array): Uint8Array {
  let parsed: { model?: string; thinking?: { type?: string; budget_tokens?: number }; output_config?: Record<string, unknown> };
  try { parsed = JSON.parse(new TextDecoder().decode(body)); } catch { return body; }
  if (!parsed.model || !ADAPTIVE_ONLY_MODELS.test(parsed.model) || parsed.thinking?.type !== 'enabled') return body;
  const budget = parsed.thinking.budget_tokens ?? 8000;
  const effort = budget <= 4096 ? 'low' : budget <= 16384 ? 'medium' : 'high';
  parsed.thinking = { type: 'adaptive' };
  parsed.output_config = { ...(parsed.output_config ?? {}), effort: (parsed.output_config?.effort as string) ?? effort };
  return new TextEncoder().encode(JSON.stringify(parsed));
}

function filterHeaders(src: Headers, strip: Set<string>): Headers {
  const out = new Headers();
  src.forEach((v, k) => {
    if (!strip.has(k.toLowerCase())) out.append(k, v);
  });
  return out;
}

const PASSTHROUGH_PREFIXES = [
  '/anthropic/',
  '/openai/',
  '/google-ai-studio/',
  '/compat/',
] as const;

function isProviderPrefixedPath(pathname: string): boolean {
  return PASSTHROUGH_PREFIXES.some((prefix) => pathname.startsWith(prefix));
}

function isOpenAIChatPath(pathname: string): boolean {
  return pathname === '/v1/chat/completions' || pathname === '/openai/v1/chat/completions';
}

function isOpenAIResponsesPath(pathname: string): boolean {
  return pathname === '/v1/responses'
    || pathname === '/openai/v1/responses'
    || pathname === '/openai/responses'
    || pathname.endsWith('/responses');
}

function isCodexPath(pathname: string): boolean {
  return pathname.includes('/backend-api/codex') || pathname.startsWith('/providers/codex');
}

function extractAntigravityModel(bodyBytes: Uint8Array): string | undefined {
  try {
    const parsed = JSON.parse(new TextDecoder().decode(bodyBytes));
    if (parsed && typeof parsed.model === 'string') return parsed.model;
  } catch {}
  return undefined;
}

const ANTHROPIC_BEARER_RE = /^Bearer\s+sk-ant-/i;
const ANTHROPIC_KEY_RE = /^sk-ant-/i;

function isCanonicalOpenAIPath(pathname: string, headers: Headers, hasOpenAIKey: boolean): boolean {
  const isModelsPath = pathname === '/v1/models' || pathname.startsWith('/v1/models/');
  // `/v1/models` exists on BOTH APIs, so it is routed by auth style — but an
  // `sk-ant-…` bearer is Anthropic by construction (Claude Code subscription
  // auth sends `authorization: Bearer sk-ant-oat01-…` with no x-api-key).
  // Without this check that OAuth token would be forwarded to the OpenAI
  // upstream: a credential leak, and a guaranteed 401.
  const bearerIsAnthropic = /^Bearer\s+sk-ant-/i.test(headers.get('authorization') ?? '');
  // Anthropic clients on subscription OAuth send Authorization: Bearer without
  // x-api-key — the same shape as OpenAI auth. anthropic-version/-beta headers
  // are a second reliable discriminator: never route those clients to OpenAI.
  const looksAnthropicClient =
    bearerIsAnthropic || headers.has('anthropic-version') || headers.has('anthropic-beta');
  const looksOpenAIAuth =
    !looksAnthropicClient && (hasOpenAIKey || (headers.has('authorization') && !headers.has('x-api-key')));
  return pathname === '/v1/chat/completions'
    || pathname === '/v1/responses'
    || pathname.startsWith('/v1/responses/')
    || (isModelsPath && looksOpenAIAuth);
}

/** POST /v1/messages/count_tokens with the given body. Returns the upstream's
 *  `input_tokens` number or null on any failure. count_tokens is documented
 *  as a free endpoint (no input-token billing) — we use it once per request
 *  on the PRE-COMPRESSION body to get the ground-truth baseline. Actual
 *  post-compression tokens already come back free in the /v1/messages usage
 *  block (input_tokens + cache_create + cache_read), so no second probe. */
/** Refusal sniffer with lossless replay. For SSE, buffers only until the
 *  first sign of real content (content_block_delta) — normal responses pay
 *  ~first-token latency and then keep streaming; refusals end tiny (no
 *  deltas) and are detected at the end of the stream. For JSON, buffers the
 *  body (refusals have empty content). Fail-open: buffer cap exceeded or
 *  unknown format → verdict 'ok'. */
const REFUSAL_SNIFF_BUFFER_CAP = 256 * 1024;

async function sniffRefusal(res: Response): Promise<{ verdict: 'refusal' | 'ok'; replay: Response }> {
  const contentType = res.headers.get('content-type') ?? '';
  if (!res.ok || res.body === null) return { verdict: 'ok', replay: res };

  const replayOf = (body: BodyInit | ReadableStream<Uint8Array>): Response =>
    new Response(body as BodyInit, { status: res.status, statusText: res.statusText, headers: res.headers });

  if (contentType.includes('text/event-stream')) {
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    const decoder = new TextDecoder();
    let seen = '';
    let buffered = 0;
    let verdict: 'refusal' | 'ok' | undefined;
    let ended = false;
    while (verdict === undefined) {
      const { done, value } = await reader.read();
      if (done) {
        ended = true;
        verdict = /"stop_reason"\s*:\s*"refusal"/.test(seen) && !/"type"\s*:\s*"content_block_delta"/.test(seen)
          ? 'refusal'
          : 'ok';
        break;
      }
      chunks.push(value);
      buffered += value.byteLength;
      seen += decoder.decode(value, { stream: true });
      if (/"type"\s*:\s*"content_block_delta"/.test(seen)) verdict = 'ok';
      else if (buffered > REFUSAL_SNIFF_BUFFER_CAP) verdict = 'ok'; // fail-open
    }
    const replayBody = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const c of chunks) controller.enqueue(c);
        if (ended) controller.close();
      },
      async pull(controller) {
        const { done, value } = await reader.read();
        if (done) controller.close();
        else controller.enqueue(value);
      },
      cancel(reason) {
        void reader.cancel(reason);
      },
    });
    return { verdict, replay: replayOf(replayBody) };
  }

  if (contentType.includes('application/json')) {
    const buf = new Uint8Array(await res.arrayBuffer());
    let verdict: 'refusal' | 'ok' = 'ok';
    try {
      const json = JSON.parse(new TextDecoder().decode(buf)) as {
        stop_reason?: unknown;
        content?: Array<{ type?: string; text?: string }>;
      };
      const hasText = Array.isArray(json.content)
        && json.content.some((b) => b?.type === 'text' && typeof b.text === 'string' && b.text.length > 0);
      if (json.stop_reason === 'refusal' && !hasText) verdict = 'refusal';
    } catch {
      // non-JSON body despite the content-type — fail-open
    }
    return { verdict, replay: replayOf(buf as BufferSource as BodyInit) };
  }

  return { verdict: 'ok', replay: res };
}

/** anthropic-beta values count_tokens has rejected in this process. The client
 *  (e.g. Claude Code) may send betas that /v1/messages accepts but
 *  /v1/messages/count_tokens does not; we learn them from the 400 and drop them. */
const MAX_COUNT_TOKENS_REJECTED_BETAS = 64;
const countTokensRejectedBetas = new Set<string>();

const REJECTED_BETA_RE = /Unexpected value\(s\) (.+?) for the `anthropic-beta` header/;
const SAFE_ERROR_TOKEN_RE = /^[A-Za-z0-9_.-]{1,64}$/;

/** Extract the beta names a count_tokens 400 complained about (backtick-quoted). */
export function parseRejectedBetas(errorBody: string): string[] {
  let msg = errorBody;
  try {
    const j = JSON.parse(errorBody) as { error?: { message?: unknown } };
    if (typeof j?.error?.message === 'string') msg = j.error.message;
  } catch { /* not JSON — scan raw text */ }
  const m = REJECTED_BETA_RE.exec(msg);
  if (!m) return [];
  return [...(m[1] ?? '').matchAll(/`([^`]+)`/g)]
    .map((x) => (x[1] ?? '').trim())
    .filter((b) => b.length > 0 && b.length <= 128);
}

/** Remember a rejected beta with a hard cap so a long-running proxy cannot grow unboundedly. */
export function rememberRejectedBeta(beta: string): boolean {
  if (countTokensRejectedBetas.has(beta)) return false;
  if (countTokensRejectedBetas.size >= MAX_COUNT_TOKENS_REJECTED_BETAS) {
    const oldest = countTokensRejectedBetas.values().next().value;
    if (oldest !== undefined) countTokensRejectedBetas.delete(oldest);
  }
  countTokensRejectedBetas.add(beta);
  return true;
}

/** Format a count_tokens HTTP failure as status + safe error.type only (never raw upstream text). */
export function formatCountTokensHttpError(status: number, errorBody: string): string {
  try {
    const j = JSON.parse(errorBody) as { error?: { type?: unknown } };
    if (typeof j?.error?.type === 'string' && SAFE_ERROR_TOKEN_RE.test(j.error.type)) {
      return `http_${status}:${j.error.type}`;
    }
  } catch { /* non-JSON body — keep status only */ }
  return `http_${status}`;
}

function dropRejectedBetas(headers: Headers): void {
  const raw = headers.get('anthropic-beta');
  if (!raw || countTokensRejectedBetas.size === 0) return;
  const kept = raw.split(',').map((b) => b.trim()).filter((b) => b && !countTokensRejectedBetas.has(b));
  if (kept.length) headers.set('anthropic-beta', kept.join(','));
  else headers.delete('anthropic-beta');
}

/** Test hook. */
export function resetCountTokensRejectedBetasForTests(): void {
  countTokensRejectedBetas.clear();
}

async function countTokensUpstream(
  countTokensUrl: string,
  body: Uint8Array,
  headers: Headers,
  onError?: (reason: string) => void,
  retried = false,
): Promise<number | null> {
  try {
    headers = new Headers(headers);
    dropRejectedBetas(headers);
    const res = await fetch(countTokensUrl, {
      method: 'POST',
      headers,
      body: body as unknown as BodyInit,
    });
    if (res.status === 400 && !retried) {
      const text = await res.text().catch(() => '');
      const rejected = parseRejectedBetas(text);
      let learned = false;
      for (const b of rejected) {
        if (rememberRejectedBeta(b)) learned = true;
      }
      if (learned) {
        return countTokensUpstream(countTokensUrl, body, headers, onError, true);
      }
      onError?.(formatCountTokensHttpError(400, text));
      return null;
    }
    if (!res.ok) {
      const text = await res.text().catch(() => '');
      onError?.(formatCountTokensHttpError(res.status, text));
      return null;
    }
    const json = (await res.json()) as { input_tokens?: unknown };
    if (typeof json.input_tokens === 'number') return json.input_tokens;
    onError?.('no_input_tokens_in_response');
    return null;
  } catch (e) {
    const errName = (e as Error)?.name;
    onError?.(
      typeof errName === 'string' && SAFE_ERROR_TOKEN_RE.test(errName)
        ? `fetch_error:${errName}`
        : 'fetch_error',
    );
    return null;
  }
}

/** Resolve upstream URLs from config. Pure — unit-testable. */
/** Linear trailing-slash strip (a slash-run regex anchored at $ is quadratic). */
function stripTrailingSlashes(s: string): string {
  let end = s.length;
  while (end > 0 && s.charCodeAt(end - 1) === 0x2f) end--;
  return s.slice(0, end);
}

export function resolveUpstreams(config: ProxyConfig): {
  anthropic: string;
  openai: string;
  stripOpenAIV1: boolean;
} {
  if (config.provider === 'cloudflare-ai-gateway') {
    const base = stripTrailingSlashes(config.gatewayBaseUrl ?? '');
    if (!base) {
      throw new Error(
        "provider 'cloudflare-ai-gateway' requires gatewayBaseUrl (OMNIGLYPH_GATEWAY_BASE_URL)",
      );
    }
    return { anthropic: `${base}/anthropic`, openai: `${base}/openai`, stripOpenAIV1: true };
  }
  return {
    anthropic: stripTrailingSlashes(config.upstream ?? DEFAULT_UPSTREAM),
    openai: stripTrailingSlashes(config.openAIUpstream ?? DEFAULT_OPENAI_UPSTREAM),
    stripOpenAIV1: false,
  };
}

/** Parse OMNIGLYPH_GATEWAY_HEADERS — JSON object or `k=v;k2=v2`. */
export function parseGatewayHeaders(spec: string | undefined): Record<string, string> {
  if (!spec) return {};
  const trimmed = spec.trim();
  if (trimmed.startsWith('{')) {
    const obj = JSON.parse(trimmed) as Record<string, unknown>;
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(obj)) out[k] = String(v);
    return out;
  }
  const out: Record<string, string> = {};
  for (const pair of trimmed.split(';')) {
    const i = pair.indexOf('=');
    if (i <= 0) continue;
    out[pair.slice(0, i).trim()] = pair.slice(i + 1).trim();
  }
  return out;
}

/** Session identity for the warm-prefix guard: the first user message pins a
 *  Claude Code conversation across turns (its text never changes as the
 *  session grows). Cheap prefix key — no hashing on the hot path. */
/** Conversation key for failure capture: client session header, else the
 *  first user message (model-independent, so a mid-session model switch
 *  still pairs with the previous request). */
function captureKeyOf(headers: Headers, bodyIn: Uint8Array): string | null {
  const h = headers.get('x-claude-code-session-id') ?? headers.get('x-session-id');
  if (h) return `h:${h}`;
  try {
    const obj = JSON.parse(new TextDecoder().decode(bodyIn)) as {
      messages?: Array<{ role?: unknown; content?: unknown }>;
    };
    const first = (obj.messages ?? []).find((m) => m?.role === 'user');
    if (!first) return null;
    const c = typeof first.content === 'string' ? first.content : JSON.stringify(first.content);
    return `m:${c.length}|${c.slice(0, 200)}`;
  } catch {
    return null;
  }
}

function sessionKeyOf(bodyIn: Uint8Array): string | null {
  try {
    const obj = JSON.parse(new TextDecoder().decode(bodyIn)) as {
      model?: unknown; messages?: Array<{ role?: unknown; content?: unknown }>;
    };
    const first = (obj.messages ?? []).find((m) => m?.role === 'user');
    if (!first) return null;
    const c = typeof first.content === 'string' ? first.content : JSON.stringify(first.content);
    return `${String(obj.model)}|${c.length}|${c.slice(0, 160)}`;
  } catch {
    return null;
  }
}

/** Estimate the text tokens Anthropic already holds cached for this request:
 *  everything up to the caller's LAST cache_control marker, at the ~4 chars/
 *  token convention. Uses the truncated JSON body's byte length, which counts
 *  JSON syntax too — a deliberate slight overestimate, so the flip gate errs
 *  toward "do no harm". 0 when the caller never marked anything (nothing was
 *  cached as text, so there is no prefix to re-pay). */
function estimateWarmPrefixTokens(bodyIn: Uint8Array): number {
  const truncated = buildCacheablePrefixCountTokensBody(bodyIn);
  if (!truncated) return 0;
  return Math.ceil(truncated.byteLength / 4);
}

const CHATGPT_UPSTREAM = 'https://chatgpt.com';

function extractHostname(hostHeader: string | null): string | null {
  if (!hostHeader) return null;
  const trimmed = hostHeader.trim().toLowerCase();
  if (!trimmed) return null;
  if (trimmed.startsWith('[')) {
    const end = trimmed.indexOf(']');
    return end >= 0 ? trimmed.slice(1, end) : trimmed;
  }
  const colon = trimmed.indexOf(':');
  return colon >= 0 ? trimmed.slice(0, colon) : trimmed;
}

function isChatGPTCodexPath(pathname: string): boolean {
  const normalized = pathname.replace(/^\/providers\/codex(?=\/)/, '');
  return (
    normalized === '/backend-api/codex/responses' ||
    normalized === '/backend-api/codex/responses/compact' ||
    normalized === '/backend-api/codex/models' ||
    normalized.startsWith('/backend-api/codex/models/')
  );
}

/** Resolve the OpenAI/ChatGPT origin when the operator has not explicitly pinned
 *  `OPENAI_UPSTREAM` or Cloudflare AI Gateway. Codex CLI authenticates against
 *  `chatgpt.com/backend-api/codex/*` under ChatGPT OAuth and `api.openai.com`
 *  under API keys, so routing by Host or `/backend-api/codex/*` lets both modes
 *  work through `OmniGlyph warp -- codex` without manual upstream overrides. */
function resolveOpenAIUpstream(
  req: Request,
  pathname: string,
  openAIUpstream: string,
  config: ProxyConfig,
): string {
  if (config.openAIUpstream || config.provider === 'cloudflare-ai-gateway') {
    return openAIUpstream;
  }
  const host = extractHostname(req.headers.get('host'));
  if (host === 'chatgpt.com' || isChatGPTCodexPath(pathname)) {
    return CHATGPT_UPSTREAM;
  }
  return openAIUpstream;
}

/** Build the proxy fetch handler. */
export function createProxy(config: ProxyConfig = {}) {
  const modelRoutes = new Map<string, 'openai' | 'cloudflare'>();
  const maxRequestBytes = resolveMaxRequestBytes(config.maxRequestBytes);
  const oversizedBodyPolicy = config.oversizedBodyPolicy ?? 'reject';
  const routes = resolveUpstreams(config);
  const upstream = routes.anthropic;
  const openAIUpstream = routes.openai;
  const passthroughUpstream = config.provider === 'cloudflare-ai-gateway'
    ? stripTrailingSlashes(config.gatewayBaseUrl ?? '')
    : upstream;
  const gatewayHeaders = config.gatewayHeaders ?? {};
  const applyGatewayHeaders = (h: Headers): Headers => {
    for (const [k, v] of Object.entries(gatewayHeaders)) h.set(k, v);
    return h;
  };
  // Sessions whose cached prefix is OURS (we compressed them at least once).
  // Everything else with caller cache_control markers is assumed warm-as-TEXT:
  // flipping it to images re-pays the whole prefix as a 1.25x cache write in
  // one prompt ("instant drain" on a mid-session enable), so the profitability
  // gate gets the burn via priorWarmTokens. In-memory only: after a proxy
  // restart, previously-imaged sessions read as warm text and fail closed to
  // passthrough — lost savings, never a surprise re-pay. LRU-capped.
  const imagedSessions = new Map<string, true>();
  const IMAGED_SESSIONS_CAP = 1024;
  const markImaged = (key: string | null): void => {
    if (key === null) return;
    if (imagedSessions.size >= IMAGED_SESSIONS_CAP && !imagedSessions.has(key)) {
      const oldest = imagedSessions.keys().next().value;
      if (oldest !== undefined) imagedSessions.delete(oldest);
    }
    imagedSessions.set(key, true);
  };

  const prevRequests = config.onFailureCapture ? new PreviousRequestStore() : undefined;

  return async function handle(req: Request): Promise<Response> {
    const t0 = Date.now();
    const url = new URL(req.url);
    const path = url.pathname + url.search;

    // reqBodyBytes: kept for lazy gzip on 4xx. reqBodySha8: computed eagerly for correlation.
    let reqBodyBytes: Uint8Array | undefined;
    let reqBodySha8: string | undefined;
let responseContentType: string | undefined;
    let responseContentEncoding: string | undefined;
    let reqBodySha256: string | undefined;
    // Set once the transform returns; read by fire() at event time.
    let transformMs: number | undefined;
    // Why the baseline count_tokens probe failed (status + upstream error), if it did.
    let baselineProbeError: string | undefined;

    const fire = (
      status: number,
      info?: TransformInfo,
      error?: string,
      firstByteMs?: number,
      usage?: Usage,
      errorBody?: string,
      measurement?: OutputMeasurement,
      stopReason?: string,
    ): void => {
      const is4xx = status >= 400 && status < 500;
      // Gzip body lazily (only on 4xx). Async IIFE keeps fire() synchronous.
      const finalize = async (): Promise<void> => {
        let reqBodyGz: Uint8Array | undefined;
        if (config.captureErrorReqBody && is4xx && reqBodyBytes && reqBodyBytes.byteLength > 0) {
          try {
            reqBodyGz = await gzipBytes(reqBodyBytes);
          } catch {
            // Non-fatal — drop body sample.
          }
        }
        // Await both count_tokens probes so baseline numbers land on the same event row.
        // Each probe is independent; null leaves the field absent and dashboard math degrades cleanly.
        if (info && baselineStatusApplies) {
          // Track both halves so the dashboard can gate on probe completeness (partial vs ok).
          // A missing cacheable-prefix probe must NOT be treated as cacheable=0 — that fabricates savings.
          let baselineResolved: number | null = null;
          let cacheableExpected = false;
          let cacheableResolved: number | null = null;
          if (baselinePromise) {
            try {
              baselineResolved = await baselinePromise;
              if (baselineResolved !== null) info.baselineTokens = baselineResolved;
            } catch {
              /* probe threw — drop */
            }
          }
          if (baselineCacheablePromise) {
            cacheableExpected = true;
            try {
              cacheableResolved = await baselineCacheablePromise;
              if (cacheableResolved !== null) info.baselineCacheableTokens = cacheableResolved;
            } catch {
              /* probe threw */
            }
          }
          if (baselineResolved === null) {
            info.baselineProbeStatus = 'failed';
            if (baselineProbeError) info.baselineProbeError = baselineProbeError;
          } else if (cacheableExpected && cacheableResolved === null) {
            info.baselineProbeStatus = 'partial'; // dashboard excludes row; must not treat as cacheable=0
          } else if (threadContinue) {
            // Delta-only baseline vs full-thread usage: rollups must exclude the row.
            info.baselineProbeStatus = 'partial';
          } else {
            info.baselineProbeStatus = 'ok';
          }
        }
        if (info && threadContinue) info.threadContinue = true;
        await config.onRequest?.({
          method: req.method,
          path: url.pathname,
          model: requestModel,
          status,
          durationMs: Date.now() - t0,
          firstByteMs,
          info,
          usage,
          error,
          errorBody,
          reqBodySha8,
          reqBodyGz,
          measurement,
          stopReason,
        });
      };
      void finalize();
    };

    // Transform only known shapes; everything else passes through.
    const providerPrefixed = isProviderPrefixedPath(url.pathname);
    const isMessages = req.method === 'POST' && isAnthropicMessagesPath(url.pathname);
    const isOpenAIChat = req.method === 'POST' && isOpenAIChatPath(url.pathname);
    const isOpenAIResponses = req.method === 'POST' && isOpenAIResponsesPath(url.pathname);
    const isAntigravity = req.method === 'POST' && isAntigravityInferencePath(url.pathname);
    const isGoogle = req.method === 'POST' && isGoogleInferencePath(url.pathname);
    const isCodex = isCodexPath(url.pathname);
    const isOpenAIPath = isCanonicalOpenAIPath(
      url.pathname,
      req.headers,
      config.openAIApiKey !== undefined,
    );
    const codexUpstream = 'https://chatgpt.com';
    const googleUpstream = 'https://generativelanguage.googleapis.com';
    const antigravityUpstream = 'https://daily-cloudcode-pa.googleapis.com';
    const bypassHeader = req.headers.get('x-omniglyph-bypass');
    const bypass = bypassHeader !== null && !/^(?:0|false|off|no)$/i.test(bypassHeader.trim());

    const upstreamBase = providerPrefixed
      ? passthroughUpstream
      : isCodex
        ? resolveOpenAIUpstream(req, url.pathname, openAIUpstream, config)
        : isAntigravity
          ? antigravityUpstream
          : isGoogle
            ? googleUpstream
            : isOpenAIPath
              ? resolveOpenAIUpstream(req, url.pathname, openAIUpstream, config)
              : upstream;

    let bodyOut: BodyInit | null;
    let info: TransformInfo | undefined;
    let requestModel: string | undefined;

    // Two count_tokens probes on the pre-compression body (see the HISTORY_CACHE_MODEL design note (omniglyph-history mirror)):
    //   baselinePromise          → full-body input_tokens
    //   baselineCacheablePromise → input_tokens truncated at last cache_control marker
    // Dashboard combines them for cache-aware baseline. Both run in parallel with the main forward.
    let baselinePromise: Promise<number | null> | undefined;
    let baselineCacheablePromise: Promise<number | null> | undefined;
    let baselineStatusApplies = false;
    /** Original pre-transform body — fuel for the retry-on-refusal. */
    let originalBody: Uint8Array | undefined;
    /** Untouched client body (failure capture only). */
    let rawClientBody: Uint8Array | undefined;
    // Server-side thread continuation: the probe sees only the delta, while usage
    // bills the server-held thread too, so the pair is not a counterfactual.
    let threadContinue = false;
    let responsesStreaming = false;
    let inboundBodyDecoded = false;
    const inboundEncodings = parseContentEncodings(req.headers.get('content-encoding'));

    if (bypass && isOpenAIResponses) {
      responsesStreaming = await readStreamFieldFromClone(req, config.decompressRequestBody);
    }

    if ((isMessages || isOpenAIChat || isOpenAIResponses || isAntigravity || isGoogle) && !bypass) {
      const isBypass = isOpenAIResponses && bypass;
      const canStreamOversized =
        !isBypass &&
        oversizedBodyPolicy === 'passthrough' &&
        !(isMessages && modelRoutes.size > 0);
      const bounded = await readBodyBounded(req, maxRequestBytes, canStreamOversized);
      if (!bounded.ok) {
        if (canStreamOversized) {
          bodyOut = bounded.restoredBody ?? null;
        } else {
          const message = `request body exceeds the ${maxRequestBytes}-byte OmniGlyph limit (${bounded.declaredBytes !== undefined ? `declared ${bounded.declaredBytes}` : `read ${bounded.observedBytes}`} bytes)`;
          const err = isMessages ? { type: 'error', error: { type: 'request_too_large', message } } : { error: { type: 'request_too_large', message } };
          fire(413, undefined, message);
          return new Response(JSON.stringify(err), { status: 413, headers: { 'content-type': 'application/json' } });
        }
      } else {
        let bodyIn: Uint8Array = bounded.bytes;
        let skipTransformReason: string | undefined;
        if (inboundEncodings.length > 0) {
          const decoded = await decompressInboundBody(inboundEncodings, bounded.bytes, maxRequestBytes, config.decompressRequestBody);
          if (decoded.ok) {
            bodyIn = decoded.bytes;
            inboundBodyDecoded = true;
          } else if (decoded.reason === 'too_large') {
            if (canStreamOversized) {
              skipTransformReason = 'body_too_large';
            } else {
              const message = `decompressed request body exceeds the ${maxRequestBytes}-byte OmniGlyph limit (compressed ${bounded.bytes.byteLength})`;
              const err = isMessages ? { type: 'error', error: { type: 'request_too_large', message } } : { error: { type: 'request_too_large', message } };
              fire(413, undefined, message);
              return new Response(JSON.stringify(err), { status: 413, headers: { 'content-type': 'application/json' } });
            }
          } else {
            skipTransformReason = decoded.reason === 'unsupported' ? 'unsupported_encoding' : 'invalid_encoding';
          }
        }
        if (skipTransformReason) {
          bodyOut = bounded.bytes as unknown as BodyInit;
          reqBodyBytes = bounded.bytes;
          if (bounded.bytes.byteLength > 0) {
            reqBodySha256 = await sha256Bytes(bounded.bytes);
            reqBodySha8 = reqBodySha256.slice(0, 8);
          }
          info = {
            compressed: false,
            reason: skipTransformReason,
            origChars: 0,
            compressedChars: 0,
            imageCount: 0,
            imageBytes: 0,
            staticChars: 0,
            dynamicChars: 0,
            dynamicBlockCount: 0,
          };
        } else {
      originalBody = bodyIn;
      rawClientBody = bodyIn;
      try {
        const transformOpts =
          typeof config.transform === 'function' ? config.transform() : config.transform;
        // Fail-closed: unreadable model → no compression, not a risky guess.
        const model = isAntigravity
          ? extractAntigravityModel(bodyIn)
          : isGoogle
            ? (parseGoogleModelFromPath(url.pathname) ?? readModelField(bodyIn))
            : readModelField(bodyIn);
        requestModel = model ?? undefined;
        // /v1/messages is only a wire schema: Claude Code can target a non-
        // Anthropic model (for example a GPT base). Do not apply Claude's
        // renderer or Anthropic count_tokens merely because the route is
        // Messages-shaped. Non-Anthropic Messages requests fail closed to
        // passthrough until a model-aware Messages→GPT transform exists.
        const messagesAnthropic = isMessages && isClaudeModel(model);
        const isGoogleOrAntigravity = isAntigravity || isGoogle;
        const modelOk = isMessages
          ? messagesAnthropic && isOmniGlyphSupportedModel(model)
          : isGoogleOrAntigravity
            ? isOmniGlyphSupportedModel(model)
            : isOmniGlyphSupportedGptModel(model);
        // Supported but unverified (e.g. Grok without an operator ack): stays
        // text-only, fail-closed, until OMNIGLYPH_UNVERIFIED_MODELS explicitly
        // acks the risk (or OmniGlyph's own reading receipt clears the base).
        const imageOk = modelOk && isModelImageable(model);
        // Unsupported/unverified model → a true passthrough: no break-even
        // compression (a text-only model may not accept injected image blocks
        // at all, and an unverified one hasn't proven it can read them back).
        const clientSessionId = req.headers.get('x-claude-code-session-id') ?? undefined;
        let effectiveOpts = imageOk
          ? transformOpts
          : { ...transformOpts, compress: false };
        if (clientSessionId) {
          effectiveOpts = { ...effectiveOpts, claudeCodeSessionId: clientSessionId };
        }
        effectiveOpts = withClientToolRoundShape(effectiveOpts, req.headers);
        // Mid-session enable guard (Anthropic wire only — cache_control is a
        // Messages concept): a session we have never imaged, arriving with
        // caller markers, holds its prefix cached as TEXT. Feed the gate the
        // one-prompt re-pay burn so it only flips when imaging still wins.
        // An explicit config priorWarmTokens wins over the estimate.
        const sessionKey = isMessages && messagesAnthropic ? sessionKeyOf(bodyIn) : null;
        if (
          isMessages && messagesAnthropic
          && effectiveOpts?.priorWarmTokens === undefined
          && (sessionKey === null || !imagedSessions.has(sessionKey))
        ) {
          const warm = estimateWarmPrefixTokens(bodyIn);
          if (warm > 0) effectiveOpts = { ...effectiveOpts, priorWarmTokens: warm };
        }
        const r = isAntigravity
          ? await transformAntigravityGenerateContent(bodyIn, effectiveOpts)
          : isGoogle
            ? await transformGoogleGenerateContent(bodyIn, model!, effectiveOpts)
            : isMessages
              ? await transformRequest(bodyIn, effectiveOpts)
              : isOpenAIChat
                ? await transformOpenAIChatCompletions(bodyIn, effectiveOpts)
                : await transformOpenAIResponses(bodyIn, effectiveOpts);
        if (r.info.compressed) markImaged(sessionKey);
        if (!modelOk) r.info.reason = 'unsupported_model';
        else if (!imageOk) r.info.reason = 'model_unverified';
        bodyOut = r.body as unknown as BodyInit; // TS narrows Uint8Array away from BodyInit
        info = r.info;
        reqBodyBytes = r.body;
        if (r.body.byteLength > 0) {
          reqBodySha8 = await sha8Bytes(r.body);
        }

        if (isMessages && messagesAnthropic) {
          baselineStatusApplies = true;
          threadContinue = isThreadContinuation(bodyIn);
          // Probes fire on the ORIGINAL body before the main forward so all three overlap.
          // count_tokens is not billed; ~30-80ms latency is hidden by the main forward.
          const ctBody = buildBaselineCountTokensBody(bodyIn);
          if (ctBody) {
            const ctHeaders = stripApiKeyOnlyBetas(applyGatewayHeaders(filterHeaders(req.headers, STRIP_REQ_HEADERS)));
            ctHeaders.delete('content-encoding');
            ctHeaders.set('content-type', 'application/json');
            if (config.apiKey) ctHeaders.set('x-api-key', config.apiKey);
            // Mirror the actual outbound request base+path: count_tokens lives at
            // `<messages-path>/count_tokens`, so provider-prefixed routes like
            const ctBase = providerPrefixed ? passthroughUpstream : upstream;
            const ctUrl = ctBase + url.pathname + '/count_tokens';
            baselinePromise = countTokensUpstream(ctUrl, ctBody, ctHeaders, (reason) => {
              baselineProbeError = reason;
            });
            // Null = no markers → cacheable=0 by definition, no probe needed.
            const ctCacheableBody = buildCacheablePrefixCountTokensBody(bodyIn);
            if (ctCacheableBody) {
              baselineCacheablePromise = countTokensUpstream(
                ctUrl,
                ctCacheableBody,
                new Headers(ctHeaders),
              );
            }
          }
        } else if (isOpenAIResponses) {
          responsesStreaming = readStreamField(bodyIn);
          threadContinue = isResponsesContinuation(bodyIn);
        }
      } catch (e) {
        fire(502, undefined, `transform_error: ${(e as Error).message}`);
        return new Response(JSON.stringify({ error: 'OmniGlyph transform failed' }), {
          status: 502,
          headers: { 'content-type': 'application/json' },
        });
      }
        }
      }
    } else if (req.method === 'POST') {
      // The model lives in the body, not the path, so read it here too or the
      // dashboard row has a blank Model and token columns. Label only: the body
      // is forwarded byte-for-byte, no transform, no baseline probe, no
      // accounting change. Never overwrite a model already recovered from the
      // path — Google routes name it there and carry no body `model`.
      //
      // This route also carries uploads and audio, so buffer only what can
      // plausibly be a JSON request naming a model: declared JSON, declared
      // length under the cap. Anything else streams and shows a blank Model, as
      // before. A missing content-length is not evidence of a big body —
      // chunked clients omit it — so only an explicit over-cap declaration
      // disqualifies.
      // A declared length over the sniff cap still disqualifies early, but it is
      // no longer the only bound: an undeclared or under-declared body used to
      // reach `arrayBuffer()` and buffer without limit. Now the read itself stops
      // at the cap and the untouched remainder streams on, so the model label is
      // best-effort and the memory cost is fixed either way.
      const declaredType = req.headers.get('content-type') ?? '';
      const declaredLength = Number(req.headers.get('content-length') ?? NaN);
      const worthSniffing =
        declaredType.toLowerCase().includes('json') &&
        inboundEncodings.length === 0 &&
        !(Number.isFinite(declaredLength) && declaredLength > MODEL_SNIFF_MAX_BYTES);
      if (worthSniffing) {
        const sniffCap = Math.min(MODEL_SNIFF_MAX_BYTES, maxRequestBytes);
        const { prefix, body: restoredBody } = await sniffPrefixRestoringBody(req, sniffCap);
        requestModel ??= readModelField(prefix) ?? undefined;
        bodyOut = restoredBody;
      } else {
        bodyOut = req.body; // pass through unchanged, model stays unknown
      }
    } else {
      bodyOut = req.body; // pass through unchanged
    }

    const outHeaders = filterHeaders(req.headers, STRIP_REQ_HEADERS);
    if (inboundBodyDecoded) outHeaders.delete('content-encoding');
    if (isOpenAIPath && !isCodex) {
      outHeaders.delete('x-api-key');
      const anthropicHeaders: string[] = [];
      outHeaders.forEach((_value, name) => {
        if (name.toLowerCase().startsWith('anthropic-')) anthropicHeaders.push(name);
      });
      for (const name of anthropicHeaders) outHeaders.delete(name);
      if (ANTHROPIC_BEARER_RE.test(outHeaders.get('authorization') ?? '')) {
        outHeaders.delete('authorization');
      }
      if (config.openAIApiKey) outHeaders.set('authorization', `Bearer ${config.openAIApiKey}`);
    } else if (isGoogle || isAntigravity || isCodex) {
      // Inbound non-Anthropic credential is preserved; never forward an Anthropic key/OAuth bearer.
      if (ANTHROPIC_BEARER_RE.test(outHeaders.get('authorization') ?? '')) {
        outHeaders.delete('authorization');
      }
      if (ANTHROPIC_KEY_RE.test(outHeaders.get('x-api-key') ?? '')) {
        outHeaders.delete('x-api-key');
      }
    } else if (config.apiKey && (!providerPrefixed || url.pathname.startsWith('/anthropic/'))) {
      outHeaders.set('x-api-key', config.apiKey);
    }

    applyGatewayHeaders(outHeaders);
    if (!isOpenAIPath) stripApiKeyOnlyBetas(outHeaders);
    if (isMessages && !isOpenAIPath) {
      if (bodyOut instanceof Uint8Array) bodyOut = fixLegacyThinking(bodyOut) as unknown as BodyInit;
      if (originalBody) originalBody = fixLegacyThinking(originalBody);
    }
    if (!isOpenAIPath && isMessages && isApiKeyAuth(outHeaders)) {
      sanitizeApiKeyHeaders(outHeaders);
      if (bodyOut instanceof Uint8Array) bodyOut = sanitizeApiKeyBody(bodyOut) as unknown as BodyInit;
      else if (typeof bodyOut === 'string') bodyOut = sanitizeApiKeyBody(new TextEncoder().encode(bodyOut)) as unknown as BodyInit;
      if (originalBody) originalBody = sanitizeApiKeyBody(originalBody);
    }
    if (isOpenAIPath && !isChatGPTCodexPath(path) && isOpenAIApiKeyAuth(outHeaders)) {
      sanitizeOpenAIApiKeyHeaders(outHeaders);
      if (bodyOut instanceof Uint8Array) bodyOut = sanitizeApiKeyBody(bodyOut) as unknown as BodyInit;
      else if (typeof bodyOut === 'string') bodyOut = sanitizeApiKeyBody(new TextEncoder().encode(bodyOut)) as unknown as BodyInit;
    }

    // Gateway OpenAI routes drop the `/v1` prefix; provider-prefixed passthrough
    // routes keep their full path so ocproxy-style upstreams see `/openai/*`,
    // `/google-ai-studio/*`, etc. exactly as the client sent them.
    const outPathRaw = isOpenAIPath && routes.stripOpenAIV1 ? path.replace(/^\/v1(?=\/)/, '') : path;
    const outPath = outPathRaw.replace(/^\/providers\/codex(?=\/)/, '');
    const upstreamUrl = upstreamBase + outPath;
    let upstreamRes: Response;
    try {
      upstreamRes = await fetch(upstreamUrl, {
        method: req.method,
        headers: outHeaders,
        body: bodyOut,
        // duplex is required by spec when sending a stream as body
        ...(bodyOut instanceof ReadableStream ? { duplex: 'half' } : {}),
      } as RequestInit);
    } catch (e) {
      fire(502, info, `upstream_error: ${(e as Error).message}`);
      return new Response(JSON.stringify({ error: 'omniglyph upstream unreachable' }), {
        status: 502,
        headers: { 'content-type': 'application/json' },
      });
    }

    let healNote: string | undefined;
    const bodyOutAtSend = bodyOut;
    if (
      upstreamRes.status === 400 &&
      isMessages &&
      (bodyOut instanceof Uint8Array || typeof bodyOut === 'string')
    ) {
      try {
        const errPeek = await upstreamRes.clone().text();
        if (
          errPeek.includes('Invalid `signature` in `thinking` block') ||
          errPeek.includes('bound to a different conversation')
        ) {
          const bodyStr = typeof bodyOut === 'string' ? bodyOut : new TextDecoder().decode(bodyOut);
          const parsed = JSON.parse(bodyStr) as { messages?: Message[] };
          if (Array.isArray(parsed.messages)) {
            const cleaned = dropThinkingBlocks(parsed.messages);
            if (cleaned !== parsed.messages) {
              parsed.messages = cleaned;
              const healedBody = new TextEncoder().encode(JSON.stringify(parsed));
              console.warn(
                '[OmniGlyph heal] detected thinking signature mismatch 400; retrying upstream with stripped thinking blocks',
              );
              bodyOut = healedBody as unknown as BodyInit;
              const retryRes = await fetch(upstreamUrl, {
                method: req.method,
                headers: outHeaders,
                body: healedBody,
              } as RequestInit);
              upstreamRes = retryRes;
              healNote = `healed: retried with stripped thinking blocks -> ${retryRes.status}`;
            } else {
              healNote = 'heal skipped: dropThinkingBlocks changed nothing';
            }
          } else {
            healNote = 'heal skipped: body has no messages array';
          }
        }
      } catch (e) {
        healNote = `heal error: ${(e as Error).message}`;
        // If peek or retry fails, continue with original response
      }
    }

    // Retry-on-refusal (upstream #37): a classifier refusal on a TRANSFORMED
    // request is stochastic per call — the same content without images
    // usually passes. Re-sends the original body ONCE; fail-open on any
    // retry failure (the original refusal is delivered).
    if (
      isMessages &&
      info?.compressed === true &&
      originalBody !== undefined &&
      config.retryRefusalWithOriginal !== false &&
      upstreamRes.ok
    ) {
      const sniff = await sniffRefusal(upstreamRes);
      if (sniff.verdict === 'refusal') {
        try {
          const retryRes = await fetch(upstreamUrl, {
            method: req.method,
            headers: outHeaders,
            body: originalBody as BufferSource as BodyInit,
          });
          info.refusalRetried = true;
          upstreamRes = retryRes;
        } catch {
          upstreamRes = sniff.replay; // retry unreachable → serve the original refusal
        }
      } else {
        upstreamRes = sniff.replay;
      }
    }

    const firstByteMs = Date.now() - t0;

    // Failure-only capture: previous request lives in RAM; disk only on failure.
    if (prevRequests && isMessages && rawClientBody && rawClientBody.byteLength > 0) {
      try {
        const key = captureKeyOf(req.headers, rawClientBody);
        const failed = upstreamRes.status >= 400 || healNote !== undefined;
        const nowIso = new Date().toISOString();
        const hdrs = redactHeaders(req.headers);
        if (failed) {
          const prev = key ? prevRequests.get(key) : undefined;
          const dec = new TextDecoder();
          let errorBody: string | undefined;
          if (upstreamRes.status >= 400) {
            try { errorBody = (await upstreamRes.clone().text()).slice(0, 8192); } catch { /* ignore */ }
          }
          const sentBytes = bodyOutAtSend instanceof Uint8Array ? bodyOutAtSend : undefined;
          config.onFailureCapture!({
            ts: nowIso,
            method: req.method,
            path,
            status: upstreamRes.status,
            model: requestModel,
            sessionId: key ?? undefined,
            errorBody,
            heal: healNote,
            headers: hdrs,
            requestIn: dec.decode(rawClientBody),
            requestOut: typeof bodyOutAtSend === 'string' ? bodyOutAtSend : sentBytes ? dec.decode(sentBytes) : undefined,
            previous: prev ? { ts: prev.ts, status: prev.status, requestIn: dec.decode(prev.body), headers: prev.headers } : undefined,
          });
        }
        if (key) prevRequests.set(key, { ts: nowIso, status: upstreamRes.status, body: rawClientBody, headers: hdrs });
      } catch {
        // capture must never break the request
      }
    }

    // Tee: client gets one side; scanner reads the other for usage/measurement/error body.
    const { response: teed, usagePromise, errorBodyPromise, measurementPromise, stopReasonPromise } =
      teeForUsage(upstreamRes, isOpenAIResponses && responsesStreaming);

    // Fire event in background once all four resolve (all share the same stream read).
    void Promise.all([
      usagePromise.catch(() => undefined),
      errorBodyPromise.catch(() => undefined),
      measurementPromise.catch(() => undefined),
      stopReasonPromise.catch(() => undefined),
    ]).then(([usage, errorBody, measurement, stopReason]) => {
      if (usage) {
        noteCacheOutcome(
          info?.sessionKey,
          usage.cache_read_input_tokens ?? usage.cached_tokens,
          usage.cache_creation_input_tokens,
        );
      }
      if (upstreamRes.status >= 400 && responseLeftNoCache(upstreamRes.status, errorBody)) {
        markCacheDead(info?.sessionKey);
      }
      return fire(upstreamRes.status, info, undefined, firstByteMs, usage, errorBody, measurement, stopReason);
    });

    return new Response(teed.body, {
      status: upstreamRes.status,
      statusText: upstreamRes.statusText,
      headers: filterHeaders(upstreamRes.headers, STRIP_RES_HEADERS),
    });
  };
}
