/** Failure-only request capture (debugging the thinking-signature 400s).
 *
 *  Nothing is written for successful requests. The proxy keeps the previous
 *  request of each session in RAM only; when a request fails (HTTP >= 400, or
 *  the signature-heal path fired) the host writes ONE gzipped JSON file with
 *  the failing request, the previous request of the same session and the
 *  upstream error. The folder is capped by total size (oldest deleted first).
 *  Enabled by default; disable with OMNIGLYPH_FAILURE_CAPTURE=0.
 */

export interface FailureCapture {
  ts: string;
  method: string;
  path: string;
  status: number;
  model?: string;
  sessionId?: string;
  error?: string;
  errorBody?: string;
  /** What the signature-heal did, when it was considered. */
  heal?: string;
  /** Request headers as received, secrets redacted. */
  headers: Record<string, string>;
  /** Client body as received (pre-transform). */
  requestIn?: string;
  /** Body actually sent upstream (post-transform / sanitize / heal). */
  requestOut?: string;
  /** Previous request of the same session (as received), with its status. */
  previous?: { ts: string; status: number; requestIn: string; headers: Record<string, string> };
}

interface PrevEntry { ts: string; status: number; body: Uint8Array; headers: Record<string, string> }

const SECRET_HEADERS = /^(x-api-key|authorization|proxy-authorization|cookie|x-goog-api-key|cf-aig-authorization)$/i;

export function redactHeaders(h: Headers): Record<string, string> {
  const out: Record<string, string> = {};
  h.forEach((v, k) => {
    out[k] = SECRET_HEADERS.test(k) ? `<redacted ${v.length} chars, ends ${v.slice(-4)}>` : v;
  });
  return out;
}

/** In-RAM store of the last request per session. Bounded by count and bytes. */
export class PreviousRequestStore {
  private map = new Map<string, PrevEntry>();
  private bytes = 0;
  constructor(private maxSessions = 32, private maxBytes = 128 * 1024 * 1024) {}

  get(key: string): PrevEntry | undefined { return this.map.get(key); }

  set(key: string, e: PrevEntry): void {
    this.delete(key);
    if (e.body.byteLength > this.maxBytes) return;
    this.map.set(key, e);
    this.bytes += e.body.byteLength;
    while (this.map.size > this.maxSessions || this.bytes > this.maxBytes) {
      const oldest = this.map.keys().next().value;
      if (oldest === undefined) break;
      this.delete(oldest);
    }
  }

  private delete(key: string): void {
    const old = this.map.get(key);
    if (old) { this.bytes -= old.body.byteLength; this.map.delete(key); }
  }

  get size(): number { return this.map.size; }
  get totalBytes(): number { return this.bytes; }
}
