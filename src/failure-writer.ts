import * as fs from 'node:fs';
import * as path from 'node:path';
import { gzipSync } from 'node:zlib';
import type { FailureCapture } from './core/failure-capture.js';

/** Writes failure captures as <dir>/<ts>-<status>.json.gz (0600) and keeps the
 *  folder under maxBytes by deleting the oldest files. Never throws. */
export function createFailureWriter(dir: string, maxBytes = 100 * 1024 * 1024) {
  return (c: FailureCapture): void => {
    try {
      fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
      const gz = gzipSync(Buffer.from(JSON.stringify(c)));
      if (gz.byteLength > maxBytes) return;
      const name = `${c.ts.replace(/[:.]/g, '-')}-${c.status}-${process.pid}-${Math.random().toString(36).slice(2, 6)}.json.gz`;
      fs.writeFileSync(path.join(dir, name), gz, { mode: 0o600 });
      enforceCap(dir, maxBytes);
    } catch (e) {
      console.warn(`[OmniGlyph capture] write failed: ${(e as Error).message}`);
    }
  };
}

export function enforceCap(dir: string, maxBytes: number): void {
  const files = fs.readdirSync(dir)
    .filter((f) => f.endsWith('.json.gz'))
    .map((f) => { const p = path.join(dir, f); const s = fs.statSync(p); return { p, size: s.size, m: s.mtimeMs }; })
    .sort((a, b) => a.m - b.m || a.p.localeCompare(b.p));
  let total = files.reduce((n, f) => n + f.size, 0);
  for (const f of files) {
    if (total <= maxBytes) break;
    try { fs.unlinkSync(f.p); total -= f.size; } catch { /* ignore */ }
  }
}
