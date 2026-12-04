// Nonogram solver: exact DP line solving + propagation + failed-literal /
// consensus probing + deterministic DFS. No wall-clock, no randomness:
// every decision is a pure function of the puzzle, so output is
// byte-identical across runs. Work is budgeted in line-solve steps
// scaled by puzzle area, never in seconds.
import { readFileSync, writeFileSync, mkdirSync, readdirSync, existsSync } from "node:fs";
import { join } from "node:path";

type Clues = number[][];

let STEPS = 0;
let MAX_STEPS = 60000;

// Reused DP scratch buffers (single-threaded): lineSolve is called tens of
// thousands of times, so allocating its tables per call dominates runtime.
let SCR_FIT = new Uint8Array(4096);
let SCR_FEAS = new Uint8Array(4096);
let SCR_REACH = new Uint8Array(4096);
function scratchFit(size: number): Uint8Array {
  if (size > SCR_FIT.length) SCR_FIT = new Uint8Array(size);
  return SCR_FIT;
}
function scratchFeas(size: number): Uint8Array {
  if (size > SCR_FEAS.length) SCR_FEAS = new Uint8Array(size);
  return SCR_FEAS;
}
function scratchReach(size: number): Uint8Array {
  if (size > SCR_REACH.length) SCR_REACH = new Uint8Array(size);
  return SCR_REACH;
}

function parsePuzzle(text: string): { W: number; H: number; rows: Clues; cols: Clues } {
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const wh = lines[0].trim().split(/\s+/).map(Number);
  const W = wh[0];
  const H = wh[1];
  const rows: Clues = [];
  const cols: Clues = [];
  for (let i = 0; i < H; i++) {
    const parts = lines[1 + i].trim().split(/\s+/).map(Number);
    rows.push(parts.length === 1 && parts[0] === 0 ? [] : parts);
  }
  for (let i = 0; i < W; i++) {
    const parts = lines[1 + H + i].trim().split(/\s+/).map(Number);
    cols.push(parts.length === 1 && parts[0] === 0 ? [] : parts);
  }
  return { W, H, rows, cols };
}

// Exact line solver. Mutates `a` (length n, -1 unknown / 0 empty / 1 filled)
// by forcing every cell that takes the same value in all completions.
// Returns -1 on contradiction, otherwise the number of cells forced.
function lineSolve(clues: number[], a: Int8Array, n: number): number {
  STEPS++;
  const m = clues.length;
  const W1 = m + 1;
  // Fast path: a fully known line needs no DP, just a cheap clue check.
  // (A line only becomes fully known through a lineSolve that already
  // validated it, but trial grids set cells directly, so re-check here.)
  let anyUnknown = false;
  for (let i = 0; i < n; i++) if (a[i] === -1) { anyUnknown = true; break; }
  if (!anyUnknown) {
    let b = 0; let run = 0;
    for (let i = 0; i <= n; i++) {
      if (i < n && a[i] === 1) { run++; continue; }
      if (run > 0) {
        if (b >= m || clues[b] !== run) return -1;
        b++; run = 0;
      }
    }
    return b === m ? 0 : -1;
  }
  // fit[s * m + b]: block b can start at s (cells not empty, next cell not filled)
  const fit = scratchFit(n * Math.max(m, 1));
  fit.fill(0, 0, n * Math.max(m, 1));
  for (let b = 0; b < m; b++) {
    const L = clues[b];
    for (let s = 0; s + L <= n; s++) {
      let ok = true;
      for (let k = 0; k < L; k++) if (a[s + k] === 0) { ok = false; break; }
      if (ok && s + L < n && a[s + L] === 1) ok = false;
      fit[s * m + b] = ok ? 1 : 0;
    }
  }
  // feas[pos * W1 + b]: suffix from pos with blocks b..m-1 placeable.
  const feas = scratchFeas((n + 1) * W1);
  feas.fill(0, 0, (n + 1) * W1);
  feas[n * W1 + m] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    for (let b = m; b >= 0; b--) {
      let v = 0;
      if (b === m) {
        v = a[pos] !== 1 && feas[(pos + 1) * W1 + m] === 1 ? 1 : 0;
      } else if (a[pos] === 1) {
        const L = clues[b];
        if (fit[pos * m + b] === 1) {
          const nxt = pos + L < n ? pos + L + 1 : n;
          v = feas[nxt * W1 + b + 1];
        }
      } else if (a[pos] === 0) {
        v = feas[(pos + 1) * W1 + b];
      } else {
        if (feas[(pos + 1) * W1 + b] === 1) v = 1;
        else {
          const L = clues[b];
          if (fit[pos * m + b] === 1) {
            const nxt = pos + L < n ? pos + L + 1 : n;
            v = feas[nxt * W1 + b + 1];
          }
        }
      }
      feas[pos * W1 + b] = v;
    }
  }
  if (feas[0] !== 1) return -1; // feas[0][0]: no valid completion at all
  // reach[pos * W1 + b]: state (pos, b) reachable from the start.
  const reach = scratchReach((n + 1) * W1);
  reach.fill(0, 0, (n + 1) * W1);
  reach[0] = 1;
  for (let pos = 0; pos < n; pos++) {
    for (let b = 0; b <= m; b++) {
      if (reach[pos * W1 + b] !== 1 || feas[pos * W1 + b] !== 1) continue;
      if (a[pos] === 1) {
        const L = clues[b];
        if (b < m && fit[pos * m + b] === 1) {
          const nxt = pos + L < n ? pos + L + 1 : n;
          reach[nxt * W1 + b + 1] = 1;
        }
      } else if (a[pos] === 0) {
        reach[(pos + 1) * W1 + b] = 1;
      } else {
        reach[(pos + 1) * W1 + b] = 1;
        if (b < m) {
          const L = clues[b];
          if (fit[pos * m + b] === 1) {
            const nxt = pos + L < n ? pos + L + 1 : n;
            reach[nxt * W1 + b + 1] = 1;
          }
        }
      }
    }
  }
  let forced = 0;
  for (let i = 0; i < n; i++) {
    if (a[i] !== -1) continue;
    let filledPos = false;
    let emptyPos = false;
    for (let b = 0; b < m; b++) {
      const L = clues[b];
      const sMin = Math.max(0, i - L + 1);
      for (let s = sMin; s <= i && s + L <= n; s++) {
        if (reach[s * W1 + b] === 1 && fit[s * m + b] === 1) {
          const nxt = s + L < n ? s + L + 1 : n;
          if (feas[nxt * W1 + b + 1] === 1) { filledPos = true; break; }
        }
      }
      if (filledPos) break;
    }
    for (let b = 0; b <= m; b++) {
      if (reach[i * W1 + b] === 1 && feas[(i + 1) * W1 + b] === 1) { emptyPos = true; break; }
    }
    if (!emptyPos) {
      for (let b = 0; b < m; b++) {
        const L = clues[b];
        const s = i - L;
        if (s >= 0 && reach[s * W1 + b] === 1 && fit[s * m + b] === 1 && feas[(i + 1) * W1 + b + 1] === 1) {
          emptyPos = true; break;
        }
      }
    }
    if (!filledPos && !emptyPos) return -1;
    if (filledPos && !emptyPos) { a[i] = 1; forced++; }
    else if (emptyPos && !filledPos) { a[i] = 0; forced++; }
  }
  return forced;
}

class Solver {
  W: number; H: number; rows: Clues; cols: Clues;
  rowLn: Int8Array; colLn: Int8Array;
  constructor(W: number, H: number, rows: Clues, cols: Clues) {
    this.W = W; this.H = H; this.rows = rows; this.cols = cols;
    this.rowLn = new Int8Array(Math.max(W, H));
    this.colLn = new Int8Array(Math.max(W, H));
  }
  // Propagate rows+cols to a fixpoint using dirty flags. Returns false on
  // contradiction, true when stable. Sets (this as any).exhausted on budget.
  exhausted = false;
  propagate(g: Int8Array): boolean {
    const { W, H } = this;
    const rowDirty = new Uint8Array(H).fill(1);
    const colDirty = new Uint8Array(W).fill(1);
    for (;;) {
      if (STEPS > MAX_STEPS) { this.exhausted = true; return false; }
      let anyDirty = false;
      for (let r = 0; r < H; r++) if (rowDirty[r] === 1) { anyDirty = true; break; }
      if (!anyDirty) for (let c = 0; c < W; c++) if (colDirty[c] === 1) { anyDirty = true; break; }
      if (!anyDirty) return true;
      for (let r = 0; r < H; r++) {
        if (rowDirty[r] !== 1) continue;
        rowDirty[r] = 0;
        for (let c = 0; c < W; c++) this.rowLn[c] = g[r * W + c];
        const f = lineSolve(this.rows[r], this.rowLn, W);
        if (f < 0) return false;
        if (f > 0) for (let c = 0; c < W; c++) {
          if (this.rowLn[c] !== g[r * W + c]) { g[r * W + c] = this.rowLn[c]; colDirty[c] = 1; }
        }
        if (STEPS > MAX_STEPS) { this.exhausted = true; return false; }
      }
      for (let c = 0; c < W; c++) {
        if (colDirty[c] !== 1) continue;
        colDirty[c] = 0;
        for (let r = 0; r < H; r++) this.colLn[r] = g[r * W + c];
        const f = lineSolve(this.cols[c], this.colLn, H);
        if (f < 0) return false;
        if (f > 0) for (let r = 0; r < H; r++) {
          if (this.colLn[r] !== g[r * W + c]) { g[r * W + c] = this.colLn[r]; rowDirty[r] = 1; }
        }
        if (STEPS > MAX_STEPS) { this.exhausted = true; return false; }
      }
    }
  }
  isSolved(g: Int8Array): boolean {
    for (let i = 0; i < g.length; i++) if (g[i] === -1) return false;
    return true;
  }
  // One probing round: try a bounded set of the most-constrained unknown
  // cells. Returns "forced" | "consensus" | "none" | "dead" | "budget".
  probeRound(g: Int8Array, maxCand: number, probed?: Set<number>): string {
    const { W, H } = this;
    const rowUnk = new Int16Array(H);
    const colUnk = new Int16Array(W);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++)
      if (g[r * W + c] === -1) { rowUnk[r]++; colUnk[c]++; }
    const cand: number[] = [];
    for (let i = 0; i < g.length; i++) if (g[i] === -1) cand.push(i);
    cand.sort((a, b) => {
      const sa = rowUnk[Math.floor(a / W)] + colUnk[a % W];
      const sb = rowUnk[Math.floor(b / W)] + colUnk[b % W];
      return sa !== sb ? sa - sb : a - b;
    });
    const trials: Int8Array[] = [];
    let tried = 0;
    for (let k = 0; k < cand.length && tried < maxCand; k++) {
      if (this.exhausted) return "budget";
      const idx = cand[k];
      if (probed && probed.has(idx)) continue;
      tried++;
      trials.length = 0;
      let deadSide = -1;
      for (let v = 0; v < 2; v++) {
        const val = v === 0 ? 1 : 0;
        const t = g.slice();
        t[idx] = val;
        if (!this.propagate(t)) {
          if (this.exhausted) return "budget";
          deadSide = val;
          break;
        }
        trials.push(t);
      }
      if (deadSide !== -1) {
        g[idx] = deadSide === 1 ? 0 : 1;
        if (!this.propagate(g)) return this.exhausted ? "budget" : "dead";
        return "forced";
      }
      if (trials.length === 2) {
        let adopted = 0;
        for (let j = 0; j < g.length; j++) {
          if (g[j] === -1 && trials[0][j] !== -1 && trials[0][j] === trials[1][j]) {
            g[j] = trials[0][j]; adopted++;
          }
        }
        if (adopted > 0) {
          if (!this.propagate(g)) return this.exhausted ? "budget" : "dead";
          return "consensus";
        }
        if (probed) probed.add(idx);
      }
    }
    return "none";
  }
  pickCell(g: Int8Array): number {
    const { W, H } = this;
    const rowUnk = new Int16Array(H);
    const colUnk = new Int16Array(W);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++)
      if (g[r * W + c] === -1) { rowUnk[r]++; colUnk[c]++; }
    let best = -1; let bestScore = 1e9;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== -1) continue;
      const s = rowUnk[Math.floor(i / W)] + colUnk[i % W];
      if (s < bestScore) { bestScore = s; best = i; }
    }
    return best;
  }
  // Returns solved grid, false (dead end), or null (budget exhausted).
  search(g: Int8Array, depth: number): Int8Array | false | null {
    if (!this.propagate(g)) return this.exhausted ? null : false;
    if (this.isSolved(g)) return g;
    if (depth === 0) {
      const probed = new Set<number>();
      for (let round = 0; round < 6; round++) {
        const r = this.probeRound(g, 16, probed);
        if (r === "budget") return null;
        if (r === "dead") return false;
        if (r === "none") break;
        if (this.isSolved(g)) return g;
      }
    } else if (depth === 1) {
      const r = this.probeRound(g, 12);
      if (r === "budget") return null;
      if (r === "dead") return false;
      if (this.isSolved(g)) return g;
    }
    if (this.exhausted) return null;
    const idx = this.pickCell(g);
    if (idx < 0) return g;
    for (let v = 0; v < 2; v++) {
      const val = v === 0 ? 1 : 0;
      const t = g.slice();
      t[idx] = val;
      const res = this.search(t, depth + 1);
      if (res !== false) return res;
      if (this.exhausted) return null;
    }
    return false;
  }
  solve(): Int8Array {
    const g = new Int8Array(this.W * this.H).fill(-1);
    MAX_STEPS = 25000 + (this.W * this.H) * 12;
    STEPS = 0;
    this.exhausted = false;
    const res = this.search(g, 0);
    if (res && res !== false) return res;
    // Budget / dead end: return the best partial grid we have (propagated root).
    const pg = new Int8Array(this.W * this.H).fill(-1);
    STEPS = 0; this.exhausted = false;
    this.propagate(pg);
    return pg;
  }
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const ids = readdirSync(inDir).filter((id) => existsSync(join(inDir, id, "puzzle.txt"))).sort();
  for (const id of ids) {
    const text = readFileSync(join(inDir, id, "puzzle.txt"), "utf8");
    const { W, H, rows, cols } = parsePuzzle(text);
    const solver = new Solver(W, H, rows, cols);
    const g = solver.solve();
    const lines: string[] = [];
    for (let r = 0; r < H; r++) {
      let s = "";
      for (let c = 0; c < W; c++) s += g[r * W + c] === 1 ? "#" : ".";
      lines.push(s);
    }
    mkdirSync(join(outDir, id), { recursive: true });
    writeFileSync(join(outDir, id, "solution.txt"), lines.join("\n") + "\n", "utf8");
  }
}

main();
