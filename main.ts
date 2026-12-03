// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
// Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
// Method: automaton-DP line solving + constraint propagation, root probing,
// depth-first search branching on whole line placements, and a deterministic
// cell-flip local search as fallback for large puzzles. All budgets are
// counted in work units (search nodes, probe calls, flip evaluations), never
// in wall-clock time, so two runs produce byte-identical output.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, chmodSync, statSync } from "node:fs";
import { join } from "node:path";

const DEBUG = process.argv.includes("--debug");
function log(...args) {
  if (DEBUG) console.error(...args);
}

// ---------- deterministic PRNG (mulberry32) ----------
function makeRng(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function hashText(s) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

// ---------- puzzle parsing ----------
// Format: first line "W H", then H row clues, then W column clues.
// A clue line lists block lengths; "0" or an empty line means no blocks.
function parsePuzzle(text) {
  const lines = text.split("\n");
  const first = lines[0].trim().split(/\s+/).map(Number);
  const W = first[0];
  const H = first[1];
  const rows = [];
  const cols = [];
  for (let i = 0; i < H; i++) rows.push(parseClue(lines[1 + i]));
  for (let i = 0; i < W; i++) cols.push(parseClue(lines[1 + H + i]));
  return { W, H, rows, cols };
}
function parseClue(line) {
  if (line === undefined) return [];
  const t = line.trim();
  if (t === "" || t === "0") return [];
  return t.split(/\s+/).map(Number).filter((x) => x > 0);
}

// ---------- line automaton ----------
// State (j, r): j = index of the block being placed (or next to place),
// r = how many cells of block j are already filled (0 = not started).
// nextE / nextF give the successor state for an empty / filled cell, or -1.
function buildAutomaton(blocks) {
  const k = blocks.length;
  const offsets = [];
  let S = 0;
  for (let j = 0; j < k; j++) {
    offsets.push(S);
    S += blocks[j] + 1; // r = 0..blocks[j]
  }
  offsets.push(S); // state (k, 0): all blocks placed
  S += 1;
  const nextE = new Int32Array(S).fill(-1);
  const nextF = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j < k; j++) {
    const b = blocks[j];
    for (let r = 0; r <= b; r++) {
      const s = offsets[j] + r;
      if (r === 0) nextE[s] = s; // stay before block j
      else if (r === b) nextE[s] = offsets[j + 1]; // block done, separator
      if (r < b) nextF[s] = offsets[j] + r + 1;
      if (j === k - 1 && r === b) accept[s] = 1; // last block ends at line end
    }
  }
  const done = offsets[k];
  nextE[done] = done;
  accept[done] = 1;
  return { S, nextE, nextF, accept, start: 0 };
}

const COUNT_CAP = 1e15;

// Solve one line against current cell values.
// vals: Int8Array length n, 0 unknown, 1 filled, 2 empty.
// Returns null on contradiction, else { forced, count } where forced holds
// 0/1/2 per cell (0 = not forced) and count is the placement count (capped).
function solveLine(auto, vals, n) {
  const { S, nextE, nextF, accept, start } = auto;
  const fwd = new Uint8Array((n + 1) * S);
  const cnt = new Float64Array((n + 1) * S);
  fwd[start] = 1;
  cnt[start] = 1;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const base = i * S;
    const nb = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      const c = cnt[base + s];
      if (v !== 1) {
        const t = nextE[s];
        if (t >= 0) {
          fwd[nb + t] = 1;
          cnt[nb + t] = Math.min(COUNT_CAP, cnt[nb + t] + c);
        }
      }
      if (v !== 2) {
        const t = nextF[s];
        if (t >= 0) {
          fwd[nb + t] = 1;
          cnt[nb + t] = Math.min(COUNT_CAP, cnt[nb + t] + c);
        }
      }
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (accept[s]) total += cnt[n * S + s];
  if (total === 0) return null;
  // backward reachability
  const bwd = new Uint8Array((n + 1) * S);
  for (let s = 0; s < S; s++) if (accept[s]) bwd[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const v = vals[i];
    const base = i * S;
    const nb = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      let ok = 0;
      if (v !== 1) {
        const t = nextE[s];
        if (t >= 0 && bwd[nb + t]) ok = 1;
      }
      if (!ok && v !== 2) {
        const t = nextF[s];
        if (t >= 0 && bwd[nb + t]) ok = 1;
      }
      bwd[base + s] = ok;
    }
  }
  const forced = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    if (v !== 0) {
      forced[i] = v;
      continue;
    }
    const base = i * S;
    const nb = (i + 1) * S;
    let canE = 0;
    let canF = 0;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s] || !bwd[base + s]) continue;
      const te = nextE[s];
      if (te >= 0 && bwd[nb + te]) canE = 1;
      const tf = nextF[s];
      if (tf >= 0 && bwd[nb + tf]) canF = 1;
      if (canE && canF) break;
    }
    if (canF && !canE) forced[i] = 1;
    else if (canE && !canF) forced[i] = 2;
    else if (!canE && !canF) return null;
  }
  return { forced, count: Math.min(total, COUNT_CAP) };
}

// Enumerate placements of a line (arrays of 1/2), at most `limit`, in a
// deterministic order (empty-first at each cell).
function enumeratePlacements(auto, vals, n, limit) {
  const { S, nextE, nextF, accept, start } = auto;
  const bwd = new Uint8Array((n + 1) * S);
  for (let s = 0; s < S; s++) if (accept[s]) bwd[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const v = vals[i];
    const base = i * S;
    const nb = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (v !== 1) {
        const t = nextE[s];
        if (t >= 0 && bwd[nb + t]) ok = 1;
      }
      if (!ok && v !== 2) {
        const t = nextF[s];
        if (t >= 0 && bwd[nb + t]) ok = 1;
      }
      bwd[base + s] = ok;
    }
  }
  const out = [];
  const cur = new Int8Array(n);
  (function rec(i, s) {
    if (out.length >= limit) return;
    if (i === n) {
      if (accept[s]) out.push(Int8Array.from(cur));
      return;
    }
    const v = vals[i];
    if (v !== 1) {
      const t = nextE[s];
      if (t >= 0 && bwd[(i + 1) * S + t]) {
        cur[i] = 2;
        rec(i + 1, t);
      }
    }
    if (out.length >= limit) return;
    if (v !== 2) {
      const t = nextF[s];
      if (t >= 0 && bwd[(i + 1) * S + t]) {
        cur[i] = 1;
        rec(i + 1, t);
      }
    }
  })(0, start);
  return out;
}

// Minimum number of flips to make a binary line (0/1) match the clue,
// honoring fixed cells (fixed: 0 free, 1 must-fill, 2 must-empty).
// Returns { cost, placement } with placement values 1/2, or null.
function bestPlacement(auto, cur01, fixed, n) {
  const { S, nextE, nextF, accept, start } = auto;
  const INF = 1e9;
  const dist = new Float64Array((n + 1) * S).fill(INF);
  const choice = new Int8Array((n + 1) * S);
  const prev = new Int32Array((n + 1) * S).fill(-1);
  dist[start] = 0;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const fx = fixed[i];
    const cur = cur01[i]; // 1 filled, 0 empty
    for (let s = 0; s < S; s++) {
      const d = dist[base + s];
      if (d === INF) continue;
      if (fx !== 1) {
        const t = nextE[s];
        if (t >= 0) {
          const nd = d + (cur === 1 ? 1 : 0);
          if (nd < dist[nb + t]) {
            dist[nb + t] = nd;
            choice[nb + t] = 2;
            prev[nb + t] = s;
          }
        }
      }
      if (fx !== 2) {
        const t = nextF[s];
        if (t >= 0) {
          const nd = d + (cur === 1 ? 0 : 1);
          if (nd < dist[nb + t]) {
            dist[nb + t] = nd;
            choice[nb + t] = 1;
            prev[nb + t] = s;
          }
        }
      }
    }
  }
  let best = INF;
  let bs = -1;
  for (let s = 0; s < S; s++) {
    if (accept[s] && dist[n * S + s] < best) {
      best = dist[n * S + s];
      bs = s;
    }
  }
  if (bs < 0) return null;
  const placement = new Int8Array(n);
  let s = bs;
  for (let i = n; i > 0; i--) {
    placement[i - 1] = choice[i * S + s];
    s = prev[i * S + s];
  }
  return { cost: best, placement };
}

// ---------- block-DP line solver (fast path for propagation) ----------
// Boolean forward/backward over (position, blocks placed) with prefix sums
// for O(1) block feasibility. Writes forced cells into buf.forced and the
// capped placement count into buf.count. Returns false on contradiction.
// vals: 0 unknown, 1 filled, 2 empty.
function solveLineBlock(blocks, vals, n, buf) {
  const k = blocks.length;
  const W1 = buf.maxK + 1;
  const { FA, FB, GA, GB, cntA, cntB, preFill, preEmpty, forced } = buf;
  preFill[0] = 0;
  preEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    preFill[i + 1] = preFill[i] + (vals[i] === 1 ? 1 : 0);
    preEmpty[i + 1] = preEmpty[i] + (vals[i] === 2 ? 1 : 0);
  }
  const size = (n + 1) * W1;
  FA.fill(0, 0, size);
  FB.fill(0, 0, size);
  cntA.fill(0, 0, size);
  cntB.fill(0, 0, size);
  FA[0] = 1;
  cntA[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const idx = i * W1 + j;
      const fa = FA[idx];
      const fb = FB[idx];
      if (!fa && !fb) continue;
      if (i < n && vals[i] !== 1) {
        FA[(i + 1) * W1 + j] = 1;
        cntA[(i + 1) * W1 + j] = Math.min(COUNT_CAP, cntA[(i + 1) * W1 + j] + cntA[idx] + cntB[idx]);
      }
      if (j < k && fa) {
        const L = blocks[j];
        if (i + L <= n && preEmpty[i + L] - preEmpty[i] === 0) {
          FB[(i + L) * W1 + j + 1] = 1;
          cntB[(i + L) * W1 + j + 1] = Math.min(COUNT_CAP, cntB[(i + L) * W1 + j + 1] + cntA[idx]);
        }
      }
    }
  }
  const totalWays = cntA[n * W1 + k] + cntB[n * W1 + k];
  if (totalWays === 0) return false;
  buf.count = Math.min(totalWays, COUNT_CAP);
  GA.fill(0, 0, size);
  GB.fill(0, 0, size);
  GA[n * W1 + k] = 1;
  GB[n * W1 + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const emptyOk = vals[i] !== 1;
    for (let j = 0; j <= k; j++) {
      const idx = i * W1 + j;
      GB[idx] = emptyOk && GA[(i + 1) * W1 + j] ? 1 : 0;
      let ga = emptyOk && GA[(i + 1) * W1 + j] ? 1 : 0;
      if (!ga && j < k) {
        const L = blocks[j];
        if (i + L <= n && preEmpty[i + L] - preEmpty[i] === 0 && GB[(i + L) * W1 + j + 1]) ga = 1;
      }
      GA[idx] = ga;
    }
  }
  // canFill via difference array over feasible block placements.
  const diff = buf.diff;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const L = blocks[j];
    for (let s = 0; s + L <= n; s++) {
      if (FA[s * W1 + j] && preEmpty[s + L] - preEmpty[s] === 0 && GB[(s + L) * W1 + j + 1]) {
        diff[s]++;
        diff[s + L]--;
      }
    }
  }
  let cover = 0;
  for (let p = 0; p < n; p++) {
    cover += diff[p];
    if (vals[p] !== 0) {
      forced[p] = vals[p];
      continue;
    }
    let canE = 0;
    for (let j = 0; j <= k; j++) {
      if ((FA[p * W1 + j] || FB[p * W1 + j]) && GA[(p + 1) * W1 + j]) { canE = 1; break; }
    }
    const canF = cover > 0 ? 1 : 0;
    if (canF && !canE) forced[p] = 1;
    else if (canE && !canF) forced[p] = 2;
    else if (!canE && !canF) return false;
    else forced[p] = 0;
  }
  return true;
}

function makeLineBuf(maxN, maxK) {
  const size = (maxN + 1) * (maxK + 1);
  return {
    maxK,
    FA: new Uint8Array(size),
    FB: new Uint8Array(size),
    GA: new Uint8Array(size),
    GB: new Uint8Array(size),
    cntA: new Float64Array(size),
    cntB: new Float64Array(size),
    cntGA: new Float64Array(size),
    cntGB: new Float64Array(size),
    prob: new Float64Array(maxN),
    preFill: new Int32Array(maxN + 1),
    preEmpty: new Int32Array(maxN + 1),
    diff: new Int32Array(maxN + 1),
    forced: new Int8Array(maxN),
    count: 0,
  };
}

// Per-cell probability of being filled, over all placements of the line
// consistent with vals (uniform over placements). Uses forward/backward
// placement counts from the block DP. Writes into buf.prob; returns total
// placement count (capped). Assumes the line is consistent.
function lineCellProbs(blocks, vals, n, buf) {
  const k = blocks.length;
  const W1 = buf.maxK + 1;
  const { cntA, cntB, cntGA, cntGB, preEmpty, prob } = buf;
  preEmpty[0] = 0;
  for (let i = 0; i < n; i++) preEmpty[i + 1] = preEmpty[i] + (vals[i] === 2 ? 1 : 0);
  const size = (n + 1) * W1;
  cntA.fill(0, 0, size);
  cntB.fill(0, 0, size);
  cntA[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const idx = i * W1 + j;
      const ca = cntA[idx];
      const cb = cntB[idx];
      if (ca === 0 && cb === 0) continue;
      if (i < n && vals[i] !== 1) {
        cntA[(i + 1) * W1 + j] = Math.min(COUNT_CAP, cntA[(i + 1) * W1 + j] + ca + cb);
      }
      if (j < k && ca > 0) {
        const L = blocks[j];
        if (i + L <= n && preEmpty[i + L] - preEmpty[i] === 0) {
          cntB[(i + L) * W1 + j + 1] = Math.min(COUNT_CAP, cntB[(i + L) * W1 + j + 1] + ca);
        }
      }
    }
  }
  cntGA.fill(0, 0, size);
  cntGB.fill(0, 0, size);
  cntGA[n * W1 + k] = 1;
  cntGB[n * W1 + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const emptyOk = vals[i] !== 1;
    for (let j = 0; j <= k; j++) {
      const idx = i * W1 + j;
      cntGB[idx] = emptyOk ? cntGA[(i + 1) * W1 + j] : 0;
      let ga = emptyOk ? cntGA[(i + 1) * W1 + j] : 0;
      if (j < k) {
        const L = blocks[j];
        if (i + L <= n && preEmpty[i + L] - preEmpty[i] === 0) ga += cntGB[(i + L) * W1 + j + 1];
      }
      cntGA[idx] = Math.min(COUNT_CAP, ga);
    }
  }
  const total = cntA[n * W1 + k] + cntB[n * W1 + k];
  for (let p = 0; p < n; p++) {
    if (vals[p] === 1) { prob[p] = 1; continue; }
    if (vals[p] === 2) { prob[p] = 0; continue; }
    let waysF = 0;
    for (let j = 0; j < k; j++) {
      const L = blocks[j];
      const sMin = Math.max(0, p - L + 1);
      const sMax = Math.min(p, n - L);
      for (let s = sMin; s <= sMax; s++) {
        if (preEmpty[s + L] - preEmpty[s] === 0) {
          waysF += cntA[s * W1 + j] * cntGB[(s + L) * W1 + j + 1];
        }
      }
    }
    let waysE = 0;
    for (let j = 0; j <= k; j++) {
      waysE += (cntA[p * W1 + j] + cntB[p * W1 + j]) * cntGA[(p + 1) * W1 + j];
    }
    const denom = waysF + waysE;
    prob[p] = denom > 0 ? waysF / denom : 0.5;
  }
  return total;
}

// ---------- solver state ----------
class Solver {
  constructor(puzzle) {
    this.W = puzzle.W;
    this.H = puzzle.H;
    this.rowAuto = puzzle.rows.map(buildAutomaton);
    this.colAuto = puzzle.cols.map(buildAutomaton);
    this.rowBlocks = puzzle.rows;
    this.colBlocks = puzzle.cols;
    this.grid = new Int8Array(this.W * this.H); // 0 unknown, 1 filled, 2 empty
    this.rowCount = new Float64Array(this.H).fill(COUNT_CAP);
    this.colCount = new Float64Array(this.W).fill(COUNT_CAP);
    this.unknown = this.W * this.H;
    this.scratch = new Int8Array(Math.max(this.W, this.H));
    let maxK = 0;
    for (const b of puzzle.rows) maxK = Math.max(maxK, b.length);
    for (const b of puzzle.cols) maxK = Math.max(maxK, b.length);
    this.lineBuf = makeLineBuf(Math.max(this.W, this.H), maxK);
  }

  clone() {
    const s = Object.create(Solver.prototype);
    s.W = this.W;
    s.H = this.H;
    s.rowAuto = this.rowAuto;
    s.colAuto = this.colAuto;
    s.rowBlocks = this.rowBlocks;
    s.colBlocks = this.colBlocks;
    s.grid = Int8Array.from(this.grid);
    s.rowCount = Float64Array.from(this.rowCount);
    s.colCount = Float64Array.from(this.colCount);
    s.unknown = this.unknown;
    s.scratch = new Int8Array(Math.max(this.W, this.H));
    s.lineBuf = this.lineBuf;
    return s;
  }

  getRow(r, out) {
    const { W, grid } = this;
    const base = r * W;
    for (let c = 0; c < W; c++) out[c] = grid[base + c];
  }
  getCol(c, out) {
    const { W, H, grid } = this;
    for (let r = 0; r < H; r++) out[r] = grid[r * W + c];
  }

  // Propagate forced cells until fixpoint. Returns false on contradiction.
  propagate(dirtyRows, dirtyCols) {
    const { W, H } = this;
    const rowQ = dirtyRows ? Uint8Array.from(dirtyRows) : new Uint8Array(H).fill(1);
    const colQ = dirtyCols ? Uint8Array.from(dirtyCols) : new Uint8Array(W).fill(1);
    let rowPending = 0;
    let colPending = 0;
    for (let i = 0; i < H; i++) rowPending += rowQ[i];
    for (let i = 0; i < W; i++) colPending += colQ[i];
    const vals = this.scratch;
    while (rowPending > 0 || colPending > 0) {
      while (rowPending > 0) {
        let r = -1;
        for (let i = 0; i < H; i++) if (rowQ[i]) { r = i; break; }
        rowQ[r] = 0;
        rowPending--;
        this.getRow(r, vals);
        if (!solveLineBlock(this.rowBlocks[r], vals.subarray(0, W), W, this.lineBuf)) return false;
        this.rowCount[r] = this.lineBuf.count;
        const base = r * W;
        for (let c = 0; c < W; c++) {
          const f = this.lineBuf.forced[c];
          if (f !== 0 && this.grid[base + c] === 0) {
            this.grid[base + c] = f;
            this.unknown--;
            if (!colQ[c]) { colQ[c] = 1; colPending++; }
          }
        }
      }
      while (colPending > 0) {
        let c = -1;
        for (let i = 0; i < W; i++) if (colQ[i]) { c = i; break; }
        colQ[c] = 0;
        colPending--;
        this.getCol(c, vals);
        if (!solveLineBlock(this.colBlocks[c], vals.subarray(0, H), H, this.lineBuf)) return false;
        this.colCount[c] = this.lineBuf.count;
        for (let r = 0; r < H; r++) {
          const f = this.lineBuf.forced[r];
          const idx = r * W + c;
          if (f !== 0 && this.grid[idx] === 0) {
            this.grid[idx] = f;
            this.unknown--;
            if (!rowQ[r]) { rowQ[r] = 1; rowPending++; }
          }
        }
      }
    }
    return true;
  }

  setCell(r, c, v) {
    const idx = r * this.W + c;
    if (this.grid[idx] === 0) {
      this.grid[idx] = v;
      this.unknown--;
    }
  }

  applyPlacement(isRow, idx, placement) {
    const { W, H } = this;
    if (isRow) {
      const base = idx * W;
      for (let c = 0; c < W; c++) {
        const cur = this.grid[base + c];
        if (cur !== 0 && cur !== placement[c]) return false;
        if (cur === 0) { this.grid[base + c] = placement[c]; this.unknown--; }
      }
    } else {
      for (let r = 0; r < H; r++) {
        const id = r * W + idx;
        const cur = this.grid[id];
        if (cur !== 0 && cur !== placement[r]) return false;
        if (cur === 0) { this.grid[id] = placement[r]; this.unknown--; }
      }
    }
    return true;
  }

  lineVals(isRow, idx) {
    const out = new Int8Array(isRow ? this.W : this.H);
    if (isRow) this.getRow(idx, out);
    else this.getCol(idx, out);
    return out;
  }

  pickBranchLine() {
    let best = null;
    let bestCount = Infinity;
    for (let r = 0; r < this.H; r++) {
      const cnt = this.rowCount[r];
      if (cnt >= 2 && cnt < bestCount) { bestCount = cnt; best = { isRow: true, idx: r, count: cnt }; }
    }
    for (let c = 0; c < this.W; c++) {
      const cnt = this.colCount[c];
      if (cnt >= 2 && cnt < bestCount) { bestCount = cnt; best = { isRow: false, idx: c, count: cnt }; }
    }
    return best;
  }

  isSolved() {
    return this.unknown === 0;
  }
}

// ---------- probing ----------
// For each unknown cell (most constrained first), try both values with
// propagation on a clone. Contradiction on one side forces the other;
// assignments common to both sides are also forced. Mutates `solver`.
// Returns true if anything changed. `budget` is {left} probe calls.
function probeRound(solver, budget, maxCells = Infinity) {
  const { W, H } = solver;
  const cells = [];
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (solver.grid[r * W + c] === 0) {
        cells.push({ r, c, score: solver.rowCount[r] * solver.colCount[c] });
      }
    }
  }
  cells.sort((a, b) => a.score - b.score || a.r - b.r || a.c - b.c);
  let changed = false;
  let tried = 0;
  for (const { r, c } of cells) {
    if (budget.left <= 0 || tried >= maxCells) break;
    tried++;
    if (solver.grid[r * W + c] !== 0) continue;
    budget.left--;
    const results = [];
    let contradiction = -1;
    for (const v of [1, 2]) {
      const copy = solver.clone();
      copy.setCell(r, c, v);
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[r] = 1;
      dc[c] = 1;
      if (!copy.propagate(dr, dc)) {
        contradiction = v;
        break;
      }
      results.push(copy);
    }
    if (contradiction >= 0) {
      solver.setCell(r, c, contradiction === 1 ? 2 : 1);
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[r] = 1;
      dc[c] = 1;
      if (!solver.propagate(dr, dc)) return changed;
      changed = true;
    } else if (results.length === 2) {
      const [a, b] = results;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      let any = false;
      for (let i = 0; i < W * H; i++) {
        if (solver.grid[i] === 0 && a.grid[i] !== 0 && a.grid[i] === b.grid[i]) {
          solver.grid[i] = a.grid[i];
          solver.unknown--;
          dr[(i / W) | 0] = 1;
          dc[i % W] = 1;
          any = true;
        }
      }
      if (any) {
        if (!solver.propagate(dr, dc)) return changed;
        changed = true;
      }
    }
  }
  return changed;
}

// ---------- depth-first search ----------
// Hybrid branching: when the most constrained line has few placements,
// branch on whole placements; otherwise branch on the single most
// ambiguous cell of that line (placement-count marginal closest to 1/2),
// trying the more likely value first.
function dfs(solver, budget, depth = 0) {
  if (budget.left <= 0) return null;
  budget.left--;
  budget.used = (budget.used || 0) + 1;
  if (DEBUG && budget.used % 2000 === 0) {
    console.error(`  dfs nodes=${budget.used} depth=${depth} unknown=${solver.unknown}`);
  }
  if (solver.isSolved()) return solver;
  const branch = solver.pickBranchLine();
  if (!branch) return null;
  const vals = solver.lineVals(branch.isRow, branch.idx);
  const n = branch.isRow ? solver.W : solver.H;
  if (branch.count <= 64) {
    const auto = branch.isRow ? solver.rowAuto[branch.idx] : solver.colAuto[branch.idx];
    const placements = enumeratePlacements(auto, vals, n, Math.min(branch.count, 512));
    if (placements.length === 0) return null;
    for (const p of placements) {
      if (budget.left <= 0) return null;
      const copy = solver.clone();
      if (!copy.applyPlacement(branch.isRow, branch.idx, p)) continue;
      const dr = new Uint8Array(copy.H);
      const dc = new Uint8Array(copy.W);
      if (branch.isRow) {
        dr[branch.idx] = 1;
        for (let c = 0; c < copy.W; c++) dc[c] = 1;
      } else {
        dc[branch.idx] = 1;
        for (let r = 0; r < copy.H; r++) dr[r] = 1;
      }
      if (!copy.propagate(dr, dc)) continue;
      const found = dfs(copy, budget, depth + 1);
      if (found) return found;
    }
    return null;
  }
  // Cell branching.
  const blocks = branch.isRow ? solver.rowBlocks[branch.idx] : solver.colBlocks[branch.idx];
  lineCellProbs(blocks, vals, n, solver.lineBuf);
  let bestPos = -1;
  let bestDist = Infinity;
  let bestProb = 0.5;
  for (let i = 0; i < n; i++) {
    if (vals[i] !== 0) continue;
    const p = solver.lineBuf.prob[i];
    const d = Math.abs(p - 0.5);
    if (d < bestDist) { bestDist = d; bestPos = i; bestProb = p; }
  }
  if (bestPos < 0) return null;
  const r = branch.isRow ? branch.idx : bestPos;
  const c = branch.isRow ? bestPos : branch.idx;
  const order = bestProb >= 0.5 ? [1, 2] : [2, 1];
  for (const v of order) {
    if (budget.left <= 0) return null;
    const copy = solver.clone();
    copy.setCell(r, c, v);
    const dr = new Uint8Array(copy.H);
    const dc = new Uint8Array(copy.W);
    dr[r] = 1;
    dc[c] = 1;
    if (!copy.propagate(dr, dc)) continue;
    const found = dfs(copy, budget, depth + 1);
    if (found) return found;
  }
  return null;
}

// ---------- block DP for one line ----------
// A[i][j]: min cost for the first i cells placing the first j blocks, with
// cell i-1 empty (or i==0), so the next cell may start a block.
// B[i][j]: same prefix, but block j ends at cell i-1 (last cell filled).
// costE[i] = cost of an empty cell i, costF[i] = cost of a filled cell i;
// prefix sums of costF make a whole block's cost O(1). Fixed cells are
// enforced by setting the forbidden choice's cost to INF before the DP.
function lineForward(blocks, costE, costF, n) {
  const k = blocks.length;
  const INF = 1e18;
  const preF = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) preF[i + 1] = preF[i] + costF[i];
  const W1 = k + 1;
  const A = new Float64Array((n + 1) * W1).fill(INF);
  const B = new Float64Array((n + 1) * W1).fill(INF);
  A[0] = 0;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const a = A[i * W1 + j];
      const b = B[i * W1 + j];
      const ready = Math.min(a, b);
      if (i < n && ready < INF) {
        const v = ready + costE[i];
        if (v < A[(i + 1) * W1 + j]) A[(i + 1) * W1 + j] = v;
      }
      if (j < k && a < INF) {
        const L = blocks[j];
        if (i + L <= n) {
          const v = a + (preF[i + L] - preF[i]);
          if (v < B[(i + L) * W1 + j + 1]) B[(i + L) * W1 + j + 1] = v;
        }
      }
    }
  }
  return { A, B, preF, cost: Math.min(A[n * W1 + k], B[n * W1 + k]) };
}

function lineBackward(blocks, costE, costF, n) {
  const k = blocks.length;
  const INF = 1e18;
  const preF = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) preF[i + 1] = preF[i] + costF[i];
  const W1 = k + 1;
  // GA[i][j]: min cost of cells i..n-1 placing blocks j..k-1, previous cell
  // empty (or i==0). GB[i][j]: same, but the previous cell ended a block,
  // so cell i must be empty.
  const GA = new Float64Array((n + 1) * W1).fill(INF);
  const GB = new Float64Array((n + 1) * W1).fill(INF);
  GA[n * W1 + k] = 0;
  GB[n * W1 + k] = 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      // GB: forced empty at i, then ready.
      GB[i * W1 + j] = costE[i] + GA[(i + 1) * W1 + j];
      let best = costE[i] + GA[(i + 1) * W1 + j];
      if (j < k) {
        const L = blocks[j];
        if (i + L <= n) {
          const v = preF[i + L] - preF[i] + GB[(i + L) * W1 + j + 1];
          if (v < best) best = v;
        }
      }
      GA[i * W1 + j] = best;
    }
  }
  return { GA, GB };
}

// Costs of one line under the flip metric (0 if the cell already matches
// cur01, 1 if it must flip), with fixed cells locked.
function flipCosts(cur01, fixed, n) {
  const INF = 1e18;
  const costE = new Float64Array(n);
  const costF = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    costE[i] = fixed[i] === 1 ? INF : cur01[i] === 1 ? 1 : 0;
    costF[i] = fixed[i] === 2 ? INF : cur01[i] === 1 ? 0 : 1;
  }
  return { costE, costF };
}

function lineFlipCost(blocks, cur01, fixed, n) {
  const { costE, costF } = flipCosts(cur01, fixed, n);
  return lineForward(blocks, costE, costF, n).cost;
}

// Per-cell marginals under the flip metric: g1[i] = min flips of this line
// over placements with cell i filled, g0[i] = same with cell i empty.
function lineMarginals(blocks, cur01, fixed, n) {
  const k = blocks.length;
  const INF = 1e18;
  const { costE, costF } = flipCosts(cur01, fixed, n);
  const fwd = lineForward(blocks, costE, costF, n);
  const bwd = lineBackward(blocks, costE, costF, n);
  const { A, B, preF } = fwd;
  const { GA, GB } = bwd;
  const W1 = k + 1;
  const g0 = new Float64Array(n).fill(INF);
  const g1 = new Float64Array(n).fill(INF);
  for (let p = 0; p < n; p++) {
    let best0 = INF;
    for (let j = 0; j <= k; j++) {
      const ready = Math.min(A[p * W1 + j], B[p * W1 + j]);
      const v = ready + costE[p] + GA[(p + 1) * W1 + j];
      if (v < best0) best0 = v;
    }
    g0[p] = best0;
  }
  for (let j = 0; j < k; j++) {
    const L = blocks[j];
    for (let s = 0; s + L <= n; s++) {
      const v = A[s * W1 + j] + (preF[s + L] - preF[s]) + GB[(s + L) * W1 + j + 1];
      if (v >= INF) continue;
      for (let p = s; p < s + L; p++) if (v < g1[p]) g1[p] = v;
    }
  }
  return { g0, g1, cost: fwd.cost };
}

// Placement (values 1/2) minimizing sum of per-cell weights w1 (filled) /
// w0 (empty), honoring fixed cells. Returns null if impossible.
function weightedPlacement(blocks, w0, w1, fixed, n) {
  const k = blocks.length;
  const INF = 1e18;
  const costE = new Float64Array(n);
  const costF = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    costE[i] = fixed[i] === 1 ? INF : w0[i];
    costF[i] = fixed[i] === 2 ? INF : w1[i];
  }
  const { A, B, preF, cost } = lineForward(blocks, costE, costF, n);
  if (cost >= INF) return null;
  const W1 = k + 1;
  const placement = new Int8Array(n).fill(2);
  // Walk back from the better end state.
  let i = n;
  let j = k;
  let inB = B[n * W1 + k] < A[n * W1 + k];
  while (i > 0) {
    if (inB) {
      const L = blocks[j - 1];
      const s = i - L;
      for (let p = s; p < i; p++) placement[p] = 1;
      // predecessor is A[s][j-1]
      i = s;
      j = j - 1;
      inB = false;
    } else {
      // cell i-1 empty; predecessor is A[i-1][j] or B[i-1][j]
      placement[i - 1] = 2;
      const fromB = B[(i - 1) * W1 + j] + costE[i - 1] === A[i * W1 + j] && B[(i - 1) * W1 + j] <= A[(i - 1) * W1 + j];
      i = i - 1;
      inB = fromB;
    }
  }
  return placement;
}

// ---------- local search: iterated conditional modes ----------
// Keeps every row satisfied at all times. Energy = sum over columns of the
// min-flips distance to their clues. Each sweep computes per-cell column
// marginals once, then re-places every row to minimize the summed marginal
// weights. Stalls trigger random row perturbations; exhausting a restart
// re-initializes from random targets. The symmetric variant (columns kept
// satisfied, rows re-placed) alternates across restarts. Deterministic:
// all randomness from a PRNG seeded by the puzzle text. Budget unit: one
// line DP (marginal, placement, or cost evaluation).
function localSearch(base, seedText, budget, info) {
  const { W, H } = base;
  const fixed = Int8Array.from(base.grid);
  const rng = makeRng(hashText(seedText));
  const cur = new Int8Array(W * H); // 1 filled, 0 empty
  const line = new Int8Array(Math.max(W, H));
  const fx = new Int8Array(Math.max(W, H));
  const w0 = new Float64Array(Math.max(W, H));
  const w1 = new Float64Array(Math.max(W, H));

  const rowBlocks = base.rowBlocks;
  const colBlocks = base.colBlocks;
  const noiseArg = process.argv.find((a) => a.startsWith("--ls-noise"));
  const NOISE = noiseArg ? (noiseArg.includes("=") ? parseFloat(noiseArg.split("=")[1]) : 3.0) : 3.0;
  let curNoise = NOISE;

  function getRow(r) { for (let c = 0; c < W; c++) { line[c] = cur[r * W + c]; fx[c] = fixed[r * W + c]; } }
  function getCol(c) { for (let r = 0; r < H; r++) { line[r] = cur[r * W + c]; fx[r] = fixed[r * W + c]; } }

  // Place every row against a random target (rows satisfied by construction).
  function initRows(randomTarget) {
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        fx[c] = fixed[r * W + c];
        const t = randomTarget ? (rng() < 0.5 ? 1 : 0) : (fixed[r * W + c] === 1 ? 1 : 0);
        w1[c] = t === 1 ? 0 : 1;
        w0[c] = t === 1 ? 1 : 0;
      }
      const p = weightedPlacement(rowBlocks[r], w0.subarray(0, W), w1.subarray(0, W), fx.subarray(0, W), W);
      if (!p) return false;
      for (let c = 0; c < W; c++) cur[r * W + c] = p[c] === 1 ? 1 : 0;
      budget.left--;
    }
    return true;
  }
  function initCols(randomTarget) {
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        fx[r] = fixed[r * W + c];
        const t = randomTarget ? (rng() < 0.5 ? 1 : 0) : (fixed[r * W + c] === 1 ? 1 : 0);
        w1[r] = t === 1 ? 0 : 1;
        w0[r] = t === 1 ? 1 : 0;
      }
      const p = weightedPlacement(colBlocks[c], w0.subarray(0, H), w1.subarray(0, H), fx.subarray(0, H), H);
      if (!p) return false;
      for (let r = 0; r < H; r++) cur[r * W + c] = p[r] === 1 ? 1 : 0;
      budget.left--;
    }
    return true;
  }

  function colEnergy() {
    let total = 0;
    for (let c = 0; c < W; c++) {
      getCol(c);
      total += lineFlipCost(colBlocks[c], line.subarray(0, H), fx.subarray(0, H), H);
      budget.left--;
    }
    return total;
  }
  function rowEnergy() {
    let total = 0;
    for (let r = 0; r < H; r++) {
      getRow(r);
      total += lineFlipCost(rowBlocks[r], line.subarray(0, W), fx.subarray(0, W), W);
      budget.left--;
    }
    return total;
  }

  // One ICM sweep keeping rows satisfied: marginals from columns, re-place rows.
  function sweepRows() {
    const mg0 = new Float64Array(W * H);
    const mg1 = new Float64Array(W * H);
    for (let c = 0; c < W; c++) {
      getCol(c);
      const m = lineMarginals(colBlocks[c], line.subarray(0, H), fx.subarray(0, H), H);
      budget.left -= 2;
      for (let r = 0; r < H; r++) { mg0[r * W + c] = m.g0[r]; mg1[r * W + c] = m.g1[r]; }
    }
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        fx[c] = fixed[r * W + c];
        w0[c] = mg0[r * W + c] + (curNoise ? rng() * curNoise : 0);
        w1[c] = mg1[r * W + c] + (curNoise ? rng() * curNoise : 0);
      }
      const p = weightedPlacement(rowBlocks[r], w0.subarray(0, W), w1.subarray(0, W), fx.subarray(0, W), W);
      budget.left--;
      if (p) for (let c = 0; c < W; c++) cur[r * W + c] = p[c] === 1 ? 1 : 0;
    }
  }
  // Symmetric sweep keeping columns satisfied.
  function sweepCols() {
    const mg0 = new Float64Array(W * H);
    const mg1 = new Float64Array(W * H);
    for (let r = 0; r < H; r++) {
      getRow(r);
      const m = lineMarginals(rowBlocks[r], line.subarray(0, W), fx.subarray(0, W), W);
      budget.left -= 2;
      for (let c = 0; c < W; c++) { mg0[r * W + c] = m.g0[c]; mg1[r * W + c] = m.g1[c]; }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        fx[r] = fixed[r * W + c];
        w0[r] = mg0[r * W + c] + (curNoise ? rng() * curNoise : 0);
        w1[r] = mg1[r * W + c] + (curNoise ? rng() * curNoise : 0);
      }
      const p = weightedPlacement(colBlocks[c], w0.subarray(0, H), w1.subarray(0, H), fx.subarray(0, H), H);
      budget.left--;
      if (p) for (let r = 0; r < H; r++) cur[r * W + c] = p[r] === 1 ? 1 : 0;
    }
  }

  function perturbRows(frac) {
    for (let r = 0; r < H; r++) {
      if (rng() >= frac) continue;
      for (let c = 0; c < W; c++) {
        fx[c] = fixed[r * W + c];
        const t = rng() < 0.5 ? 1 : 0;
        w1[c] = t === 1 ? 0 : 1;
        w0[c] = t === 1 ? 1 : 0;
      }
      const p = weightedPlacement(rowBlocks[r], w0.subarray(0, W), w1.subarray(0, W), fx.subarray(0, W), W);
      budget.left--;
      if (p) for (let c = 0; c < W; c++) cur[r * W + c] = p[c] === 1 ? 1 : 0;
    }
  }
  function perturbCols(frac) {
    for (let c = 0; c < W; c++) {
      if (rng() >= frac) continue;
      for (let r = 0; r < H; r++) {
        fx[r] = fixed[r * W + c];
        const t = rng() < 0.5 ? 1 : 0;
        w1[r] = t === 1 ? 0 : 1;
        w0[r] = t === 1 ? 1 : 0;
      }
      const p = weightedPlacement(colBlocks[c], w0.subarray(0, H), w1.subarray(0, H), fx.subarray(0, H), H);
      budget.left--;
      if (p) for (let r = 0; r < H; r++) cur[r * W + c] = p[r] === 1 ? 1 : 0;
    }
  }

  let bestGrid = null;
  let bestEnergy = Infinity;
  for (let restart = 0; restart < 200 && budget.left > 0; restart++) {
    const rowsMode = restart % 2 === 0;
    const ok = rowsMode ? initRows(restart > 0) : initCols(restart > 0);
    if (!ok) return null;
    let energy = rowsMode ? colEnergy() : rowEnergy();
    let stall = 0;
    let localBest = energy;
    const snapshot = Int8Array.from(cur);
    let sweepsInRestart = 0;
    while (energy > 0 && budget.left > 0 && stall < 60) {
      sweepsInRestart++;
      curNoise = NOISE;
      if (rowsMode) sweepRows(); else sweepCols();
      energy = rowsMode ? colEnergy() : rowEnergy();
      if (energy < localBest) {
        localBest = energy;
        snapshot.set(cur);
        stall = 0;
      } else {
        stall++;
        if (stall % 12 === 0) {
          // Restore the best seen in this restart, then perturb it.
          cur.set(snapshot);
          const frac = 0.08 + 0.04 * ((stall / 12) % 5);
          if (rowsMode) perturbRows(frac); else perturbCols(frac);
          energy = rowsMode ? colEnergy() : rowEnergy();
          if (energy < localBest) { localBest = energy; snapshot.set(cur); }
        }
      }
      if (DEBUG && restart === 0 && stall % 20 === 0) log(`  ls restart ${restart} energy=${energy} budgetLeft=${budget.left}`);
    }
    if (localBest < bestEnergy) {
      bestEnergy = localBest;
      bestGrid = Int8Array.from(snapshot);
    }
    log(`  ls restart ${restart} (${rowsMode ? "rows" : "cols"}) bestEnergy=${localBest} budgetLeft=${budget.left}`);
    if (bestEnergy === 0) break;
  }
  if (info) {
    info.bestGrid = bestGrid;
    info.bestEnergy = bestEnergy;
  }
  if (bestEnergy !== 0 || !bestGrid) return null;
  const out = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) out[i] = bestGrid[i] === 1 ? 1 : 2;
  return out;
}

// ---------- local search fallback (cell flips, kept for reference) ----------
function localSearchCellFlip(base, seedText, budget) {
  const { W, H } = base;
  const fixed = Int8Array.from(base.grid); // 0 free, 1 filled, 2 empty
  const rng = makeRng(hashText(seedText));
  const cur = new Int8Array(W * H); // 1 filled, 0 empty

  const rowLine = new Int8Array(W);
  const colLine = new Int8Array(H);
  const fixedLine = new Int8Array(Math.max(W, H));

  function rowCost(r) {
    for (let c = 0; c < W; c++) { rowLine[c] = cur[r * W + c]; fixedLine[c] = fixed[r * W + c]; }
    const res = bestPlacement(base.rowAuto[r], rowLine, fixedLine.subarray(0, W), W);
    return res ? res.cost : 1e9;
  }
  function colCost(c) {
    for (let r = 0; r < H; r++) { colLine[r] = cur[r * W + c]; fixedLine[r] = fixed[r * W + c]; }
    const res = bestPlacement(base.colAuto[c], colLine, fixedLine.subarray(0, H), H);
    return res ? res.cost : 1e9;
  }

  for (let attempt = 0; attempt < 40 && budget.left > 0; attempt++) {
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        fixedLine[c] = fixed[r * W + c];
        rowLine[c] = fixed[r * W + c] === 1 ? 1 : 0;
      }
      const res = bestPlacement(base.rowAuto[r], rowLine, fixedLine.subarray(0, W), W);
      if (!res) return null;
      for (let c = 0; c < W; c++) cur[r * W + c] = res.placement[c] === 1 ? 1 : 0;
    }
    if (attempt > 0) {
      const frac = 0.15 + 0.05 * (attempt % 5);
      for (let r = 0; r < H; r++) {
        if (rng() >= frac) continue;
        for (let c = 0; c < W; c++) {
          fixedLine[c] = fixed[r * W + c];
          rowLine[c] = rng() < 0.5 ? 1 : 0;
        }
        const res = bestPlacement(base.rowAuto[r], rowLine, fixedLine.subarray(0, W), W);
        if (res) for (let c = 0; c < W; c++) cur[r * W + c] = res.placement[c] === 1 ? 1 : 0;
      }
    }

    const rCost = new Float64Array(H);
    const cCost = new Float64Array(W);
    let total = 0;
    for (let r = 0; r < H; r++) { rCost[r] = rowCost(r); total += rCost[r]; }
    for (let c = 0; c < W; c++) { cCost[c] = colCost(c); total += cCost[c]; }

    let stall = 0;
    while (total > 0 && budget.left > 0 && stall < 400) {
      budget.left--;
      const cand = new Map();
      for (let r = 0; r < H; r++) {
        if (rCost[r] === 0) continue;
        for (let c = 0; c < W; c++) { rowLine[c] = cur[r * W + c]; fixedLine[c] = fixed[r * W + c]; }
        const res = bestPlacement(base.rowAuto[r], rowLine, fixedLine.subarray(0, W), W);
        if (!res) continue;
        for (let c = 0; c < W; c++) {
          if (fixed[r * W + c] === 0 && (res.placement[c] === 1 ? 1 : 0) !== cur[r * W + c]) {
            cand.set(r * W + c, true);
          }
        }
      }
      for (let c = 0; c < W; c++) {
        if (cCost[c] === 0) continue;
        for (let r = 0; r < H; r++) { colLine[r] = cur[r * W + c]; fixedLine[r] = fixed[r * W + c]; }
        const res = bestPlacement(base.colAuto[c], colLine, fixedLine.subarray(0, H), H);
        if (!res) continue;
        for (let r = 0; r < H; r++) {
          if (fixed[r * W + c] === 0 && (res.placement[r] === 1 ? 1 : 0) !== cur[r * W + c]) {
            cand.set(r * W + c, true);
          }
        }
      }
      if (cand.size === 0) break;
      let bestDelta = Infinity;
      let bestIdx = -1;
      const candArr = [...cand.keys()];
      for (const idx of candArr) {
        const r = (idx / W) | 0;
        const c = idx % W;
        cur[idx] ^= 1;
        const delta = rowCost(r) + colCost(c) - rCost[r] - cCost[c];
        cur[idx] ^= 1;
        if (delta < bestDelta || (delta === bestDelta && idx < bestIdx)) {
          bestDelta = delta;
          bestIdx = idx;
        }
      }
      if (bestIdx < 0) break;
      let flipIdx = bestIdx;
      if (bestDelta >= 0) {
        flipIdx = candArr[(rng() * candArr.length) | 0];
        stall++;
      } else {
        stall = 0;
      }
      const fr = (flipIdx / W) | 0;
      const fc = flipIdx % W;
      cur[flipIdx] ^= 1;
      const nr = rowCost(fr);
      const nc = colCost(fc);
      total += nr + nc - rCost[fr] - cCost[fc];
      rCost[fr] = nr;
      cCost[fc] = nc;
    }
    if (total === 0) {
      const out = new Int8Array(W * H);
      for (let i = 0; i < W * H; i++) out[i] = cur[i] === 1 ? 1 : 2;
      return out;
    }
  }
  return null;
}

// ---------- WalkSAT-style local search ----------
// Energy = sum over all lines of the min-flips distance to their clues.
// Each step picks a violated line, looks at the cells where its best
// placement disagrees with the grid, and flips the one whose exact delta
// (row + column cost change) is smallest, with occasional random choices
// to escape plateaus. Restarts re-place rows against random targets.
// Deterministic: PRNG seeded by the puzzle text. Budget unit: one line DP.
function walkSat(base, seedText, budget, startGrid, info) {
  const { W, H } = base;
  const fixed = Int8Array.from(base.grid);
  const rng = makeRng(hashText(seedText) ^ 0x9e3779b9);
  const cur = new Int8Array(W * H); // 1 filled, 0 empty
  const line = new Int8Array(Math.max(W, H));
  const fx = new Int8Array(Math.max(W, H));
  const w0 = new Float64Array(Math.max(W, H));
  const w1 = new Float64Array(Math.max(W, H));
  const rowBlocks = base.rowBlocks;
  const colBlocks = base.colBlocks;

  function getRow(r) { for (let c = 0; c < W; c++) { line[c] = cur[r * W + c]; fx[c] = fixed[r * W + c]; } }
  function getCol(c) { for (let r = 0; r < H; r++) { line[r] = cur[r * W + c]; fx[r] = fixed[r * W + c]; } }
  function rowCostOf(r) {
    getRow(r);
    budget.left--;
    return lineFlipCost(rowBlocks[r], line.subarray(0, W), fx.subarray(0, W), W);
  }
  function colCostOf(c) {
    getCol(c);
    budget.left--;
    return lineFlipCost(colBlocks[c], line.subarray(0, H), fx.subarray(0, H), H);
  }
  function placeRow(r, randomTarget) {
    for (let c = 0; c < W; c++) {
      fx[c] = fixed[r * W + c];
      const t = randomTarget ? (rng() < 0.5 ? 1 : 0) : (fixed[r * W + c] === 1 ? 1 : 0);
      w1[c] = t === 1 ? 0 : 1;
      w0[c] = t === 1 ? 1 : 0;
    }
    const p = weightedPlacement(rowBlocks[r], w0.subarray(0, W), w1.subarray(0, W), fx.subarray(0, W), W);
    budget.left--;
    if (p) for (let c = 0; c < W; c++) cur[r * W + c] = p[c] === 1 ? 1 : 0;
    return !!p;
  }

  const rCost = new Float64Array(H);
  const cCost = new Float64Array(W);
  let total = 0;
  function recomputeAll() {
    total = 0;
    for (let r = 0; r < H; r++) { rCost[r] = rowCostOf(r); total += rCost[r]; }
    for (let c = 0; c < W; c++) { cCost[c] = colCostOf(c); total += cCost[c]; }
  }

  let bestGrid = null;
  let bestTotal = Infinity;
  let restart = 0;
  while (budget.left > 0) {
    // Initialize: from the ICM best grid on the first restart if given,
    // else satisfy all rows against a (possibly random) target.
    if (restart === 0 && startGrid) {
      cur.set(startGrid);
    } else {
      for (let r = 0; r < H; r++) if (!placeRow(r, restart > 0)) return null;
    }
    recomputeAll();
    if (total < bestTotal) { bestTotal = total; bestGrid = Int8Array.from(cur); }
    let sinceBest = 0;
    let steps = 0;
    while (total > 0 && budget.left > 0 && sinceBest < 5000) {
      steps++;
      sinceBest++;
      // Collect violated lines.
      const badRows = [];
      const badCols = [];
      for (let r = 0; r < H; r++) if (rCost[r] > 0) badRows.push(r);
      for (let c = 0; c < W; c++) if (cCost[c] > 0) badCols.push(c);
      if (badRows.length + badCols.length === 0) break;
      const pickRow = badCols.length === 0 || (badRows.length > 0 && rng() < 0.5);
      const cand = [];
      if (pickRow) {
        const r = badRows[(rng() * badRows.length) | 0];
        getRow(r);
        for (let c = 0; c < W; c++) { w1[c] = line[c] === 1 ? 0 : 1; w0[c] = line[c] === 1 ? 1 : 0; }
        const p = weightedPlacement(rowBlocks[r], w0.subarray(0, W), w1.subarray(0, W), fx.subarray(0, W), W);
        budget.left--;
        if (p) {
          for (let c = 0; c < W; c++) {
            if (fixed[r * W + c] === 0 && (p[c] === 1 ? 1 : 0) !== cur[r * W + c]) cand.push(r * W + c);
          }
        }
      } else {
        const c = badCols[(rng() * badCols.length) | 0];
        getCol(c);
        for (let r = 0; r < H; r++) { w1[r] = line[r] === 1 ? 0 : 1; w0[r] = line[r] === 1 ? 1 : 0; }
        const p = weightedPlacement(colBlocks[c], w0.subarray(0, H), w1.subarray(0, H), fx.subarray(0, H), H);
        budget.left--;
        if (p) {
          for (let r = 0; r < H; r++) {
            if (fixed[r * W + c] === 0 && (p[r] === 1 ? 1 : 0) !== cur[r * W + c]) cand.push(r * W + c);
          }
        }
      }
      if (cand.length === 0) continue;
      // Evaluate exact deltas.
      let bestDelta = Infinity;
      let bestIdxs = [];
      for (const idx of cand) {
        const r = (idx / W) | 0;
        const c = idx % W;
        cur[idx] ^= 1;
        const delta = rowCostOf(r) + colCostOf(c) - rCost[r] - cCost[c];
        cur[idx] ^= 1;
        if (delta < bestDelta) { bestDelta = delta; bestIdxs = [idx]; }
        else if (delta === bestDelta) bestIdxs.push(idx);
      }
      let flipIdx;
      if (bestDelta >= 0 && rng() < 0.4) {
        flipIdx = cand[(rng() * cand.length) | 0];
      } else {
        flipIdx = bestIdxs[(rng() * bestIdxs.length) | 0];
      }
      const fr = (flipIdx / W) | 0;
      const fc = flipIdx % W;
      cur[flipIdx] ^= 1;
      const nr = rowCostOf(fr);
      const nc = colCostOf(fc);
      total += nr + nc - rCost[fr] - cCost[fc];
      rCost[fr] = nr;
      cCost[fc] = nc;
      if (total < bestTotal) {
        bestTotal = total;
        bestGrid = Int8Array.from(cur);
        sinceBest = 0;
      }
      if (DEBUG && steps % 2000 === 0) log(`  walksat restart ${restart} steps=${steps} total=${total} best=${bestTotal} budgetLeft=${budget.left}`);
    }
    log(`  walksat restart ${restart} done: best=${bestTotal} budgetLeft=${budget.left}`);
    if (bestTotal === 0) break;
    restart++;
    if (restart > 60) break;
  }
  if (info) {
    info.bestGrid = bestGrid;
    info.bestEnergy = bestTotal;
  }
  if (bestTotal !== 0 || !bestGrid) return null;
  const out = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) out[i] = bestGrid[i] === 1 ? 1 : 2;
  return out;
}

// ---------- LNS exact repair ----------
// Take a near-solution grid from local search, free the K rows that look
// most wrong (their cells disagree most with the columns' best placements),
// fix every other cell to the near-solution, and solve the remaining
// subproblem exactly with DFS. If the fixed rows happen to be correct, the
// subproblem yields a full solution. Tries several subset sizes.
function lnsRepair(base, startGrid, seedText, budget) {
  const { W, H } = base;
  if (!startGrid) return null;
  const rng = makeRng(hashText(seedText) ^ 0x51ab3);
  const line = new Int8Array(Math.max(W, H));
  const fx = new Int8Array(Math.max(W, H));
  const w0 = new Float64Array(Math.max(W, H));
  const w1 = new Float64Array(Math.max(W, H));
  // Row wrongness: disagreements with each column's best placement.
  const rowScore = new Float64Array(H);
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) {
      line[r] = startGrid[r * W + c];
      fx[r] = base.grid[r * W + c];
      w1[r] = line[r] === 1 ? 0 : 1;
      w0[r] = line[r] === 1 ? 1 : 0;
    }
    const p = weightedPlacement(base.colBlocks[c], w0.subarray(0, H), w1.subarray(0, H), fx.subarray(0, H), H);
    if (!p) continue;
    for (let r = 0; r < H; r++) {
      if ((p[r] === 1 ? 1 : 0) !== startGrid[r * W + c]) rowScore[r]++;
    }
  }
  const order = [...Array(H).keys()].sort((a, b) => rowScore[b] - rowScore[a] || a - b);
  const sizes = [16, 24, 32, 40, 48, 56];
  for (const K of sizes) {
    if (budget.left <= 0) break;
    if (K >= H) continue;
    // Free the top-K rows, with a little randomization among near-top rows.
    const pool = order.slice(0, Math.min(H, K + 8));
    for (let i = pool.length - 1; i > 0; i--) {
      const j = (rng() * (i + 1)) | 0;
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    const freeRows = new Set(pool.slice(0, K));
    const sub = base.clone();
    for (let r = 0; r < H; r++) {
      if (freeRows.has(r)) continue;
      for (let c = 0; c < W; c++) {
        sub.setCell(r, c, startGrid[r * W + c] === 1 ? 1 : 2);
      }
    }
    if (!sub.propagate()) {
      log(`  lns K=${K}: contradiction after fixing`);
      continue;
    }
    log(`  lns K=${K}: unknown=${sub.unknown} after propagate`);
    const nodeBudget = { left: Math.min(budget.left, 300), used: 0 };
    const found = dfs(sub, nodeBudget);
    budget.left -= nodeBudget.used;
    log(`  lns K=${K}: nodesUsed=${nodeBudget.used} found=${!!found} budgetLeft=${budget.left}`);
    if (found) return found.grid;
  }
  return null;
}

// ---------- top-level solve ----------
function solvePuzzle(text, work) {
  const puzzle = parsePuzzle(text);
  const solver = new Solver(puzzle);
  const t0 = DEBUG ? performance.now() : 0;
  if (!solver.propagate()) {
    log("contradiction at root");
    return { grid: completeGrid(solver), solved: false, puzzle };
  }
  log(`after propagate: unknown=${solver.unknown}/${puzzle.W * puzzle.H}`);
  if (DEBUG) {
    const counts = [...solver.rowCount, ...solver.colCount].sort((a, b) => a - b);
    log(`line placement counts: min=${counts[0]} p25=${counts[(counts.length / 4) | 0]} median=${counts[(counts.length / 2) | 0]}`);
  }
  if (solver.isSolved()) return { grid: solver.grid, solved: true, puzzle };

  if (process.argv.includes("--probe-only")) {
    const pb = { left: 1000000 };
    for (let round = 0; round < 30 && !solver.isSolved(); round++) {
      const before = solver.unknown;
      probeRound(solver, pb);
      log(`probe round ${round}: unknown=${solver.unknown} probesLeft=${pb.left} ${DEBUG ? (performance.now() - t0).toFixed(0) + "ms" : ""}`);
      if (solver.unknown === before) break;
    }
    return { grid: completeGrid(solver), solved: solver.isSolved(), puzzle };
  }
  const lsOnly = process.argv.includes("--ls-only") || process.argv.includes("--walk-only");
  const dfsOnly = process.argv.includes("--dfs-only");
  if (!lsOnly) {
    if (!dfsOnly) {
      // Probing rounds, stopped early when a round barely helps (the big
      // puzzles gain almost nothing from single-cell probing at the root).
      const probeBudget = { left: work.probes };
      for (let round = 0; round < 8 && !solver.isSolved(); round++) {
        const before = solver.unknown;
        probeRound(solver, probeBudget, before > 1000 ? 800 : Infinity);
        const gained = before - solver.unknown;
        log(`probe round ${round}: unknown=${solver.unknown} probesLeft=${probeBudget.left} ${DEBUG ? (performance.now() - t0).toFixed(0) + "ms" : ""}`);
        const triedApprox = before > 1000 ? Math.min(before, 800) : before;
        if (gained < Math.max(4, triedApprox * 0.02)) break;
      }
      if (solver.isSolved()) return { grid: solver.grid, solved: true, puzzle };
    }

    const dfsBudget = { left: work.nodes, used: 0 };
    const found = dfs(solver.clone(), dfsBudget);
    log(`dfs done: nodesUsed=${dfsBudget.used} nodesLeft=${dfsBudget.left} found=${!!found} ${DEBUG ? (performance.now() - t0).toFixed(0) + "ms" : ""}`);
    if (found) return { grid: found.grid, solved: true, puzzle };
    if (dfsOnly) return { grid: completeGrid(solver), solved: false, puzzle };
  }

  const lsInfo = {};
  if (!process.argv.includes("--walk-only")) {
    const lsBudget = { left: work.flips };
    const ls = localSearch(solver, text, lsBudget, lsInfo);
    log(`local search: flipsLeft=${lsBudget.left} found=${!!ls} ${DEBUG ? (performance.now() - t0).toFixed(0) + "ms" : ""}`);
    if (ls) return { grid: ls, solved: true, puzzle };
  }

  const walkBudget = { left: work.walk };
  const walkInfo = {};
  const ws = walkSat(solver, text, walkBudget, lsInfo.bestGrid || null, walkInfo);
  log(`walksat: budgetLeft=${walkBudget.left} found=${!!ws} bestEnergy=${walkInfo.bestEnergy} ${DEBUG ? (performance.now() - t0).toFixed(0) + "ms" : ""}`);
  if (ws) return { grid: ws, solved: true, puzzle };

  const lnsBudget = { left: work.lns };
  const lns = lnsRepair(solver, walkInfo.bestGrid || lsInfo.bestGrid || null, text, lnsBudget);
  log(`lns: budgetLeft=${lnsBudget.left} found=${!!lns} ${DEBUG ? (performance.now() - t0).toFixed(0) + "ms" : ""}`);
  if (lns) return { grid: lns, solved: true, puzzle };

  return { grid: completeGrid(solver), solved: false, puzzle };
}

// Best-effort completion: fill each row with a placement consistent with
// known cells; leftover unknowns become empty. Always format-valid.
function completeGrid(solver) {
  const { W, H } = solver;
  const out = Int8Array.from(solver.grid);
  const vals = new Int8Array(W);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) vals[c] = out[r * W + c];
    const placements = enumeratePlacements(solver.rowAuto[r], vals, W, 1);
    if (placements.length > 0) {
      for (let c = 0; c < W; c++) out[r * W + c] = placements[0][c];
    }
  }
  for (let i = 0; i < W * H; i++) if (out[i] === 0) out[i] = 2;
  return out;
}

function verify(grid, puzzle) {
  const { W, H, rows, cols } = puzzle;
  const runsOf = (line) => {
    const runs = [];
    let run = 0;
    for (const v of line) {
      if (v === 1) run++;
      else if (run > 0) { runs.push(run); run = 0; }
    }
    if (run > 0) runs.push(run);
    return runs;
  };
  const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
  for (let r = 0; r < H; r++) {
    const line = [];
    for (let c = 0; c < W; c++) line.push(grid[r * W + c]);
    if (!eq(runsOf(line), rows[r])) return false;
  }
  for (let c = 0; c < W; c++) {
    const line = [];
    for (let r = 0; r < H; r++) line.push(grid[r * W + c]);
    if (!eq(runsOf(line), cols[c])) return false;
  }
  return true;
}

// ---------- main ----------
function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  const ids = readdirSync(inputDir)
    .filter((d) => {
      try { return statSync(join(inputDir, d)).isDirectory(); } catch { return false; }
    })
    .sort();
  const puzzles = ids.map((id) => {
    const text = readFileSync(join(inputDir, id, "puzzle.txt"), "utf8");
    const head = text.split("\n")[0].trim().split(/\s+/).map(Number);
    return { id, text, area: head[0] * head[1] };
  });
  for (const p of puzzles) {
    const t0 = DEBUG ? performance.now() : 0;
    const work = p.area <= 1600
      ? { probes: 8000, nodes: 5000, flips: 30000, walk: 30000, lns: 0 }
      : p.area <= 3000
        ? { probes: 4000, nodes: 1000, flips: 50000, walk: 50000, lns: 400 }
        : { probes: 1600, nodes: 80, flips: 90000, walk: 50000, lns: 600 };
    const { grid, solved, puzzle } = solvePuzzle(p.text, work);
    const ok = verify(grid, puzzle);
    log(`${p.id} ${puzzle.W}x${puzzle.H} solved=${solved} verified=${ok} ${DEBUG ? (performance.now() - t0).toFixed(0) + "ms" : ""}`);
    const outDir = join(outputDir, p.id);
    mkdirSync(outDir, { recursive: true, mode: 0o755 });
    const lines = [];
    for (let r = 0; r < puzzle.H; r++) {
      let line = "";
      for (let c = 0; c < puzzle.W; c++) line += grid[r * puzzle.W + c] === 1 ? "#" : ".";
      lines.push(line);
    }
    const outFile = join(outDir, "solution.txt");
    writeFileSync(outFile, lines.join("\n") + "\n", { mode: 0o644 });
    try { chmodSync(outFile, 0o644); } catch {}
  }
}

main();
