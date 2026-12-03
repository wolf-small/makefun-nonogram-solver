// Nonogram solver entry for make.fun's "Build the best nonogram solver" bounty.
//
// Approach:
//   1. Line solving by dynamic programming over a small automaton that scans
//      a row/column left to right tracking (blocks placed, current run).
//      Forward + backward reachability gives, for every cell, whether it can
//      still be filled and/or empty in some completion of the line; cells
//      with only one feasible value are forced. Each line's automaton
//      (states + transitions) is precomputed once per puzzle.
//   2. Constraint propagation: forced cells dirty their perpendicular lines,
//      which are re-solved until a fixpoint or a contradiction.
//   3. Depth-first search over the remaining unknowns, branching on a cell
//      of the line with the fewest remaining placements, majority value
//      first, propagating at every node. When a search subtree fails fast,
//      the branch cell's other value is forced (a cheap form of probing).
//
// The whole run is deterministic: work is budgeted in line solves, never by
// the clock, and nothing is read from the environment.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// Input/output roots: the harness may point these elsewhere via environment
// (process driver); in the sandbox they are the /input and /output mounts.
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

// Cell states.
const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Work budget, counted in line solves, shared over the whole set. Calibrated
// so the practice set finishes well inside the 60 s wall on this machine;
// the grader's sandbox is slower, so keep a wide margin.
const TOTAL_WORK_BUDGET = 700000;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split("\n");
  const head = lines[0].trim().split(/\s+/).map(Number);
  const width = head[0];
  const height = head[1];
  const parseClue = (s: string | undefined): number[] => {
    if (s === undefined) return [];
    const t = s.trim();
    if (t === "" || t === "0") return [];
    return t.split(/\s+/).map(Number).filter((n) => n > 0);
  };
  const rowClues: number[][] = [];
  for (let r = 0; r < height; r++) rowClues.push(parseClue(lines[1 + r]));
  const colClues: number[][] = [];
  for (let c = 0; c < width; c++) colClues.push(parseClue(lines[1 + height + c]));
  return { width, height, rowClues, colClues };
}

// ---------------------------------------------------------------------------
// Line automaton
// ---------------------------------------------------------------------------
//
// State (j, r): j blocks fully placed, r = length of the ongoing run of
// block j (r = 0 means "between blocks"). Transitions on a cell value:
//   0: (j, 0) -> (j, 0);  (j, B[j]) -> (j + 1, 0)
//   1: (j, r) -> (j, r + 1) when r < B[j]
// Accepting end states: (k, 0), and (k - 1, B[k - 1]) (last block ends flush
// with the line end).

interface LineProgram {
  clueKey: string; // clue as text, used in the line-result cache key
  states: number; // number of valid states
  trans0: Int32Array; // next state on empty cell, -1 = impossible
  trans1: Int32Array; // next state on filled cell, -1 = impossible
  accept: Uint8Array;
  start: number;
  emptyClue: boolean;
}

function buildLineProgram(clue: number[]): LineProgram {
  const k = clue.length;
  if (k === 0) {
    return {
      states: 1,
      trans0: new Int32Array([0]),
      trans1: new Int32Array([-1]),
      accept: new Uint8Array([1]),
      start: 0,
      emptyClue: true,
      clueKey: "",
    };
  }
  // Enumerate valid states: (j, 0) for j in 0..k, and (j, r) for 1<=r<=B[j].
  const indexOf = new Map<string, number>();
  const js: number[] = [];
  const rs: number[] = [];
  const add = (j: number, r: number): number => {
    const key = j + "," + r;
    let idx = indexOf.get(key);
    if (idx === undefined) {
      idx = js.length;
      indexOf.set(key, idx);
      js.push(j);
      rs.push(r);
    }
    return idx;
  };
  for (let j = 0; j <= k; j++) add(j, 0);
  for (let j = 0; j < k; j++) for (let r = 1; r <= clue[j]; r++) add(j, r);
  const states = js.length;
  const trans0 = new Int32Array(states).fill(-1);
  const trans1 = new Int32Array(states).fill(-1);
  const accept = new Uint8Array(states);
  for (let s = 0; s < states; s++) {
    const j = js[s];
    const r = rs[s];
    if (r === 0) trans0[s] = add(j, 0);
    else if (r === clue[j]) trans0[s] = add(j + 1, 0);
    if (j < k && r < clue[j]) trans1[s] = add(j, r + 1);
    if ((j === k && r === 0) || (j === k - 1 && r === clue[j])) accept[s] = 1;
  }
  return { states, trans0, trans1, accept, start: add(0, 0), emptyClue: false, clueKey: clue.join(" ") };
}

// Placement counts are effectively uncapped (max ~2^70 for our line lengths,
// far below 1e300) so heuristic ordering sees real differences between lines.
const PLACEMENT_CAP = 1e300;

// Scratch buffers reused by every line solve (single-threaded, and solveLine
// never calls itself, so sharing is safe). Sized for lines up to 256 cells
// and 256 automaton states; larger lines fall back to fresh allocation.
const SCRATCH_SIZE = 256 * 256;
const scratchForward = new Uint8Array(SCRATCH_SIZE);
const scratchBackward = new Uint8Array(SCRATCH_SIZE);
const scratchCounts = new Float64Array(SCRATCH_SIZE);

interface LineResult {
  contradiction: boolean;
  feasible: Uint8Array; // per cell bitmask: 1 = empty feasible, 2 = filled
  placements: number;
}

// Solve one line in place: cells are grid[start + i*step] for i in 0..n-1.
function solveLineUncached(
  grid: Int8Array,
  start: number,
  step: number,
  n: number,
  prog: LineProgram,
  feasible: Uint8Array,
): LineResult {
  const S = prog.states;
  const { trans0, trans1, accept } = prog;
  const need = (n + 1) * S;
  const forward = need <= SCRATCH_SIZE ? scratchForward : new Uint8Array(need);
  const counts = need <= SCRATCH_SIZE ? scratchCounts : new Float64Array(need);
  forward.fill(0, 0, need);
  counts.fill(0, 0, need);
  forward[prog.start] = 1;
  counts[prog.start] = 1;
  for (let i = 0; i < n; i++) {
    const cell = grid[start + i * step];
    const fo = i * S;
    const no = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!forward[fo + s]) continue;
      const ways = counts[fo + s];
      if (cell !== FILLED) {
        const t = trans0[s];
        if (t >= 0) {
          forward[no + t] = 1;
          const v = counts[no + t] + ways;
          counts[no + t] = v > PLACEMENT_CAP ? PLACEMENT_CAP : v;
        }
      }
      if (cell !== EMPTY) {
        const t = trans1[s];
        if (t >= 0) {
          forward[no + t] = 1;
          const v = counts[no + t] + ways;
          counts[no + t] = v > PLACEMENT_CAP ? PLACEMENT_CAP : v;
        }
      }
    }
  }
  let placements = 0;
  let anyAccept = false;
  const lastOff = n * S;
  for (let s = 0; s < S; s++) {
    if (accept[s] && forward[lastOff + s]) {
      anyAccept = true;
      placements += counts[lastOff + s];
    }
  }
  if (!anyAccept) return { contradiction: true, feasible, placements: 0 };
  if (placements > PLACEMENT_CAP) placements = PLACEMENT_CAP;

  const backward = need <= SCRATCH_SIZE ? scratchBackward : new Uint8Array(need);
  backward.fill(0, 0, need);
  for (let s = 0; s < S; s++) if (accept[s]) backward[lastOff + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cell = grid[start + i * step];
    const bo = i * S;
    const no = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = false;
      if (cell !== FILLED) {
        const t = trans0[s];
        if (t >= 0 && backward[no + t]) ok = true;
      }
      if (!ok && cell !== EMPTY) {
        const t = trans1[s];
        if (t >= 0 && backward[no + t]) ok = true;
      }
      if (ok) backward[bo + s] = 1;
    }
  }

  for (let i = 0; i < n; i++) {
    const cell = grid[start + i * step];
    let mask = 0;
    const fo = i * S;
    const bo = (i + 1) * S;
    for (let s = 0; s < S && mask !== 3; s++) {
      if (!forward[fo + s]) continue;
      if (cell !== FILLED) {
        const t = trans0[s];
        if (t >= 0 && backward[bo + t]) mask |= 1;
      }
      if (cell !== EMPTY) {
        const t = trans1[s];
        if (t >= 0 && backward[bo + t]) mask |= 2;
      }
    }
    feasible[i] = mask;
    if (mask === 0) return { contradiction: true, feasible, placements: 0 };
  }
  return { contradiction: false, feasible, placements };
}

// Line-result cache: probing and backtracking re-solve the same line states
// many times. Keyed by clue + cell pattern; cleared per puzzle and whenever
// it grows past a bound (results are identical with or without the cache).
const lineCache = new Map<string, { contradiction: boolean; placements: number; feas: Uint8Array }>();
const LINE_CACHE_MAX = 500000;

function solveLine(
  grid: Int8Array,
  start: number,
  step: number,
  n: number,
  prog: LineProgram,
  feasible: Uint8Array,
): LineResult {
  let key = prog.clueKey + "|";
  for (let i = 0; i < n; i++) key += grid[start + i * step] + ",";
  const hit = lineCache.get(key);
  if (hit) {
    feasible.set(hit.feas.subarray(0, n));
    return { contradiction: hit.contradiction, feasible, placements: hit.placements };
  }
  const res = solveLineUncached(grid, start, step, n, prog, feasible);
  if (lineCache.size >= LINE_CACHE_MAX) lineCache.clear();
  lineCache.set(key, { contradiction: res.contradiction, placements: res.placements, feas: feasible.slice(0, n) });
  return res;
}

// ---------------------------------------------------------------------------
// Local search (min-conflicts over cells, cost = min flips per line)
// ---------------------------------------------------------------------------
//
// For a fully assigned line, the cost is the minimum number of cell flips
// that would make it satisfy its clue (automaton DP with flip costs). The
// same DP pair gives, for every cell, the cost change if that cell flips.

const scratchCostF = new Float64Array(SCRATCH_SIZE);
const scratchCostB = new Float64Array(SCRATCH_SIZE);

// Returns the line's min-flip cost; outDelta[i] = cost change (this line
// only) if cell i flips. Cells are read from grid[start + i*step] and must
// be EMPTY or FILLED (no UNKNOWN).
function lineFlipCosts(
  grid: Int8Array,
  start: number,
  step: number,
  n: number,
  prog: LineProgram,
  outDelta: Float64Array,
): number {
  const S = prog.states;
  const { trans0, trans1, accept } = prog;
  const need = (n + 1) * S;
  const F = need <= SCRATCH_SIZE ? scratchCostF : new Float64Array(need);
  const B = need <= SCRATCH_SIZE ? scratchCostB : new Float64Array(need);
  const INF = 1e9;
  F.fill(INF, 0, need);
  B.fill(INF, 0, need);
  F[prog.start] = 0;
  for (let i = 0; i < n; i++) {
    const cur = grid[start + i * step];
    const fo = i * S;
    const no = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const base = F[fo + s];
      if (base >= INF) continue;
      const t0 = trans0[s];
      if (t0 >= 0) {
        const v = base + (cur === FILLED ? 1 : 0);
        if (v < F[no + t0]) F[no + t0] = v;
      }
      const t1 = trans1[s];
      if (t1 >= 0) {
        const v = base + (cur === EMPTY ? 1 : 0);
        if (v < F[no + t1]) F[no + t1] = v;
      }
    }
  }
  const lastOff = n * S;
  let lineCost = INF;
  for (let s = 0; s < S; s++) if (accept[s]) B[lastOff + s] = 0;
  for (let s = 0; s < S; s++) if (accept[s] && F[lastOff + s] < lineCost) lineCost = F[lastOff + s];
  for (let i = n - 1; i >= 0; i--) {
    const cur = grid[start + i * step];
    const bo = i * S;
    const no = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let best = INF;
      const t0 = trans0[s];
      if (t0 >= 0) {
        const v = (cur === FILLED ? 1 : 0) + B[no + t0];
        if (v < best) best = v;
      }
      const t1 = trans1[s];
      if (t1 >= 0) {
        const v = (cur === EMPTY ? 1 : 0) + B[no + t1];
        if (v < best) best = v;
      }
      B[bo + s] = best;
    }
  }
  for (let i = 0; i < n; i++) {
    const cur = grid[start + i * step];
    const fo = i * S;
    const bo = (i + 1) * S;
    let bestFlip = INF;
    for (let s = 0; s < S; s++) {
      const base = F[fo + s];
      if (base >= INF) continue;
      // Cost of the best completion where cell i takes the flipped value.
      const t = cur === FILLED ? trans0[s] : trans1[s];
      if (t >= 0) {
        const v = base + 1 + B[bo + t];
        if (v < bestFlip) bestFlip = v;
      }
    }
    outDelta[i] = bestFlip - lineCost;
  }
  return lineCost;
}

// Sample one valid placement of a line respecting fixed cells (grid values
// EMPTY/FILLED are fixed, UNKNOWN are free), choosing by PRNG among feasible
// values. Writes the placement into out[0..n-1] as EMPTY/FILLED.
function samplePlacement(
  grid: Int8Array,
  start: number,
  step: number,
  n: number,
  prog: LineProgram,
  out: Int8Array,
  rand: () => number,
): void {
  const S = prog.states;
  const { trans0, trans1, accept } = prog;
  const need = (n + 1) * S;
  const backward = need <= SCRATCH_SIZE ? scratchBackward : new Uint8Array(need);
  backward.fill(0, 0, need);
  const lastOff = n * S;
  for (let s = 0; s < S; s++) if (accept[s]) backward[lastOff + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cell = grid[start + i * step];
    const bo = i * S;
    const no = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = false;
      if (cell !== FILLED) {
        const t = trans0[s];
        if (t >= 0 && backward[no + t]) ok = true;
      }
      if (!ok && cell !== EMPTY) {
        const t = trans1[s];
        if (t >= 0 && backward[no + t]) ok = true;
      }
      if (ok) backward[bo + s] = 1;
    }
  }
  let state = prog.start;
  for (let i = 0; i < n; i++) {
    const cell = grid[start + i * step];
    const no = (i + 1) * S;
    const can0 = cell !== FILLED && trans0[state] >= 0 && backward[no + trans0[state]] === 1;
    const can1 = cell !== EMPTY && trans1[state] >= 0 && backward[no + trans1[state]] === 1;
    let v: number;
    if (can0 && can1) v = rand() < 0.5 ? EMPTY : FILLED;
    else v = can1 ? FILLED : EMPTY;
    out[i] = v;
    state = v === FILLED ? trans1[state] : trans0[state];
  }
}

// Find a placement of a line minimizing the sum of per-cell costs
// (cost0[i] if cell i is empty, cost1[i] if filled), respecting fixed cells
// (grid values EMPTY/FILLED where fixedMask is 1). Writes EMPTY/FILLED into
// out[0..n-1]. Ties are broken by rand. Returns the placement's total cost.
function minCostPlacement(
  grid: Int8Array,
  start: number,
  step: number,
  n: number,
  prog: LineProgram,
  fixedMask: Uint8Array,
  cost0: Float64Array,
  cost1: Float64Array,
  out: Int8Array,
  rand: () => number,
): number {
  const S = prog.states;
  const { trans0, trans1, accept } = prog;
  const need = (n + 1) * S;
  const F = need <= SCRATCH_SIZE ? scratchCostF : new Float64Array(need);
  const INF = 1e18;
  F.fill(INF, 0, need);
  F[prog.start] = 0;
  for (let i = 0; i < n; i++) {
    const idx = start + i * step;
    const fixed = fixedMask[idx] === 1;
    const cur = grid[idx];
    const fo = i * S;
    const no = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const base = F[fo + s];
      if (base >= INF) continue;
      if (!fixed || cur === EMPTY) {
        const t = trans0[s];
        if (t >= 0) {
          const v = base + cost0[i];
          if (v < F[no + t]) F[no + t] = v;
        }
      }
      if (!fixed || cur === FILLED) {
        const t = trans1[s];
        if (t >= 0) {
          const v = base + cost1[i];
          if (v < F[no + t]) F[no + t] = v;
        }
      }
    }
  }
  const lastOff = n * S;
  let bestState = -1;
  let bestCost = INF;
  for (let s = 0; s < S; s++) {
    if (accept[s] && F[lastOff + s] < bestCost) {
      bestCost = F[lastOff + s];
      bestState = s;
    }
  }
  // Traceback: walk states backward, collecting candidate predecessors.
  let state = bestState;
  for (let i = n - 1; i >= 0; i--) {
    const idx = start + i * step;
    const fixed = fixedMask[idx] === 1;
    const cur = grid[idx];
    const fo = i * S;
    const target = F[(i + 1) * S + state];
    const options: { v: number; s: number }[] = [];
    for (let s = 0; s < S; s++) {
      const base = F[fo + s];
      if (base >= INF) continue;
      if ((!fixed || cur === EMPTY) && trans0[s] === state && Math.abs(base + cost0[i] - target) < 1e-9) {
        options.push({ v: EMPTY, s });
      }
      if ((!fixed || cur === FILLED) && trans1[s] === state && Math.abs(base + cost1[i] - target) < 1e-9) {
        options.push({ v: FILLED, s });
      }
    }
    const pick = options[Math.floor(rand() * options.length)] ?? { v: EMPTY, s: state };
    out[i] = pick.v;
    state = pick.s;
  }
  return bestCost;
}

// Deterministic PRNG (mulberry32) seeded from the puzzle text.
function makeRand(seedText: string): () => number {
  let h = 2166136261;
  for (let i = 0; i < seedText.length; i++) {
    h ^= seedText.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  let a = h >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Propagation + search
// ---------------------------------------------------------------------------

class Solver {
  readonly puzzle: Puzzle;
  grid: Int8Array;
  workLeft: number;
  rowProgs: LineProgram[];
  colProgs: LineProgram[];
  rowPlacements: Float64Array;
  colPlacements: Float64Array;
  private feasibleScratch: Uint8Array;

  constructor(puzzle: Puzzle, workBudget: number) {
    this.puzzle = puzzle;
    this.grid = new Int8Array(puzzle.width * puzzle.height).fill(UNKNOWN);
    this.workLeft = workBudget;
    this.rowProgs = puzzle.rowClues.map(buildLineProgram);
    this.colProgs = puzzle.colClues.map(buildLineProgram);
    this.rowPlacements = new Float64Array(puzzle.height).fill(-1);
    this.colPlacements = new Float64Array(puzzle.width).fill(-1);
    this.feasibleScratch = new Uint8Array(Math.max(puzzle.width, puzzle.height));
  }

  // Propagate to a fixpoint. Returns false on contradiction.
  propagate(dirtyRows: Set<number>, dirtyCols: Set<number>): boolean {
    const { width, height } = this.puzzle;
    const feasible = this.feasibleScratch;
    while (dirtyRows.size > 0 || dirtyCols.size > 0) {
      if (this.workLeft <= 0) return true; // budget spent: stop, keep partial grid
      if (dirtyRows.size > 0) {
        const r = dirtyRows.values().next().value as number;
        dirtyRows.delete(r);
        this.workLeft--;
        const res = solveLine(this.grid, r * width, 1, width, this.rowProgs[r], feasible);
        if (res.contradiction) return false;
        this.rowPlacements[r] = res.placements;
        for (let c = 0; c < width; c++) {
          const idx = r * width + c;
          if (this.grid[idx] !== UNKNOWN) continue;
          const m = feasible[c];
          if (m === 1) {
            this.grid[idx] = EMPTY;
            dirtyCols.add(c);
          } else if (m === 2) {
            this.grid[idx] = FILLED;
            dirtyCols.add(c);
          }
        }
      } else {
        const c = dirtyCols.values().next().value as number;
        dirtyCols.delete(c);
        this.workLeft--;
        const res = solveLine(this.grid, c, width, height, this.colProgs[c], feasible);
        if (res.contradiction) return false;
        this.colPlacements[c] = res.placements;
        for (let r = 0; r < height; r++) {
          const idx = r * width + c;
          if (this.grid[idx] !== UNKNOWN) continue;
          const m = feasible[r];
          if (m === 1) {
            this.grid[idx] = EMPTY;
            dirtyRows.add(r);
          } else if (m === 2) {
            this.grid[idx] = FILLED;
            dirtyRows.add(r);
          }
        }
      }
    }
    return true;
  }

  // Probing: for an unknown cell, propagate with the cell filled and with
  // the cell empty. A contradiction on one side forces the other value;
  // cells that come out the same on both sides are forced too (intersection
  // probing). Cells are probed most-constrained first. Stops when a pass
  // makes no progress, when workLeft reaches the reserve, or when this call
  // has spent workCap line solves.
  // Returns false if the base grid itself is contradictory.
  private probe(reserve: number, workCap: number): boolean {
    const { width } = this.puzzle;
    const floor = Math.max(reserve, this.workLeft - workCap);
    let progress = true;
    while (progress && this.workLeft > floor) {
      progress = false;
      // Order unknown cells by the placements of their tighter line.
      const cells: number[] = [];
      for (let idx = 0; idx < this.grid.length; idx++) {
        if (this.grid[idx] === UNKNOWN) cells.push(idx);
      }
      cells.sort((a, b) => {
        const ra = Math.floor(a / width);
        const ca = a % width;
        const rb = Math.floor(b / width);
        const cb = b % width;
        const pa = Math.min(
          this.rowPlacements[ra] < 0 ? PLACEMENT_CAP : this.rowPlacements[ra],
          this.colPlacements[ca] < 0 ? PLACEMENT_CAP : this.colPlacements[ca],
        );
        const pb = Math.min(
          this.rowPlacements[rb] < 0 ? PLACEMENT_CAP : this.rowPlacements[rb],
          this.colPlacements[cb] < 0 ? PLACEMENT_CAP : this.colPlacements[cb],
        );
        return pa - pb;
      });
      for (const idx of cells) {
        if (this.workLeft <= floor) break;
        if (this.grid[idx] !== UNKNOWN) continue;
        const r = Math.floor(idx / width);
        const c = idx % width;
        const base = this.grid.slice();
        const baseRowP = this.rowPlacements.slice();
        const baseColP = this.colPlacements.slice();

        this.grid[idx] = FILLED;
        const okFilled = this.propagate(new Set([r]), new Set([c]));
        const gridFilled = okFilled ? this.grid.slice() : null;

        this.grid.set(base);
        this.rowPlacements.set(baseRowP);
        this.colPlacements.set(baseColP);
        this.grid[idx] = EMPTY;
        const okEmpty = this.propagate(new Set([r]), new Set([c]));
        const gridEmpty = okEmpty ? this.grid.slice() : null;

        this.grid.set(base);
        this.rowPlacements.set(baseRowP);
        this.colPlacements.set(baseColP);

        if (!okFilled && !okEmpty) return false;
        if (!okFilled || !okEmpty) {
          this.grid[idx] = okFilled ? FILLED : EMPTY;
          if (!this.propagate(new Set([r]), new Set([c]))) return false;
          progress = true;
          continue;
        }
        // Intersection: cells known and equal on both sides are forced.
        const forcedRows = new Set<number>();
        const forcedCols = new Set<number>();
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] !== UNKNOWN) continue;
          const a = gridFilled![i];
          const b = gridEmpty![i];
          if (a !== UNKNOWN && a === b) {
            this.grid[i] = a;
            forcedRows.add(Math.floor(i / width));
            forcedCols.add(i % width);
          }
        }
        if (forcedRows.size > 0 || forcedCols.size > 0) {
          if (!this.propagate(forcedRows, forcedCols)) return false;
          progress = true;
        }
      }
    }
    return true;
  }

  private unknownCount(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++;
    return n;
  }

  // Choose a branching cell: unknown cell on the line (row or column) with
  // the fewest remaining placements; ties broken by the perpendicular line.
  private chooseCell(): number {
    const { width } = this.puzzle;
    let best = -1;
    let bestScore = Infinity;
    for (let idx = 0; idx < this.grid.length; idx++) {
      if (this.grid[idx] !== UNKNOWN) continue;
      const r = Math.floor(idx / width);
      const c = idx % width;
      const rp = this.rowPlacements[r] < 0 ? PLACEMENT_CAP : this.rowPlacements[r];
      const cp = this.colPlacements[c] < 0 ? PLACEMENT_CAP : this.colPlacements[c];
      const score = Math.log(Math.min(rp, cp) + 1) * 100 + Math.log(Math.max(rp, cp) + 1);
      if (score < bestScore) {
        bestScore = score;
        best = idx;
      }
    }
    return best;
  }

  // Fraction of completions of the cell's row in which the cell is filled.
  private filledFraction(idx: number): number {
    const { width } = this.puzzle;
    const r = Math.floor(idx / width);
    const saved = this.grid[idx];
    this.grid[idx] = FILLED;
    const withFilled = solveLine(this.grid, r * width, 1, width, this.rowProgs[r], this.feasibleScratch).placements;
    this.grid[idx] = EMPTY;
    const withEmpty = solveLine(this.grid, r * width, 1, width, this.rowProgs[r], this.feasibleScratch).placements;
    this.grid[idx] = saved;
    this.workLeft -= 2;
    if (withFilled + withEmpty === 0) return 0.5;
    return withFilled / (withFilled + withEmpty);
  }

  private search(depth: number): boolean {
    if (this.unknownCount() === 0) return true;
    if (this.workLeft <= 0) return false;
    // Probe at every node. At the root, run probing to (near) closure: it is
    // by far the strongest inference on loose puzzles. Deeper nodes get a
    // shrinking cap so the search itself keeps most of the budget.
    const cap = depth === 0 ? Math.floor(this.workLeft * 0.9) : Math.max(500, 16000 >> depth);
    if (!this.probe(0, cap)) return false;
    if (this.unknownCount() === 0) return true;
    if (this.workLeft <= 0) return false;
    const idx = this.chooseCell();
    if (idx < 0) return true;
    const { width } = this.puzzle;
    const r = Math.floor(idx / width);
    const c = idx % width;
    const frac = this.filledFraction(idx);
    const order = frac >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const saved = this.grid.slice();
      const savedRowP = this.rowPlacements.slice();
      const savedColP = this.colPlacements.slice();
      this.grid[idx] = v;
      if (this.propagate(new Set([r]), new Set([c])) && this.search(depth + 1)) return true;
      this.grid.set(saved);
      this.rowPlacements.set(savedRowP);
      this.colPlacements.set(savedColP);
      if (this.workLeft <= 0) return false;
    }
    return false;
  }

  // Alternating re-placement local search over the cells propagation left
  // unknown. Cost of a line = min flips to satisfy its clue. Each sweep
  // computes, for every cell, the pressure from its perpendicular line
  // (how much that line's cost would change if the cell took each value),
  // then re-places every line of the other orientation optimally against
  // those pressures. A sweep leaves its own orientation fully satisfied;
  // alternating sweeps drive the other orientation's cost to zero.
  // Deterministic: all choices come from a PRNG seeded by the puzzle text.
  // Consumes workLeft (1 unit per DP). On success this.grid holds the
  // solution.
  private localSearch(seedText: string): boolean {
    const { width, height } = this.puzzle;
    const rand = makeRand(seedText);
    const fixed = new Uint8Array(this.grid.length);
    for (let i = 0; i < this.grid.length; i++) fixed[i] = this.grid[i] !== UNKNOWN ? 1 : 0;
    const work = this.grid.slice();
    const deltaScratch = new Float64Array(Math.max(width, height));
    const placeScratch = new Int8Array(Math.max(width, height));
    const press0 = new Float64Array(this.grid.length);
    const press1 = new Float64Array(this.grid.length);
    const cost0 = new Float64Array(Math.max(width, height));
    const cost1 = new Float64Array(Math.max(width, height));

    const initGrid = (): void => {
      for (let r = 0; r < height; r++) {
        samplePlacement(work, r * width, 1, width, this.rowProgs[r], placeScratch, rand);
        for (let c = 0; c < width; c++) {
          if (!fixed[r * width + c]) work[r * width + c] = placeScratch[c];
        }
        this.workLeft--;
      }
    };

    // Total min-flip cost over all lines of one orientation.
    const totalCost = (rows: boolean): number => {
      let t = 0;
      if (rows) {
        for (let r = 0; r < height; r++) {
          t += lineFlipCosts(work, r * width, 1, width, this.rowProgs[r], deltaScratch);
          this.workLeft--;
        }
      } else {
        for (let c = 0; c < width; c++) {
          t += lineFlipCosts(work, c, width, height, this.colProgs[c], deltaScratch);
          this.workLeft--;
        }
      }
      return t;
    };

    // Pressures from columns, then re-place every row against them.
    const rowSweep = (noise: number): void => {
      for (let c = 0; c < width; c++) {
        lineFlipCosts(work, c, width, height, this.colProgs[c], deltaScratch);
        this.workLeft--;
        for (let r = 0; r < height; r++) {
          const idx = r * width + c;
          const d = deltaScratch[r];
          if (work[idx] === FILLED) {
            press1[idx] = 0;
            press0[idx] = d;
          } else {
            press0[idx] = 0;
            press1[idx] = d;
          }
        }
      }
      for (let r = 0; r < height; r++) {
        for (let c = 0; c < width; c++) {
          const idx = r * width + c;
          cost0[c] = press0[idx] + (noise > 0 ? rand() * noise : 0);
          cost1[c] = press1[idx] + (noise > 0 ? rand() * noise : 0);
        }
        minCostPlacement(work, r * width, 1, width, this.rowProgs[r], fixed, cost0, cost1, placeScratch, rand);
        this.workLeft--;
        for (let c = 0; c < width; c++) work[r * width + c] = placeScratch[c];
      }
    };

    // Pressures from rows, then re-place every column against them.
    const colSweep = (noise: number): void => {
      for (let r = 0; r < height; r++) {
        lineFlipCosts(work, r * width, 1, width, this.rowProgs[r], deltaScratch);
        this.workLeft--;
        for (let c = 0; c < width; c++) {
          const idx = r * width + c;
          const d = deltaScratch[c];
          if (work[idx] === FILLED) {
            press1[idx] = 0;
            press0[idx] = d;
          } else {
            press0[idx] = 0;
            press1[idx] = d;
          }
        }
      }
      for (let c = 0; c < width; c++) {
        for (let r = 0; r < height; r++) {
          const idx = r * width + c;
          cost0[r] = press0[idx] + (noise > 0 ? rand() * noise : 0);
          cost1[r] = press1[idx] + (noise > 0 ? rand() * noise : 0);
        }
        minCostPlacement(work, c, width, height, this.colProgs[c], fixed, cost0, cost1, placeScratch, rand);
        this.workLeft--;
        for (let r = 0; r < height; r++) work[r * width + c] = placeScratch[r];
      }
    };

    initGrid();
    let best = totalCost(false);
    if (best === 0) {
      this.grid.set(work);
      return true;
    }
    let noise = 0;
    let staleCycles = 0;
    while (this.workLeft > 0) {
      rowSweep(noise);
      let t = totalCost(false);
      if (t === 0) {
        this.grid.set(work);
        return true;
      }
      colSweep(noise);
      t = totalCost(true);
      if (t === 0) {
        this.grid.set(work);
        return true;
      }
      if (t < best) {
        best = t;
        staleCycles = 0;
        noise = 0;
      } else if (++staleCycles >= 6) {
        staleCycles = 0;
        noise = noise === 0 ? 0.7 : noise * 1.6;
        if (noise > 6) {
          noise = 0;
          initGrid();
          best = totalCost(false);
          if (best === 0) {
            this.grid.set(work);
            return true;
          }
        }
      }
    }
    return false;
  }

  solve(seedText: string): boolean {
    const rows = new Set<number>();
    const cols = new Set<number>();
    for (let r = 0; r < this.puzzle.height; r++) rows.add(r);
    for (let c = 0; c < this.puzzle.width; c++) cols.add(c);
    if (!this.propagate(rows, cols)) return false;
    if (this.unknownCount() === 0) return true;
    const propagated = this.grid.slice();
    const savedRowP = this.rowPlacements.slice();
    const savedColP = this.colPlacements.slice();
    // Exact search first (root probing closure + DFS), keeping a small
    // reserve for local search as a fallback on very loose puzzles.
    // Restore the propagated grid between phases and on failure.
    const total = this.workLeft;
    const lsReserve = Math.floor(total * 0.15);
    this.workLeft = total - lsReserve;
    if (this.search(0)) return true;
    const searchSpent = total - lsReserve - this.workLeft;
    this.workLeft = total - searchSpent;
    this.grid.set(propagated);
    this.rowPlacements.set(savedRowP);
    this.colPlacements.set(savedColP);
    if (this.localSearch(seedText)) return true;
    this.grid.set(propagated);
    this.rowPlacements.set(savedRowP);
    this.colPlacements.set(savedColP);
    return false;
  }

  // Best-effort output grid: unknowns become empty cells.
  toText(): string {
    const { width, height } = this.puzzle;
    const lines: string[] = [];
    for (let r = 0; r < height; r++) {
      let line = "";
      for (let c = 0; c < width; c++) {
        line += this.grid[r * width + c] === FILLED ? "#" : ".";
      }
      lines.push(line);
    }
    return lines.join("\n") + "\n";
  }
}

function main(): void {
  let ids: string[] = [];
  try {
    ids = readdirSync(INPUT_DIR).sort();
  } catch {
    return;
  }
  // Solve smaller grids first (they are cheaper), each with a budget cap
  // scaled by area. A per-puzzle floor (enough for a root probing closure
  // attempt) is reserved for every later puzzle so early ones cannot
  // starve them; unused budget rolls forward.
  const puzzles: { id: string; puzzle: Puzzle; text: string }[] = [];
  for (const id of ids) {
    try {
      const text = readFileSync(join(INPUT_DIR, id, "puzzle.txt"), "utf8");
      puzzles.push({ id, puzzle: parsePuzzle(text), text });
    } catch {
      // Unreadable instance: nothing sensible to emit without dimensions.
    }
  }
  puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);
  const floors = puzzles.map((p) => Math.max(20000, 28 * p.puzzle.width * p.puzzle.height));
  let budgetLeft = TOTAL_WORK_BUDGET;
  for (let pi = 0; pi < puzzles.length; pi++) {
    const { id, puzzle, text } = puzzles[pi];
    const area = puzzle.width * puzzle.height;
    let reserve = 0;
    for (let pj = pi + 1; pj < puzzles.length; pj++) reserve += floors[pj];
    const cap = Math.max(floors[pi], Math.min(budgetLeft - reserve, Math.max(25000, 60 * area)));
    lineCache.clear();
    const solver = new Solver(puzzle, Math.max(cap, 2000));
    solver.solve(text);
    budgetLeft -= Math.max(cap, 2000) - solver.workLeft;
    const outDir = join(OUTPUT_DIR, id);
    mkdirSync(outDir, { recursive: true, mode: 0o755 });
    writeFileSync(join(outDir, "solution.txt"), solver.toText(), { mode: 0o644 });
  }
}

main();
