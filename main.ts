// Nonogram solver: exact line solving by forward/backward DP, placement
// counting and placement branching, and depth-first search with
// propagation. Deterministic: fixed iteration orders, work counted in line
// solves and search nodes, never the clock and never randomness, so two
// runs on the same set are byte-identical. Node 22, erasable TypeScript
// only, no dependencies beyond node:fs/path.
//
// Grid cells: 0 = unknown, 1 = filled, 2 = empty. '#' / '.' on output.
//
// Why placement branching: on the drawn puzzles line solving alone settles
// nothing at the start (every line still has many placements), and trying
// one cell at a time does not cascade either. So at a stuck node the
// solver counts, for the most constrained lines, how many full placements
// each line still admits; it then branches on a whole line (trying each of
// its placements, most likely first) when that count is small, and on the
// single most evenly-split cell of that line otherwise. One placement
// fixes a whole line, which makes propagation cascade.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
type Status = 'solved' | 'stuck' | 'contradiction';

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l: string): Clue => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

function lineClueOf(cells: Int8Array, start: number, step: number, n: number): Clue {
  const out: Clue = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    const c = cells[start + i * step]!;
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: Clue, b: Clue): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const W = p.width;
  const H = p.height;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClueOf(grid, y * W, 1, W), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!sameClue(lineClueOf(grid, x, W, H), p.cols[x]!)) return false;
  }
  return true;
}

// Placement cap for counting: counts saturate here, which keeps the DP in
// exact double arithmetic and is plenty to tell "few" from "very many".
const COUNT_CAP = 1e12;
// Branch on whole-line placements while a line admits at most this many.
const PLACE_LIMIT = 512;

class Solver {
  p: Puzzle;
  W: number;
  H: number;
  // Reusable scratch, sized to the largest line / clue count of this puzzle.
  fwd: Uint8Array;
  bwd: Uint8Array;
  eb: Int32Array;
  fb: Int32Array;
  diff: Int32Array;
  canEmpty: Uint8Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  // Counting scratch (separate prefix sums so counting never disturbs a
  // line solve in progress).
  cntF: Float64Array;
  cntB: Float64Array;
  eb2: Int32Array;
  fb2: Int32Array;
  fillCnt: Float64Array;
  // Deterministic work counters (the only budgets; no clock anywhere).
  work: number = 0;
  nodes: number = 0;
  workBudget: number;
  nodeBudget: number;
  aborted: boolean = false;

  constructor(p: Puzzle, workBudget: number, nodeBudget: number) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.workBudget = workBudget;
    this.nodeBudget = nodeBudget;
    const maxL = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.eb = new Int32Array(maxL + 1);
    this.fb = new Int32Array(maxL + 1);
    this.diff = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.cntF = new Float64Array((maxK + 1) * (maxL + 1));
    this.cntB = new Float64Array((maxK + 1) * (maxL + 2));
    this.eb2 = new Int32Array(maxL + 1);
    this.fb2 = new Int32Array(maxL + 1);
    this.fillCnt = new Float64Array(maxL);
  }

  // Exact line solve: writes every cell forced by `clue` given the known
  // cells of `line` into `out`; returns false when no placement fits.
  // Forward table fwd[j][i]: blocks 0..j-1 fit inside [0, i).
  // Backward table bwd[j][i]: blocks j..k-1 fit inside [i, L).
  solveLine(line: Int8Array, L: number, clue: Clue, out: Int8Array): boolean {
    const k = clue.length;
    const eb = this.eb;
    const fb = this.fb;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i]! + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const W1 = L + 1;
    const fwd = this.fwd;
    // fwd[0][i] = no filled cell in [0, i). The scratch buffer is reused
    // across lines of different lengths, so fwd[j][0] (j >= 1) must be
    // zeroed explicitly: no block fits in zero cells, and a stale 1 from
    // an earlier call would invent phantom placements.
    for (let i = 0; i <= L; i++) fwd[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) {
          ok = 1; // cell i-1 empty, first j blocks already fit before it
        } else {
          const s = i - len;
          if (s >= 0 && eb[i]! - eb[s]! === 0) {
            if (j === 1) {
              if (fwd[s] === 1) ok = 1;
            } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
              ok = 1;
            }
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const W2 = L + 2;
    const bwd = this.bwd;
    for (let j = 0; j <= k; j++) bwd[j * W2 + L] = j === k ? 1 : 0;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fb[L]! - fb[i]! === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1] === 1) {
          ok = 1; // cell i empty, blocks j.. fit after it
        } else {
          const e = i + len;
          if (e <= L && eb[e]! - eb[i]! === 0) {
            if (j === k - 1) {
              if (bwd[k * W2 + e] === 1) ok = 1;
            } else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) {
              ok = 1;
            }
          }
        }
        bwd[base + i] = ok;
      }
    }
    // Cells that may stay empty: some split point j with the first j blocks
    // before the cell and the rest after it. Known filled cells can never
    // be empty, so they are skipped here and forced filled below.
    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) canEmpty[c] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    // Cells some placement fills: mark every feasible block placement's
    // span with a difference array, then sweep it.
    const diff = this.diff;
    for (let c = 0; c <= L; c++) diff[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        if (eb[e]! - eb[s]! !== 0) continue;
        let left: boolean;
        if (j === 0) left = fwd[s] === 1;
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        let right: boolean;
        if (j === k - 1) right = bwd[k * W2 + e] === 1;
        else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        diff[s]!++;
        diff[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c]!;
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (line[c] === FILLED) {
        out[c] = FILLED;
        continue;
      }
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Line solving to a fixed point on `grid` (in place). Only lines flagged
  // in rowDirty / colDirty are processed; newly changed cells flag the
  // crossing lines. Hitting the work budget stops early with 'stuck'
  // (all deductions so far stay valid).
  propagate(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): Status {
    const W = this.W;
    const H = this.H;
    let changed = true;
    while (changed) {
      changed = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        const base = y * W;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[base + x]!;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.workBudget) {
          this.aborted = true;
          return 'stuck';
        }
        if (!this.solveLine(this.rowBuf, W, this.p.rows[y]!, this.rowOut)) {
          return 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[base + x] = this.rowOut[x]!;
            colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.workBudget) {
          this.aborted = true;
          return 'stuck';
        }
        if (!this.solveLine(this.colBuf, H, this.p.cols[x]!, this.colOut)) {
          return 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rowDirty[y] = 1;
            changed = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verifyGrid(this.p, grid) ? 'solved' : 'contradiction';
  }

  allDirty(): [Uint8Array, Uint8Array] {
    const dr = new Uint8Array(this.H).fill(1);
    const dc = new Uint8Array(this.W).fill(1);
    return [dr, dc];
  }

  seededDirty(cell: number): [Uint8Array, Uint8Array] {
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    dr[((cell / this.W) | 0)] = 1;
    dc[cell % this.W] = 1;
    return [dr, dc];
  }


  // Full probing on `grid` (in place): every unknown cell is tried both
  // ways under propagation. A value that contradicts is ruled out; cells
  // both trials agree on are set. Repeats until a full pass moves nothing.
  // Stops early (keeping valid deductions) when the probe work cap is hit.
  probe(grid: Int8Array, cap: number): Status {
    const startWork = this.work;
    const n = grid.length;
    for (;;) {
      let moved = false;
      for (let cell = 0; cell < n; cell++) {
        if (this.aborted || this.work - startWork > cap) return 'stuck';
        if (grid[cell] !== UNKNOWN) continue;
        const gF = grid.slice();
        gF[cell] = FILLED;
        const [drF, dcF] = this.seededDirty(cell);
        const stF = this.propagate(gF, drF, dcF);
        if (this.aborted) return 'stuck';
        if (stF === 'solved') {
          grid.set(gF);
          return 'solved';
        }
        const gE = grid.slice();
        gE[cell] = EMPTY;
        const [drE, dcE] = this.seededDirty(cell);
        const stE = this.propagate(gE, drE, dcE);
        if (this.aborted) return 'stuck';
        if (stE === 'solved' && stF === 'contradiction') {
          grid.set(gE);
          return 'solved';
        }
        if (stF === 'contradiction' && stE === 'contradiction') return 'contradiction';
        if (stF === 'contradiction') {
          grid.set(gE);
          moved = true;
        } else if (stE === 'contradiction') {
          grid.set(gF);
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < n; i++) {
            if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
              grid[i] = gF[i]!;
              changed = true;
            }
          }
          if (changed) {
            moved = true;
            const [dr, dc] = this.allDirty();
            const s2 = this.propagate(grid, dr, dc);
            if (s2 !== 'stuck') return s2;
            if (this.aborted) return 'stuck';
          }
        }
      }
      if (!moved) return 'stuck';
    }
  }

  // Count the placements of one line consistent with its known cells
  // (saturating at COUNT_CAP) and, per cell, how many of them fill it.
  // Returns the total; fill counts land in this.fillCnt.
  // Forward counts cf[j][i]: ways blocks 0..j-1 fit in [0, i).
  // Backward counts cb[j][i]: ways blocks j..k-1 fit in [i, L).
  countLine(line: Int8Array, L: number, clue: Clue): number {
    const k = clue.length;
    const eb = this.eb2;
    const fb = this.fb2;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i]! + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const cap = COUNT_CAP;
    const W1 = L + 1;
    const cf = this.cntF;
    for (let i = 0; i <= L; i++) cf[i] = fb[i] === 0 ? 1 : 0;
    // cf[j][0] = 0 for j >= 1 (no block fits in zero cells); the scratch
    // buffer is reused, so zero it explicitly, as in solveLine.
    for (let j = 1; j <= k; j++) cf[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? cf[base + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && eb[i]! - eb[s]! === 0) {
          if (j === 1) v += cf[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) v += cf[prev + s - 1]!;
        }
        cf[base + i] = v >= cap ? cap : v;
      }
    }
    const total = cf[k * W1 + L]!;
    const W2 = L + 2;
    const cb = this.cntB;
    for (let j = 0; j <= k; j++) cb[j * W2 + L] = j === k ? 1 : 0;
    for (let i = 0; i <= L; i++) cb[k * W2 + i] = fb[L]! - fb[i]! === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED ? cb[base + i + 1]! : 0;
        const e = i + len;
        if (e <= L && eb[e]! - eb[i]! === 0) {
          if (j === k - 1) v += cb[k * W2 + e]!;
          else if (e < L && line[e] !== FILLED) v += cb[next + e + 1]!;
        }
        cb[base + i] = v >= cap ? cap : v;
      }
    }
    // Per-cell fill counts: sum over every block placement covering it of
    // (ways left of it) x (ways right of it).
    const fill = this.fillCnt;
    for (let c = 0; c < L; c++) fill[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        if (eb[e]! - eb[s]! !== 0) continue;
        let left: number;
        if (j === 0) left = cf[s]!;
        else left = s >= 1 && line[s - 1] !== FILLED ? cf[j * W1 + s - 1]! : 0;
        if (left === 0) continue;
        let right: number;
        if (j === k - 1) right = cb[k * W2 + e]!;
        else right = e < L && line[e] !== FILLED ? cb[(j + 1) * W2 + e + 1]! : 0;
        if (right === 0) continue;
        let v = left * right;
        if (v >= cap) v = cap;
        for (let c = s; c < e; c++) {
          const nv = fill[c]! + v;
          fill[c] = nv >= cap ? cap : nv;
        }
      }
    }
    this.work += 1;
    return total;
  }

  // Every placement of one line consistent with its known cells, as full
  // line patterns (FILLED on blocks, EMPTY elsewhere), leftmost first.
  // Stops after `limit` placements. Assumes at least one placement exists.
  enumPlacements(line: Int8Array, L: number, clue: Clue, limit: number): Int8Array[] {
    const k = clue.length;
    const eb = this.eb2;
    const fb = this.fb2;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i]! + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => eb[b]! - eb[a]! === 0;
    const noFilled = (a: number, b: number): boolean => fb[b]! - fb[a]! === 0;
    const out: Int8Array[] = [];
    const cur = new Int8Array(L).fill(EMPTY);
    const rec = (j: number, pos: number, prevEnd: number): void => {
      if (out.length >= limit) return;
      if (j === k) {
        if (noFilled(prevEnd, L)) out.push(cur.slice());
        return;
      }
      const len = clue[j]!;
      for (let s = pos; s + len <= L; s++) {
        if (out.length >= limit) return;
        if (!noEmpty(s, s + len)) continue;
        if (j > 0 && line[s - 1] === FILLED) continue;
        if (!noFilled(pos, s)) continue;
        for (let c = s; c < s + len; c++) cur[c] = FILLED;
        rec(j + 1, s + len + 1, s + len);
        for (let c = s; c < s + len; c++) cur[c] = EMPTY;
      }
    };
    rec(0, 0, 0);
    return out;
  }

  // Feasible start positions of every block of one line, from the same
  // forward/backward tables solveLine uses. A start s for block j is
  // feasible when the block's span holds no known empty cell, the blocks
  // before it fit before s (with an empty separator) and the blocks after
  // it fit after its end. Returns one start list per block.
  blockStarts(line: Int8Array, L: number, clue: Clue): number[][] {
    const k = clue.length;
    const eb = this.eb;
    const fb = this.fb;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i]! + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const W1 = L + 1;
    const fwd = this.fwd;
    for (let i = 0; i <= L; i++) fwd[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && eb[i]! - eb[s]! === 0) {
            if (j === 1) { if (fwd[s] === 1) ok = 1; }
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    const W2 = L + 2;
    const bwd = this.bwd;
    for (let j = 0; j <= k; j++) bwd[j * W2 + L] = j === k ? 1 : 0;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fb[L]! - fb[i]! === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
        else {
          const e = i + len;
          if (e <= L && eb[e]! - eb[i]! === 0) {
            if (j === k - 1) { if (bwd[k * W2 + e] === 1) ok = 1; }
            else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    const out: number[][] = [];
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const starts: number[] = [];
      for (let st = 0; st + len <= L; st++) {
        const e = st + len;
        if (eb[e]! - eb[st]! !== 0) continue;
        let left: boolean;
        if (j === 0) left = fwd[st] === 1;
        else left = st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
        if (!left) continue;
        let right: boolean;
        if (j === k - 1) right = bwd[k * W2 + e] === 1;
        else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        starts.push(st);
      }
      out.push(starts);
    }
    return out;
  }

  // Gather one line of the grid into a scratch buffer. isRow picks a row
  // (index y) or a column (index x).
  gather(grid: Int8Array, isRow: boolean, idx: number, buf: Int8Array): number {
    let unknown = 0;
    if (isRow) {
      const base = idx * this.W;
      for (let x = 0; x < this.W; x++) {
        buf[x] = grid[base + x]!;
        if (buf[x] === UNKNOWN) unknown++;
      }
    } else {
      for (let y = 0; y < this.H; y++) {
        buf[y] = grid[y * this.W + idx]!;
        if (buf[y] === UNKNOWN) unknown++;
      }
    }
    return unknown;
  }

  // The most constrained line: among the rows/columns with the fewest
  // unknown cells (at most six candidates, cheapest first), the one with
  // the fewest placements. Returns {isRow, idx, total, frac} where frac is
  // the per-cell fill fraction of that line (in this.fillCnt / total).
  // The caller must use fillCnt before any other countLine call.
  pickLine(grid: Int8Array): { isRow: boolean; idx: number; total: number } {
    const cands: { isRow: boolean; idx: number; unk: number }[] = [];
    for (let y = 0; y < this.H; y++) {
      let unk = 0;
      for (let x = 0; x < this.W; x++) if (grid[y * this.W + x] === UNKNOWN) unk++;
      if (unk > 0) cands.push({ isRow: true, idx: y, unk });
    }
    for (let x = 0; x < this.W; x++) {
      let unk = 0;
      for (let y = 0; y < this.H; y++) if (grid[y * this.W + x] === UNKNOWN) unk++;
      if (unk > 0) cands.push({ isRow: false, idx: x, unk });
    }
    // Stable sort by unknown count: rows keep their order before columns.
    cands.sort((a, b) => a.unk - b.unk);
    const top = cands.slice(0, 6);
    let best = top[0]!;
    let bestTotal = Infinity;
    let bestBuf: Int8Array | null = null;
    for (const c of top) {
      const buf = c.isRow ? this.rowBuf : this.colBuf;
      this.gather(grid, c.isRow, c.idx, buf);
      const L = c.isRow ? this.W : this.H;
      const clue = c.isRow ? this.p.rows[c.idx]! : this.p.cols[c.idx]!;
      const total = this.countLine(buf, L, clue);
      if (total === 0) return { isRow: c.isRow, idx: c.idx, total: 0 };
      if (total < bestTotal) {
        bestTotal = total;
        best = c;
        bestBuf = buf;
      }
    }
    // Re-count the winner so this.fillCnt holds its per-cell fractions.
    if (bestBuf !== null) {
      const L = best.isRow ? this.W : this.H;
      const clue = best.isRow ? this.p.rows[best.idx]! : this.p.cols[best.idx]!;
      this.gather(grid, best.isRow, best.idx, bestBuf);
      this.countLine(bestBuf, L, clue);
    }
    return { isRow: best.isRow, idx: best.idx, total: bestTotal };
  }

  // Depth-first search with an explicit stack (no JS recursion: the
  // search can run thousands of decisions deep, past the call stack).
  // A frame is first visited (propagate, shallow probe, pick a branch),
  // then its branches are pushed one at a time, depth-first. A frame is
  // popped when all its branches are exhausted or contradicted.
  // Branch order: whole-line placements while a line admits few of them,
  // else one block's start position (a coherent multi-cell decision),
  // else the most evenly split cell of the most constrained line.
  dfs(rootGrid: Int8Array): Int8Array | null {
    type Frame = {
      grid: Int8Array;
      dr: Uint8Array;
      dc: Uint8Array;
      depth: number;
      entered: boolean;
      isRow: boolean;
      idx: number;
      block: number;
      blockLen: number;
      placements: Int8Array[] | null;
      starts: number[] | null;
      cell: number;
      values: number[];
      next: number;
      total: number;
    };
    const [rootDr, rootDc] = this.allDirty();
    const stack: Frame[] = [{
      grid: rootGrid, dr: rootDr, dc: rootDc, depth: 0,
      entered: false, isRow: true, idx: 0, block: -1, blockLen: 0,
      placements: null, starts: null, cell: -1, values: [], next: 0, total: 0,
    }];
    while (stack.length > 0) {
      const fr = stack[stack.length - 1]!;
      if (!fr.entered) {
        fr.entered = true;
        if (this.aborted) return null;
        if (++this.nodes > this.nodeBudget) {
          this.aborted = true;
          return null;
        }
        let st = this.propagate(fr.grid, fr.dr, fr.dc);
        if (st === 'contradiction') {
          stack.pop();
          continue;
        }
        if (st === 'solved') return fr.grid;
        if (this.aborted) return null;
        if (fr.depth <= 3) {
          st = this.probe(fr.grid, 30_000);
          if (st === 'contradiction') {
            stack.pop();
            continue;
          }
          if (st === 'solved') return fr.grid;
          if (this.aborted) return null;
        }
        const pick = this.pickLine(fr.grid);
        if (pick.total === 0) {
          stack.pop();
          continue;
        }
        const L = pick.isRow ? this.W : this.H;
        const clue = pick.isRow ? this.p.rows[pick.idx]! : this.p.cols[pick.idx]!;
        fr.isRow = pick.isRow;
        fr.idx = pick.idx;
        fr.total = pick.total;
        if (pick.total <= PLACE_LIMIT) {
          const buf = pick.isRow ? this.rowBuf : this.colBuf;
          this.gather(fr.grid, pick.isRow, pick.idx, buf);
          const placements = this.enumPlacements(buf, L, clue, PLACE_LIMIT);
          if (placements.length === 0) {
            stack.pop();
            continue;
          }
          const total = pick.total;
          const scored = placements.map((pl, i) => {
            let score = 0;
            for (let c = 0; c < L; c++) {
              const f = this.fillCnt[c]! / total;
              score += pl[c] === FILLED ? f : 1 - f;
            }
            return { pl, score, i };
          });
          scored.sort((a, b) => b.score - a.score || a.i - b.i);
          fr.placements = scored.map((o) => o.pl);
          fr.next = 0;
          continue;
        }
        // Block branching.
        const buf = pick.isRow ? this.rowBuf : this.colBuf;
        this.gather(fr.grid, pick.isRow, pick.idx, buf);
        const starts = this.blockStarts(buf, L, clue);
        let bBlock = -1;
        let bStarts: number[] = [];
        for (let j = 0; j < starts.length; j++) {
          const ss = starts[j]!;
          if (ss.length === 0) {
            bBlock = -2;
            break;
          }
          if (ss.length > 1 && (bBlock < 0 || ss.length < bStarts.length)) {
            bBlock = j;
            bStarts = ss;
          }
        }
        if (bBlock === -2) {
          stack.pop();
          continue;
        }
        if (bBlock >= 0 && bStarts.length <= 20) {
          const len = clue[bBlock]!;
          const total = pick.total;
          const scored = bStarts.map((st, i) => {
            let score = 0;
            for (let c = st; c < st + len; c++) score += this.fillCnt[c]! / total;
            if (st > 0) score += 1 - this.fillCnt[st - 1]! / total;
            if (st + len < L) score += 1 - this.fillCnt[st + len]! / total;
            return { st, score, i };
          });
          scored.sort((a, b) => b.score - a.score || a.i - b.i);
          fr.block = bBlock;
          fr.blockLen = len;
          fr.starts = scored.map((o) => o.st);
          fr.next = 0;
          continue;
        }
        // Cell branching fallback: the most evenly split unknown cell of
        // the line, likelier value first.
        let bestCell = -1;
        let bestDev = Infinity;
        let bestFrac = 0.5;
        for (let c = 0; c < L; c++) {
          if (buf[c] !== UNKNOWN) continue;
          const frac = this.fillCnt[c]! / pick.total;
          const dev = Math.abs(frac - 0.5);
          if (dev < bestDev) {
            bestDev = dev;
            bestCell = c;
            bestFrac = frac;
          }
        }
        if (bestCell < 0) {
          stack.pop();
          continue;
        }
        fr.cell = pick.isRow ? pick.idx * this.W + bestCell : bestCell * this.W + pick.idx;
        const first = bestFrac >= 0.5 ? FILLED : EMPTY;
        fr.values = [first, 3 - first];
        fr.next = 0;
        continue;
      }
      // Try the frame's next branch, or pop when exhausted.
      const branchCount = fr.placements !== null
        ? fr.placements.length
        : fr.starts !== null
          ? fr.starts.length
          : fr.values.length;
      if (fr.next >= branchCount) {
        stack.pop();
        continue;
      }
      const bi = fr.next++;
      const g = fr.grid.slice();
      const dr2 = new Uint8Array(this.H);
      const dc2 = new Uint8Array(this.W);
      if (fr.placements !== null) {
        const pl = fr.placements[bi]!;
        if (fr.isRow) {
          const base = fr.idx * this.W;
          for (let x = 0; x < this.W; x++) {
            if (g[base + x] === UNKNOWN) dc2[x] = 1;
            g[base + x] = pl[x]!;
          }
        } else {
          for (let y = 0; y < this.H; y++) {
            if (g[y * this.W + fr.idx] === UNKNOWN) dr2[y] = 1;
            g[y * this.W + fr.idx] = pl[y]!;
          }
        }
      } else if (fr.starts !== null) {
        const st = fr.starts[bi]!;
        const len = fr.blockLen;
        const mark = (cell: number): void => {
          dr2[((cell / this.W) | 0)] = 1;
          dc2[cell % this.W] = 1;
        };
        if (fr.isRow) {
          const base = fr.idx * this.W;
          for (let c = st; c < st + len; c++) { g[base + c] = FILLED; mark(base + c); }
          if (st > 0) { g[base + st - 1] = EMPTY; mark(base + st - 1); }
          if (st + len < this.W) { g[base + st + len] = EMPTY; mark(base + st + len); }
        } else {
          for (let c = st; c < st + len; c++) { g[c * this.W + fr.idx] = FILLED; mark(c * this.W + fr.idx); }
          if (st > 0) { g[(st - 1) * this.W + fr.idx] = EMPTY; mark((st - 1) * this.W + fr.idx); }
          if (st + len < this.H) { g[(st + len) * this.W + fr.idx] = EMPTY; mark((st + len) * this.W + fr.idx); }
        }
      } else {
        const v = fr.values[bi]!;
        g[fr.cell] = v;
        dr2[((fr.cell / this.W) | 0)] = 1;
        dc2[fr.cell % this.W] = 1;
      }
      stack.push({
        grid: g, dr: dr2, dc: dc2, depth: fr.depth + 1,
        entered: false, isRow: true, idx: 0, block: -1, blockLen: 0,
        placements: null, starts: null, cell: -1, values: [], next: 0, total: 0,
      });
    }
    return null;
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.W * this.H);
    const [dr, dc] = this.allDirty();
    const st = this.propagate(grid, dr, dc);
    if (st === 'solved') return { grid, solved: true };
    if (st === 'contradiction') return { grid, solved: false };
    const r = this.dfs(grid);
    if (r !== null) return { grid: r, solved: true };
    return { grid, solved: false };
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) {
      s += grid[y * p.width + x] === FILLED ? '#' : '.';
    }
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const cells = p.width * p.height;
    // Work budgets scale with puzzle size only (never the clock). Small
    // puzzles get generous headroom over what they need; big ones get a
    // strict cap, so the whole set stays well inside the 60 s wall even
    // when a big puzzle does not finish: an unfinished instance still
    // writes a format-valid partial grid instead of burning the run.
    const big = cells > 2500;
    const workBudget = big ? 100_000 : 1_500_000;
    const nodeBudget = big ? 4_000 : 60_000;
    const solver = new Solver(p, workBudget, nodeBudget);
    const { grid, solved } = solver.solve();
    let out = grid;
    if (solved && !verifyGrid(p, grid)) {
      // Never write a grid that breaks a clue when we claim a solution.
      out = new Int8Array(cells);
      const s2 = new Solver(p, workBudget, nodeBudget);
      const [dr, dc] = s2.allDirty();
      s2.propagate(out, dr, dc);
    }
    if (!solved) {
      // Partial grid (unknowns as '.') stays format-valid and answered.
      out = grid;
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, out));
  }
}

main();
