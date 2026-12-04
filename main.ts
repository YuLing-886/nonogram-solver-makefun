// Nonogram solver entry v2 (experimental) for make.fun bounty
// "Build the best nonogram solver, 2 December 2026".
//
// Strategy: exact line solving by DP over block placements, propagated to a
// fixed point via a work queue; depth-first search with placement-count
// branching and randomized restarts.
// Budgets are counted in line solves (work units), never wall time, so two
// runs write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  rowSum: number[]; // sum of clue blocks per row
  colSum: number[];
  rowMax: number[]; // largest block per row (0 if none)
  colMax: number[];
}

// ---------------------------------------------------------------- parsing
function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  const sum = (c: number[]): number => c.reduce((a, b) => a + b, 0);
  const max = (c: number[]): number => (c.length ? Math.max(...c) : 0);
  return {
    width: width!,
    height: height!,
    rows,
    cols,
    rowSum: rows.map(sum),
    colSum: cols.map(sum),
    rowMax: rows.map(max),
    colMax: cols.map(max),
  };
}

// ------------------------------------------------------- one line, exactly
// Scratch buffers reused across all solveLine calls (single-threaded).
const MAXL = 256;
const scrEmpty = new Int32Array(MAXL + 1);
const scrFilled = new Int32Array(MAXL + 1);
const scrFwd = new Uint8Array((MAXL + 1) * (MAXL + 1));
const scrBwd = new Uint8Array((MAXL + 1) * (MAXL + 2));
const scrCanEmpty = new Uint8Array(MAXL);
const scrFillMark = new Int32Array(MAXL + 1);

// Solve one line against its clue: every placement of the blocks consistent
// with the known cells is considered; cells that agree in all placements are
// settled. Returns false on contradiction.
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  if (k === 0) {
    for (let i = 0; i < L; i++) {
      if (line[i] === FILLED) return false;
      out[i] = EMPTY;
    }
    return true;
  }
  const emptyBefore = scrEmpty;
  const filledBefore = scrFilled;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

  // NOTE: the fwd/bwd recurrences below are the original solver's, verbatim:
  // each row sweep reads values computed earlier in the SAME row sweep.
  // The scratch buffers are reused, so boundary cells the original got for
  // free from fresh zeroed arrays are zeroed explicitly.
  const W = L + 1;
  const fwd = scrFwd;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    fwd[j * W] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1;
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = scrBwd;
  for (let j = 0; j <= k; j++) {
    bwd[j * W2 + L] = 0;
    bwd[j * W2 + L + 1] = 0;
  }
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = scrCanEmpty;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let v = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        v = 1;
        break;
      }
    }
    canEmpty[c] = v;
  }
  const fillMark = scrFillMark;
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ------------------------------------------------------------ propagation
// Queue-based line solving to a fixed point. A line with no known cells
// whose largest block fits inside the slack can settle nothing and is
// skipped for free. `work` counts actual solveLine calls.
function lineSolve(
  p: Puzzle,
  grid: Int8Array,
  budget: number,
  dirtyRows?: Uint8Array,
  dirtyCols?: Uint8Array,
): { status: 'solved' | 'stuck' | 'contradiction'; work: number } {
  const W = p.width;
  const H = p.height;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  const inQ = new Uint8Array(H + W);
  const queue = new Int32Array(H + W);
  const qcap = H + W;
  let qh = 0;
  let qt = 0;
  let qn = 0;
  const push = (code: number): void => {
    if (!inQ[code]) {
      inQ[code] = 1;
      queue[qt] = code;
      qt = (qt + 1) % qcap;
      qn++;
    }
  };
  if (dirtyRows || dirtyCols) {
    if (dirtyRows) for (let y = 0; y < H; y++) if (dirtyRows[y]) push(y);
    if (dirtyCols) for (let x = 0; x < W; x++) if (dirtyCols[x]) push(H + x);
  } else {
    for (let y = 0; y < H; y++) push(y);
    for (let x = 0; x < W; x++) push(H + x);
  }
  let work = 0;
  while (qn > 0) {
    const code = queue[qh]!;
    qh = (qh + 1) % qcap;
    qn--;
    inQ[code] = 0;
    if (code < H) {
      const y = code;
      let unknown = 0;
      let known = 0;
      for (let x = 0; x < W; x++) {
        const v = grid[y * W + x]!;
        rowBuf[x] = v;
        if (v === UNKNOWN) unknown++;
        else known++;
      }
      if (unknown === 0) continue;
      if (known === 0) {
        const slack = W - (p.rowSum[y]! + p.rows[y]!.length - 1);
        if (p.rowMax[y]! <= slack) continue;
      }
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          push(H + x);
        }
      }
    } else {
      const x = code - H;
      let unknown = 0;
      let known = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x]!;
        colBuf[y] = v;
        if (v === UNKNOWN) unknown++;
        else known++;
      }
      if (unknown === 0) continue;
      if (known === 0) {
        const slack = H - (p.colSum[x]! + p.cols[x]!.length - 1);
        if (p.colMax[x]! <= slack) continue;
      }
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          push(y);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

function lineClue(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const W = p.width;
  const H = p.height;
  for (let y = 0; y < H; y++) if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!sameClue(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

// ---------------------------------------------------------------- probing
// Try every unknown cell both ways (with propagation). A value that
// contradicts is ruled out; cells both trials agree on are settled. Repeats
// until a full pass moves nothing.
function probe(
  p: Puzzle,
  grid: Int8Array,
  budget: number,
): { status: 'solved' | 'stuck' | 'contradiction'; work: number } {
  let work = 0;
  let r = lineSolve(p, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  const W = p.width;
  const H = p.height;
  const trial = (cell: number, value: number): { grid: Int8Array; status: 'solved' | 'stuck' | 'contradiction'; work: number } => {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[((cell / W) | 0)] = 1;
    dc[cell % W] = 1;
    const t = lineSolve(p, g, budget - work, dr, dc);
    return { grid: g, status: t.status, work: t.work };
  };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(cell, FILLED);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(cell, EMPTY);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        // Both trials agree on a cell: it is forced.
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = lineSolve(p, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// ------------------------------------------------------------------ search
// Depth-first search for one solution. At each node: propagate to a fixed
// point, probe (bounded) when stuck, then branch over every placement of the
// most constrained line (fewest feasible placements) — one placement settles
// a whole line, so the tree stays shallow. `budget` counts line solves.
function placementsOf(line: Int8Array, clue: number[], cap: number): Int8Array[] {
  const L = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const place = (j: number, pos: number): void => {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j]!;
    for (let s = pos; s + len <= L; s++) {
      // Cells [pos, s) must hold no FILLED (they become EMPTY).
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break; // any later start only extends the empty run past a FILLED cell
      if (s > pos && line[s - 1] === FILLED) continue; // separator would cover a FILLED cell
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) {
        // An EMPTY inside the block: a later start may still work only if it
        // starts past this EMPTY cell; keep scanning.
        continue;
      }
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      const next = s + len;
      if (j + 1 < k) {
        // The separator cell after the block.
        if (next < L && line[next] !== FILLED) {
          cur[next] = EMPTY;
          place(j + 1, next + 1);
          cur[next] = EMPTY;
        }
      } else {
        place(j + 1, next);
      }
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (out.length >= cap) return;
    }
  };
  place(0, 0);
  return out;
}

// The line (row or column) with the fewest feasible placements, counting at
// most `cap` per line: a line with more than `cap` placements is skipped, so
// the branch list returned is always complete (never truncated).
function bestBranchLine(
  p: Puzzle,
  grid: Int8Array,
  cap: number,
): { isRow: boolean; index: number; placements: Int8Array[] } | null {
  const W = p.width;
  const H = p.height;
  let best: { isRow: boolean; index: number; placements: Int8Array[] } | null = null;
  const consider = (isRow: boolean, index: number, line: Int8Array, clue: number[]): void => {
    let unknown = 0;
    for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unknown++;
    if (unknown === 0) return;
    const pls = placementsOf(line, clue, cap + 1);
    if (pls.length < 2 || pls.length > cap) return;
    if (!best || pls.length < best.placements.length) best = { isRow, index, placements: pls };
  };
  const rowBuf = new Int8Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
    consider(true, y, rowBuf, p.rows[y]!);
    if (best && best.placements.length === 2) return best;
  }
  const colBuf = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
    consider(false, x, colBuf, p.cols[x]!);
    if (best && best.placements.length === 2) return best;
  }
  return best;
}

// The unknown cell to branch on: the first unknown cell of the line with the
// fewest unknown cells. Fallback when no line has few enough placements.
function branchCell(p: Puzzle, grid: Int8Array): number {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

function search(
  p: Puzzle,
  budget: number,
): { solution: Int8Array | null; work: number; complete: boolean } {
  let work = 0;
  let out = false;
  let solution: Int8Array | null = null;
  const W = p.width;
  const H = p.height;
  const settle = (grid: Int8Array, probeBudget: number): 'solved' | 'stuck' | 'contradiction' => {
    const r = lineSolve(p, grid, budget - work);
    work += r.work;
    if (work > budget) {
      out = true;
      return 'stuck';
    }
    if (r.status === 'stuck' && probeBudget > 0) {
      const pr = probe(p, grid, Math.min(probeBudget, budget - work));
      work += pr.work;
      if (work > budget) out = true;
      return pr.status;
    }
    return r.status;
  };
  const visit = (grid: Int8Array, depth: number): void => {
    if (out || solution) return;
    // Probe at every node with the full remaining budget, as the reference
    // search does: a capped probe cannot finish one pass over a big grid and
    // prunes almost nothing.
    const status = settle(grid, budget - work);
    if (out || status === 'contradiction') return;
    if (status === 'solved') {
      solution = grid;
      return;
    }
    const branch = bestBranchLine(p, grid, 40);
    if (!branch) {
      // No line with few placements: branch on one unknown cell instead.
      // This keeps the search complete when every line is wide open.
      const cell = branchCell(p, grid);
      if (cell < 0) return;
      for (const v of [FILLED, EMPTY] as const) {
        const g = grid.slice();
        g[cell] = v;
        visit(g, depth + 1);
        if (out || solution) return;
      }
      return;
    }
    const { isRow, index, placements } = branch;
    // Try placements most likely first: score each by how well it agrees with
    // the consensus of all placements (cells filled in most placements are
    // more likely filled in the true grid).
    const len = placements[0]!.length;
    const freq = new Float64Array(len);
    for (const pl of placements) for (let c = 0; c < len; c++) if (pl[c] === FILLED) freq[c]!++;
    for (let c = 0; c < len; c++) freq[c]! /= placements.length;
    const scored = placements.map((pl) => {
      let s = 0;
      for (let c = 0; c < len; c++) s += pl[c] === FILLED ? freq[c]! : 1 - freq[c]!;
      return { pl, s };
    });
    scored.sort((a, b) => b.s - a.s);
    for (const { pl } of scored) {
      const g = grid.slice();
      if (isRow) {
        for (let x = 0; x < W; x++) g[index * W + x] = pl[x]!;
      } else {
        for (let y = 0; y < H; y++) g[y * W + index] = pl[y]!;
      }
      visit(g, depth + 1);
      if (out || solution) return;
    }
  };
  visit(new Int8Array(p.width * p.height), 0);
  return { solution, work, complete: !out };
}

// ------------------------------------------------------------------- main
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total work budget for the whole set. The set is re-budgeted puzzle by
// puzzle: each puzzle's share is its fraction of the area still unsolved, so
// work the small puzzles do not need flows to the big ones. Tuned so the
// practice set finishes far inside 60 s (measured: see README in this folder).
const TOTAL_WORK_BUDGET = 1_100_000;

const ids = readdirSync(INPUT).sort();
const puzzles = ids.map((id) => ({ id, p: readPuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')) }));
const areas = puzzles.map(({ p }) => p.width * p.height);

let pool = TOTAL_WORK_BUDGET;
for (let i = 0; i < puzzles.length; i++) {
  const { id, p } = puzzles[i]!;
  const remainingCount = puzzles.length - i;
  const remainingArea = areas.slice(i).reduce((a, b) => a! + b!, 0)!;
  // Half area-proportional, half equal split: difficulty does not scale with
  // area alone, and a mid-size puzzle can need far more than its area share.
  const areaShare = areas[i]! / remainingArea;
  const share = (areaShare + 1 / remainingCount) / 2;
  const budget = Math.min(pool, Math.floor(pool * share));
  const t0 = Date.now();
  const { solution, work, complete } = search(p, budget);
  pool -= work;
  const grid = solution ?? new Int8Array(p.width * p.height);
  if (!solution) {
    // Unsolved within budget: fall back to plain line solving so the grid is
    // as settled as possible, unknowns left empty ('.'), still valid format.
    lineSolve(p, grid, 50_000);
  }
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), rows.join('\n') + '\n');
  console.error(
    `${id} ${p.width}x${p.height} ${solution ? 'SOLVED' : 'unsolved'} work=${work} complete=${complete} ${Date.now() - t0}ms`,
  );
}
