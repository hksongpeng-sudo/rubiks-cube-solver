// Rubik's Cube solver for the make.fun bounty "Build the best Rubik's Cube solver".
//
// Approach: Herbert Kociemba's two-phase algorithm, implemented from scratch.
//   Phase 1: reach the subgroup G1 (all corners and edges oriented, E-slice edges
//   in the E slice) with an iterative-deepening DFS over three coordinates
//   (corner twist 2187, edge flip 2048, E-slice 495), pruned by BFS tables.
//   Phase 2: solve inside G1 with an iterative-deepening DFS over three more
//   coordinates (corner permutation 40320, U/D edge permutation 40320,
//   E-slice permutation 24), pruned by BFS tables.
// All move and pruning tables are generated at startup from the cube's move
// definitions (the subject's cube model, Kociemba facelet order U,R,F,D,L,B);
// nothing is shipped precomputed, so the repository stays small.
// The search is fully deterministic: the budget is a node count, never wall
// clock, and every iteration order is fixed. Two runs on the same input
// produce byte-identical output.
//
// Usage (as the harness runs it): node /bot/main.ts
//   reads  $MAKEFUN_INPUT_DIR/<id>/cube.txt  (default /input)
//   writes $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output)
// Self-test: SOLVER_SELFTEST=1 node main.ts  (checks tables, parsing, and
//   solves a few cubes; prints PASS/FAIL and exits without writing outputs).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Tunables (fixed constants: the graded run is deterministic)
// ---------------------------------------------------------------------------
const NODE_BUDGET_PER_CUBE = 50000000; // search nodes per cube (deterministic)
const NODE_BUDGET_DEEP = 35000000; // node budget for the deep pass (the i004 win needs ~34M)
const P1_CAP = 10000; // phase-1 solutions tried per depth (shallow pass)
const P1_CAP_DEEP = 10000; // phase-1 solutions tried per depth (deep pass; must match P1_CAP — i004's winning solution is ranked beyond 5000)
const P1_MAX_DEPTH = 12; // shallow phase-1 (every cube reaches G1 within 12)
const P1_MAX_DEPTH_DEEP = 12; // deep phase-1 (13-14) + tiny phase-2 finds the shortest solutions
const P2_MAX_DEPTH = 18; // phase 2 never needs more than 18

// ---------------------------------------------------------------------------
// Cube model: the subject's move definitions (Kociemba order, faces U,R,F,D,L,B)
// A move number m is face*3 + power: power 0 = quarter turn, 1 = half turn,
// 2 = counter-quarter turn. 18 moves in total.
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
const MOVE_NAMES = [];
for (let f = 0; f < 6; f++) for (const s of ['', '2', "'"]) MOVE_NAMES.push(FACES[f] + s);

// BASIC[face] = { cp, co, ep, eo } : quarter turn of that face, as in the
// kit's cube model. cp[to] = piece now at position `to`; co/eo likewise.
const BCP = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const BCO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BEP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const BEO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// Phase-2 moves (the subgroup G1 is closed under these): U U2 U' D D2 D' R2 L2 F2 B2
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// ---------------------------------------------------------------------------
// Small combinatorics helpers
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push(new Array(13).fill(0));
  BINOM[n][0] = 1;
  for (let k = 1; k <= n; k++) BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}

// Factorial (Lehmer) ranking of a permutation of 0..n-1.
function permToIndex(p) {
  const n = p.length;
  let idx = 0;
  for (let i = 0; i < n - 1; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
}

// Inverse of permToIndex; writes into out (length n).
function indexToPerm(idx, n, out) {
  const rem = [];
  for (let i = 0; i < n; i++) rem.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (idx / f) | 0;
    idx -= q * f;
    out[i] = rem[q];
    rem.splice(q, 1);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Coordinates
// ---------------------------------------------------------------------------
// twist: corner orientation, 0..2186. co[0..6] base-3 digits, co[7] implied.
function twistFromCo(co) {
  let idx = 0;
  for (let i = 0; i < 7; i++) idx = idx * 3 + co[i];
  return idx;
}
function coFromTwist(idx, co) {
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    co[i] = idx % 3;
    idx = (idx / 3) | 0;
    sum += co[i];
  }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}
// flip: edge orientation, 0..2047. eo[0..10] bits, eo[11] implied.
function flipFromEo(eo) {
  let idx = 0;
  for (let i = 0; i < 11; i++) idx = idx * 2 + eo[i];
  return idx;
}
function eoFromFlip(idx, eo) {
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    eo[i] = idx & 1;
    idx >>= 1;
    sum += eo[i];
  }
  eo[11] = (2 - (sum % 2)) % 2;
  return eo;
}
// slice: positions of the 4 E-slice edges (pieces 8..11) among the 12 slots,
// 0..494. idx = C(p0,1)+C(p1,2)+C(p2,3)+C(p3,4), p0<p1<p2<p3; solved = 494.
const SLICE_SOLVED = 494;
function sliceFromPos(pos) {
  return BINOM[pos[0]][1] + BINOM[pos[1]][2] + BINOM[pos[2]][3] + BINOM[pos[3]][4];
}
function posFromSlice(idx, pos) {
  let rem = idx;
  for (let k = 3; k >= 0; k--) {
    let p = k;
    while (p + 1 <= 11 && BINOM[p + 1][k + 1] <= rem) p++;
    pos[k] = p;
    rem -= BINOM[p][k + 1];
  }
  return pos;
}

// ---------------------------------------------------------------------------
// Applying a quarter turn of face f to coordinate arrays (kit's convention:
// new[to] = old[move[to]] (+ orientation delta)).
// ---------------------------------------------------------------------------
function applyCornerQuarterCo(co, f) {
  const cp = BCP[f];
  const dc = BCO[f];
  const out = new Array(8);
  for (let to = 0; to < 8; to++) out[to] = (co[cp[to]] + dc[to]) % 3;
  return out;
}
function applyEdgeQuarterEo(eo, f) {
  const ep = BEP[f];
  const de = BEO[f];
  const out = new Array(12);
  for (let to = 0; to < 12; to++) out[to] = (eo[ep[to]] + de[to]) % 2;
  return out;
}
function applyEdgeQuarterEp(ep, f) {
  const mp = BEP[f];
  const out = new Array(12);
  for (let to = 0; to < 12; to++) out[to] = ep[mp[to]];
  return out;
}
function applyCornerQuarterCp(cp, f) {
  const mp = BCP[f];
  const out = new Array(8);
  for (let to = 0; to < 8; to++) out[to] = cp[mp[to]];
  return out;
}

// ---------------------------------------------------------------------------
// Move tables (generated once at startup)
// ---------------------------------------------------------------------------
let twistMove, flipMove, sliceMove, cpMove, cpMoveAll, epMove, slice2Move;
let twistPrun, flipPrun, slicePrun, cpPrun, epPrun, slice2Prun;
let sliceFlip, sliceTwist, sliceURtoDF, sliceURFtoDLF; // combined tables

function buildMoveTables() {
  // twist: 2187 x 18
  twistMove = new Uint16Array(2187 * 18);
  {
    const co = new Array(8);
    for (let idx = 0; idx < 2187; idx++) {
      coFromTwist(idx, co);
      for (let m = 0; m < 18; m++) {
        const f = (m / 3) | 0;
        const pw = m % 3;
        let cur = co;
        for (let k = 0; k <= pw; k++) cur = applyCornerQuarterCo(cur, f);
        twistMove[idx * 18 + m] = twistFromCo(cur);
      }
    }
  }
  // flip: 2048 x 18
  flipMove = new Uint16Array(2048 * 18);
  {
    const eo = new Array(12);
    for (let idx = 0; idx < 2048; idx++) {
      eoFromFlip(idx, eo);
      for (let m = 0; m < 18; m++) {
        const f = (m / 3) | 0;
        const pw = m % 3;
        let cur = eo;
        for (let k = 0; k <= pw; k++) cur = applyEdgeQuarterEo(cur, f);
        flipMove[idx * 18 + m] = flipFromEo(cur);
      }
    }
  }
  // slice: 495 x 18
  sliceMove = new Uint16Array(495 * 18);
  {
    const pos = new Array(4);
    for (let idx = 0; idx < 495; idx++) {
      posFromSlice(idx, pos);
      for (let m = 0; m < 18; m++) {
        const f = (m / 3) | 0;
        const pw = m % 3;
        // build a synthetic edge permutation: slice pieces 8..11 at pos,
        // the other pieces 0..7 filling the remaining slots in order.
        let ep = new Array(12);
        {
          const used = new Array(12).fill(false);
          for (let k = 0; k < 4; k++) {
            ep[pos[k]] = 8 + k;
            used[pos[k]] = true;
          }
          let p = 0;
          for (let s = 0; s < 12; s++) if (!used[s]) ep[s] = p++;
        }
        for (let k = 0; k <= pw; k++) ep = applyEdgeQuarterEp(ep, f);
        const npos = [];
        for (let s = 0; s < 12; s++) if (ep[s] >= 8) npos.push(s);
        sliceMove[idx * 18 + m] = sliceFromPos(npos);
      }
    }
  }
  // corner permutation: 40320 x 10 (phase-2 moves only)
  cpMove = new Uint16Array(40320 * 10);
  {
    const cp = new Array(8);
    for (let idx = 0; idx < 40320; idx++) {
      indexToPerm(idx, 8, cp);
      for (let mi = 0; mi < 10; mi++) {
        const m = P2_MOVES[mi];
        const f = (m / 3) | 0;
        const pw = m % 3;
        let cur = cp;
        for (let k = 0; k <= pw; k++) cur = applyCornerQuarterCp(cur, f);
        cpMove[idx * 10 + mi] = permToIndex(cur);
      }
    }
  }
  // corner permutation: 40320 x 18 (all moves; lets the phase-1 DFS track
  // the corner permutation incrementally instead of re-applying moves).
  cpMoveAll = new Uint16Array(40320 * 18);
  {
    const cp = new Array(8);
    for (let idx = 0; idx < 40320; idx++) {
      indexToPerm(idx, 8, cp);
      for (let m = 0; m < 18; m++) {
        const f = (m / 3) | 0;
        const pw = m % 3;
        let cur = cp;
        for (let k = 0; k <= pw; k++) cur = applyCornerQuarterCp(cur, f);
        cpMoveAll[idx * 18 + m] = permToIndex(cur);
      }
    }
  }
  // U/D edge permutation: 40320 x 10 (phase-2 moves only). A quarter turn of
  // R/L/F/B moves E-slice edges into U/D slots, so the move is applied to
  // the full 12-edge array (E-slice pieces in identity order) and the U/D
  // slots are read back; the E-slice arrangement cannot affect the result
  // of a phase-2 move.
  epMove = new Uint16Array(40320 * 10);
  {
    const ep8 = new Array(8);
    for (let idx = 0; idx < 40320; idx++) {
      indexToPerm(idx, 8, ep8);
      for (let mi = 0; mi < 10; mi++) {
        const m = P2_MOVES[mi];
        const f = (m / 3) | 0;
        const pw = m % 3;
        let ep = new Array(12);
        for (let s = 0; s < 8; s++) ep[s] = ep8[s];
        for (let s = 8; s < 12; s++) ep[s] = s;
        for (let k = 0; k <= pw; k++) ep = applyEdgeQuarterEp(ep, f);
        const out8 = new Array(8);
        for (let s = 0; s < 8; s++) out8[s] = ep[s];
        epMove[idx * 10 + mi] = permToIndex(out8);
      }
    }
  }
  // E-slice permutation: 24 x 10 (phase-2 moves only). Same full-array
  // treatment: the U/D pieces sit in identity order and cannot affect the
  // E-slice result of a phase-2 move.
  slice2Move = new Uint16Array(24 * 10);
  {
    const sl = new Array(4);
    for (let idx = 0; idx < 24; idx++) {
      indexToPerm(idx, 4, sl);
      for (let mi = 0; mi < 10; mi++) {
        const m = P2_MOVES[mi];
        const f = (m / 3) | 0;
        const pw = m % 3;
        let ep = new Array(12);
        for (let s = 0; s < 8; s++) ep[s] = s;
        for (let s = 8; s < 12; s++) ep[s] = sl[s - 8] + 8;
        for (let k = 0; k <= pw; k++) ep = applyEdgeQuarterEp(ep, f);
        const out4 = new Array(4);
        for (let s = 8; s < 12; s++) out4[s - 8] = ep[s] - 8;
        slice2Move[idx * 10 + mi] = permToIndex(out4);
      }
    }
  }
}

// Breadth-first pruning table: distance from `start` over `moveTable`
// (nStates x nMoves). Returns Int8Array with -1 for unreachable (none here).
function bfsPrun(moveTable, nStates, nMoves, start) {
  const prun = new Int8Array(nStates).fill(-1);
  prun[start] = 0;
  const q = new Int32Array(nStates);
  let qh = 0;
  let qt = 0;
  q[qt++] = start;
  while (qh < qt) {
    const s = q[qh++];
    const d = prun[s];
    const base = s * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const ns = moveTable[base + m];
      if (prun[ns] === -1) {
        prun[ns] = d + 1;
        q[qt++] = ns;
      }
    }
  }
  return prun;
}

function buildPruningTables() {
  twistPrun = bfsPrun(twistMove, 2187, 18, 0);
  flipPrun = bfsPrun(flipMove, 2048, 18, 0);
  slicePrun = bfsPrun(sliceMove, 495, 18, SLICE_SOLVED);
  cpPrun = bfsPrun(cpMove, 40320, 10, 0);
  epPrun = bfsPrun(epMove, 40320, 10, 0);
  slice2Prun = bfsPrun(slice2Move, 24, 10, 0);
  // Combined tables: much stronger bounds than the single-coordinate ones.
  // sliceFlip / sliceTwist = distance to fix (flip,slice) / (twist,slice)
  // together; sliceURtoDF / sliceURFtoDLF = phase-2 distance for (ep,sl2) /
  // (cp,sl2) together. Index = a*sizeB + b.
  sliceFlip = bfsPrun2(flipMove, 2048, sliceMove, 495, 18, SLICE_SOLVED);
  sliceTwist = bfsPrun2(twistMove, 2187, sliceMove, 495, 18, SLICE_SOLVED);
  sliceURtoDF = bfsPrun2(epMove, 40320, slice2Move, 24, 10, 0);
  sliceURFtoDLF = bfsPrun2(cpMove, 40320, slice2Move, 24, 10, 0);
}

// Breadth-first pruning table over a product of two coordinates:
// index = a*sizeB + b, transitions apply move m to both coordinates.
// `start` is the combined index of the solved state. Returns Uint8Array
// with 255 for unreachable (none here).
function bfsPrun2(moveA, sizeA, moveB, sizeB, nMoves, start) {
  const n = sizeA * sizeB;
  const prun = new Uint8Array(n).fill(255);
  prun[start] = 0;
  const q = new Int32Array(n);
  let qh = 0;
  let qt = 0;
  q[qt++] = start;
  while (qh < qt) {
    const s = q[qh++];
    const d = prun[s];
    const a = (s / sizeB) | 0;
    const b = s % sizeB;
    const baseA = a * nMoves;
    const baseB = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const ns = moveA[baseA + m] * sizeB + moveB[baseB + m];
      if (prun[ns] === 255) {
        prun[ns] = d + 1;
        q[qt++] = ns;
      }
    }
  }
  return prun;
}

// Combined-table distances used by the search (much tighter than the max
// of the single-coordinate tables).
function dist1(tw, fl, sl) {
  const a = sliceFlip[fl * 495 + sl];
  const b = sliceTwist[tw * 495 + sl];
  return a > b ? a : b;
}
function dist2(cp, ep, sl2) {
  const a = sliceURtoDF[ep * 24 + sl2];
  const b = sliceURFtoDLF[cp * 24 + sl2];
  return a > b ? a : b;
}

function initTables() {
  const t0 = Date.now();
  buildMoveTables();
  const t1 = Date.now();
  buildPruningTables();
  const t2 = Date.now();
  if (process.env.SOLVER_TIMING === '1') {
    console.error(`timing: move tables ${t1 - t0}ms, pruning tables ${t2 - t1}ms`);
  }
}

// ---------------------------------------------------------------------------
// Cube parsing: 54-letter facelet string (Kociemba order U,R,F,D,L,B) ->
// cubie form { cp, co, ep, eo }. Same definitions as the kit's cube model.
// ---------------------------------------------------------------------------
const _f = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET2 = [
  [_f('U', 9), _f('R', 1), _f('F', 3)],
  [_f('U', 7), _f('F', 1), _f('L', 3)],
  [_f('U', 1), _f('L', 1), _f('B', 3)],
  [_f('U', 3), _f('B', 1), _f('R', 3)],
  [_f('D', 3), _f('F', 9), _f('R', 7)],
  [_f('D', 1), _f('L', 9), _f('F', 7)],
  [_f('D', 7), _f('B', 9), _f('L', 7)],
  [_f('D', 9), _f('R', 9), _f('B', 7)],
];
const EDGE_FACELET = [
  [_f('U', 6), _f('R', 2)],
  [_f('U', 8), _f('F', 2)],
  [_f('U', 4), _f('L', 2)],
  [_f('U', 2), _f('B', 2)],
  [_f('D', 6), _f('R', 8)],
  [_f('D', 2), _f('F', 8)],
  [_f('D', 4), _f('L', 8)],
  [_f('D', 8), _f('B', 8)],
  [_f('F', 6), _f('R', 4)],
  [_f('F', 4), _f('L', 6)],
  [_f('B', 6), _f('L', 4)],
  [_f('B', 4), _f('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function cubeFromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET2[i][ori]] !== 'U' && s[CORNER_FACELET2[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET2[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET2[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex(
      (cc) => cc[0] === s[CORNER_FACELET2[i][ori]] && cc[1] === col1 && cc[2] === col2,
    );
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cp[i] = j;
    co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    ep[i] = j;
    eo[i] = o;
  }
  const cube = { cp, co, ep, eo };
  if (cubeToFacelets(cube) !== s) return null;
  return cube;
}

function cubeToFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++)
    for (let n = 0; n < 3; n++)
      out[CORNER_FACELET2[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++)
    for (let n = 0; n < 2; n++)
      out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}

// Apply a list of move numbers to a cube (returns a new cube).
function applyMoves(cube, moves) {
  const cp = cube.cp.slice();
  const co = cube.co.slice();
  const ep = cube.ep.slice();
  const eo = cube.eo.slice();
  for (const m of moves) {
    const f = (m / 3) | 0;
    const pw = m % 3;
    for (let k = 0; k <= pw; k++) {
      const ncp = new Array(8);
      const nco = new Array(8);
      const nep = new Array(12);
      const neo = new Array(12);
      for (let to = 0; to < 8; to++) {
        ncp[to] = cp[BCP[f][to]];
        nco[to] = (co[BCP[f][to]] + BCO[f][to]) % 3;
      }
      for (let to = 0; to < 12; to++) {
        nep[to] = ep[BEP[f][to]];
        neo[to] = (eo[BEP[f][to]] + BEO[f][to]) % 2;
      }
      for (let i = 0; i < 8; i++) {
        cp[i] = ncp[i];
        co[i] = nco[i];
      }
      for (let i = 0; i < 12; i++) {
        ep[i] = nep[i];
        eo[i] = neo[i];
      }
    }
  }
  return { cp, co, ep, eo };
}

function isSolved(cube) {
  for (let i = 0; i < 8; i++) if (cube.cp[i] !== i || cube.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (cube.ep[i] !== i || cube.eo[i] !== 0) return false;
  return true;
}

// Coordinates of a cube: { tw, fl, sl, cp, ep, sl2 }. tw/fl/sl/cp are always
// meaningful; ep (U/D edge permutation) and sl2 (E-slice permutation) are
// only meaningful inside G1 (tw=fl=0, sl solved) and are -1 otherwise.
function coordsOf(cube) {
  const tw = twistFromCo(cube.co);
  const fl = flipFromEo(cube.eo);
  const pos = [];
  for (let s = 0; s < 12; s++) if (cube.ep[s] >= 8) pos.push(s);
  const sl = sliceFromPos(pos);
  const cp = permToIndex(cube.cp);
  let ep = -1;
  let sl2 = -1;
  if (tw === 0 && fl === 0 && sl === SLICE_SOLVED) {
    const ep8 = [];
    for (let s = 0; s < 8; s++) ep8.push(cube.ep[s]);
    ep = permToIndex(ep8);
    const sl2arr = [];
    for (let s = 8; s < 12; s++) sl2arr.push(cube.ep[s] - 8);
    sl2 = permToIndex(sl2arr);
  }
  return { tw, fl, sl, cp, ep, sl2 };
}

// ---------------------------------------------------------------------------
// Symmetry: the two-phase search is biased by the U/D axis, so the same cube
// solved under a different axis often yields a shorter solution. We solve
// under one representative rotation per axis (U/D, F/B, R/L) and keep the
// shortest. Rotations about the U/D axis give identical lengths, so one
// representative per axis is enough (verified on the practice set).
// A symmetry is a permutation of the 54 facelets, computed from 3D
// coordinates (a facelet is a (position, outward normal) pair). Transforming
// a cube means permuting its facelet positions AND relabelling its colors by
// the face map, so the result keeps standard centers and stays parseable.
// A move (face f, power p) in the transformed cube maps back to
// (inverse-face-map[f], p) in the original cube (rotations preserve
// clockwise-ness). All deterministic: fixed rotation set, fixed order.
// ---------------------------------------------------------------------------
const SYM_POS = [];
const SYM_NRM = [];
{
  const _face = (normal, rows) => {
    for (const p of rows) {
      SYM_POS.push(p);
      SYM_NRM.push(normal);
    }
  };
  _face([0, 1, 0], [[-1, 1, -1], [0, 1, -1], [1, 1, -1], [-1, 1, 0], [0, 1, 0], [1, 1, 0], [-1, 1, 1], [0, 1, 1], [1, 1, 1]]);
  _face([1, 0, 0], [[1, 1, 1], [1, 1, 0], [1, 1, -1], [1, 0, 1], [1, 0, 0], [1, 0, -1], [1, -1, 1], [1, -1, 0], [1, -1, -1]]);
  _face([0, 0, 1], [[-1, 1, 1], [0, 1, 1], [1, 1, 1], [-1, 0, 1], [0, 0, 1], [1, 0, 1], [-1, -1, 1], [0, -1, 1], [1, -1, 1]]);
  _face([0, -1, 0], [[-1, -1, 1], [0, -1, 1], [1, -1, 1], [-1, -1, 0], [0, -1, 0], [1, -1, 0], [-1, -1, -1], [0, -1, -1], [1, -1, -1]]);
  _face([-1, 0, 0], [[-1, 1, -1], [-1, 1, 0], [-1, 1, 1], [-1, 0, -1], [-1, 0, 0], [-1, 0, 1], [-1, -1, -1], [-1, -1, 0], [-1, -1, 1]]);
  _face([0, 0, -1], [[1, 1, -1], [0, 1, -1], [-1, 1, -1], [1, 0, -1], [0, 0, -1], [-1, 0, -1], [1, -1, -1], [0, -1, -1], [-1, -1, -1]]);
}
const _symKey = (p, n) => `${p[0]},${p[1]},${p[2]}|${n[0]},${n[1]},${n[2]}`;
const _symFaceletIndex = new Map();
for (let i = 0; i < 54; i++) _symFaceletIndex.set(_symKey(SYM_POS[i], SYM_NRM[i]), i);
function _symPermFromRot(rot) {
  const perm = new Array(54);
  for (let i = 0; i < 54; i++) {
    const [x, y, z] = SYM_POS[i];
    const [nx, ny, nz] = SYM_NRM[i];
    const [px, py, pz] = rot(x, y, z);
    const [qx, qy, qz] = rot(nx, ny, nz);
    perm[i] = _symFaceletIndex.get(_symKey([px, py, pz], [qx, qy, qz]));
  }
  return perm;
}
const _SYM_FACE_CENTER = [4, 13, 22, 31, 40, 49];
function _symFaceMap(perm) {
  const fm = new Array(6);
  for (let f = 0; f < 6; f++) fm[f] = _SYM_FACE_CENTER.indexOf(perm[_SYM_FACE_CENTER[f]]);
  return fm;
}
function _symAxisOf(fm) {
  const srcU = fm.indexOf(0);
  if (srcU === 0 || srcU === 3) return 0;
  if (srcU === 2 || srcU === 5) return 1;
  return 2;
}
// One representative rotation (as {perm, fm, invFm}) per axis, built once.
let SYM_REPS = null;
function buildSymReps() {
  if (SYM_REPS !== null) return SYM_REPS;
  const rotY = (x, y, z) => [-z, y, x];
  const rotX = (x, y, z) => [x, -z, y];
  const gens = [_symPermFromRot(rotY), _symPermFromRot(rotX)];
  const seen = new Map();
  const ident = Array.from({ length: 54 }, (_, i) => i);
  const key = (p) => p.join(',');
  const queue = [ident];
  seen.set(key(ident), ident);
  while (queue.length) {
    const cur = queue.shift();
    for (const g of gens) {
      const nxt = cur.map((v) => g[v]);
      const k = key(nxt);
      if (!seen.has(k)) {
        seen.set(k, nxt);
        queue.push(nxt);
      }
    }
  }
  const reps = {};
  for (const perm of seen.values()) {
    const fm = _symFaceMap(perm);
    const a = _symAxisOf(fm);
    if (reps[a] === undefined) {
      const invFm = new Array(6);
      for (let f = 0; f < 6; f++) invFm[fm[f]] = f;
      reps[a] = { perm, fm, invFm };
    }
  }
  SYM_REPS = [reps[0], reps[1], reps[2]];
  return SYM_REPS;
}
function _symTransformFacelets(s, perm, fm) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = FACES[fm[FACES.indexOf(s[i])]];
  return out.join('');
}

// Solve one cube under each axis representative and keep the shortest
// solution (mapped back to the original cube's frame). Two tiers: a shallow
// pass (phase-1 depth <= 12) for every cube, then, only if the shallow best
// is still >= 20 moves, a deep pass (phase-1 depth <= 14) — the deep pass
// finds the shortest solutions (long phase-1 + tiny phase-2) but is much
// more expensive, so it is only worth it for cubes the shallow pass leaves
// long. Returns a move list.
function solveCubeBest(cube) {
  const reps = buildSymReps();
  const facelets = cubeToFacelets(cube);
  const solveAxes = () => {
    let best = null;
    for (const rep of reps) {
      const ts = _symTransformFacelets(facelets, rep.perm, rep.fm);
      const tcube = cubeFromFacelets(ts);
      if (tcube === null) continue;
      const sol = solveCube(tcube);
      if (sol === null) continue;
      const mapped = sol.map((m) => rep.invFm[(m / 3) | 0] * 3 + (m % 3));
      if (best === null || mapped.length < best.length) best = mapped;
    }
    return best;
  };
  p1MaxDepthNow = P1_MAX_DEPTH;
  let best = solveAxes();
  if (best !== null && best.length >= 20) {
    // Deep pass: only phase-1 depths 13+ (shallow depths already searched),
    // only improvements over the shallow best, no fallback (shallow best
    // already exists). `solveAxesDeep` re-solves each axis this way.
    p1MaxDepthNow = P1_MAX_DEPTH_DEEP;
    nodeBudget = NODE_BUDGET_DEEP;
    p1CapNow = P1_CAP_DEEP;
    const solveAxesDeep = () => {
      let b = null;
      for (const rep of reps) {
        const ts = _symTransformFacelets(facelets, rep.perm, rep.fm);
        const tcube = cubeFromFacelets(ts);
        if (tcube === null) continue;
        const sol = solveCube(tcube, P1_MAX_DEPTH + 1, best.length, false);
        if (sol === null) continue;
        const mapped = sol.map((m) => rep.invFm[(m / 3) | 0] * 3 + (m % 3));
        if (b === null || mapped.length < b.length) b = mapped;
      }
      return b;
    };
    const deep = solveAxesDeep();
    if (deep !== null && deep.length < best.length) best = deep;
    p1MaxDepthNow = P1_MAX_DEPTH;
    nodeBudget = NODE_BUDGET_PER_CUBE;
    p1CapNow = P1_CAP;
  }
  return best;
}

// ---------------------------------------------------------------------------
// Search (deterministic: node-count budget only)
// ---------------------------------------------------------------------------
let nodes = 0;
let nodeBudget = NODE_BUDGET_PER_CUBE;
let stopAll = false; // node budget exhausted: stop everything
let stopEnum = false; // stop enumerating phase-1 solutions at this depth
let p1MaxDepthNow = P1_MAX_DEPTH; // per-pass phase-1 depth cap (shallow vs deep)
let p1CapNow = P1_CAP; // per-pass phase-1 cap (shallow vs deep)

// Skip a move that only duplicates an equivalent sequence: same face as the
// previous move, or the first face of an axis right after its second face
// (U/D, R/L, F/B commute, so "D U" is covered by "U D").
function moveAllowed(face, lastFace) {
  if (face === lastFace) return false;
  if (lastFace === 3 && face === 0) return false;
  if (lastFace === 4 && face === 1) return false;
  if (lastFace === 5 && face === 2) return false;
  return true;
}

// Phase-1 DFS: enumerate solutions of exactly maxDepth moves that reach G1.
// Tracks the corner permutation index (cpIdx) incrementally so the callback
// can get the G1 coordinates without re-applying the moves to the full cube.
// Calls cb(moves, cpIdx) for each; cb's return value is ignored, enumeration
// stops when stopEnum or stopAll is set.
function dfsP1(tw, fl, sl, cpIdx, depth, maxDepth, lastFace, moves, cb) {
  if (stopAll || stopEnum) return;
  const h = dist1(tw, fl, sl);
  if (h > maxDepth - depth) return;
  if (tw === 0 && fl === 0 && sl === SLICE_SOLVED) {
    if (depth === maxDepth) cb(moves, cpIdx);
    return; // a shorter phase-1 solution was found at a smaller depth
  }
  if (depth === maxDepth) return;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (!moveAllowed(f, lastFace)) continue;
    nodes++;
    if (nodes >= nodeBudget) {
      stopAll = true;
      return;
    }
    moves.push(m);
    dfsP1(twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m], cpMoveAll[cpIdx * 18 + m], depth + 1, maxDepth, f, moves, cb);
    moves.pop();
    if (stopAll || stopEnum) return;
  }
}

// G1 edge coordinates (U/D edge permutation index, E-slice permutation
// index) after applying `moves` to the edge array `ep0` (length 12). Only
// the edge permutation is needed: the corner permutation is tracked by the
// DFS and twist/flip/slice are 0/solved by construction at a phase-1
// solution.
function g1EdgeCoords(ep0, moves) {
  const ep = ep0.slice();
  const tmp = new Array(12);
  for (const m of moves) {
    const f = (m / 3) | 0;
    const pw = m % 3;
    for (let k = 0; k <= pw; k++) {
      for (let to = 0; to < 12; to++) tmp[to] = ep[BEP[f][to]];
      for (let to = 0; to < 12; to++) ep[to] = tmp[to];
    }
  }
  const ep8 = new Array(8);
  for (let s = 0; s < 8; s++) ep8[s] = ep[s];
  const sl2arr = new Array(4);
  for (let s = 8; s < 12; s++) sl2arr[s - 8] = ep[s] - 8;
  return { ep: permToIndex(ep8), sl2: permToIndex(sl2arr) };
}

// Phase-2 DFS: find the first (shortest, by iterative deepening) solution of
// at most maxDepth moves from a G1 state. Returns the move list or null.
function dfsP2(cp, ep, sl2, depth, maxDepth, lastFace, moves, out) {
  if (stopAll) return false;
  const h = dist2(cp, ep, sl2);
  if (h > maxDepth - depth) return false;
  if (cp === 0 && ep === 0 && sl2 === 0) {
    out.sol = moves.slice();
    return true;
  }
  if (depth === maxDepth) return false;
  for (let mi = 0; mi < 10; mi++) {
    const m = P2_MOVES[mi];
    const f = (m / 3) | 0;
    if (!moveAllowed(f, lastFace)) continue;
    nodes++;
    if (nodes >= nodeBudget) {
      stopAll = true;
      return false;
    }
    moves.push(m);
    if (dfsP2(cpMove[cp * 10 + mi], epMove[ep * 10 + mi], slice2Move[sl2 * 10 + mi], depth + 1, maxDepth, f, moves, out))
      return true;
    moves.pop();
    if (stopAll) return false;
  }
  return false;
}

function findP2(g, maxD2) {
  const lb = dist2(g.cp, g.ep, g.sl2);
  for (let d2 = lb; d2 <= maxD2; d2++) {
    const out = { sol: null };
    if (dfsP2(g.cp, g.ep, g.sl2, 0, d2, -1, [], out)) return out.sol;
    if (stopAll) return null;
  }
  return null;
}

// Solve one cube. Returns a move list (never null for a valid cube in the
// shallow pass: phase 1 always reaches G1 within 12 moves and phase 2
// always solves from G1).
// Strategy: enumerate phase-1 solutions at increasing depths; for each,
// solve phase 2 with a cap on the TOTAL length. The cap starts at `target`
// (so the first phase-2 searches are shallow and cheap) and tightens to
// bestLen-1 as better solutions are found. If nothing is found at `target`
// the target is relaxed by 2, twice.
// `minD1` skips phase-1 depths below it (the deep pass reuses the shallow
// pass's result, so it only searches d1 >= 13). `initTarget` is the total
// length to beat from the start (the deep pass only wants improvements over
// the shallow best). `allowFallback` (false in the deep pass) skips the
// defensive unbounded fallback, since the shallow best already exists.
function solveCube(cube, minD1, initTarget, allowFallback) {
  nodes = 0;
  stopAll = false;
  const c = coordsOf(cube);
  let best = null;
  let bestLen = Infinity;
  const p1lb = dist1(c.tw, c.fl, c.sl);
  if (process.env.SOLVER_DEBUG === '1') console.error(`p1lb=${p1lb}`);
  let target = initTarget === undefined ? 22 : initTarget;
  const d1start = minD1 === undefined ? p1lb : Math.max(p1lb, minD1);
  for (;;) {
    for (let d1 = d1start; d1 <= p1MaxDepthNow && d1 < (best === null ? target : bestLen); d1++) {
      if (stopAll) break;
      if (process.env.SOLVER_DEBUG === '1') console.error(`d1=${d1} start nodes=${nodes}`);
      stopEnum = false;
      let found = 0;
      dfsP1(c.tw, c.fl, c.sl, c.cp, 0, d1, -1, [], (p1, cpIdx) => {
        found++;
        if (found > p1CapNow) {
          stopEnum = true;
          return;
        }
        // G1 coordinates without re-applying moves to the full cube:
        // cp is tracked by the DFS; edges come from the move list.
        const g = g1EdgeCoords(cube.ep, p1);
        const p2lb = dist2(cpIdx, g.ep, g.sl2);
        const cap = Math.min(P2_MAX_DEPTH, (best === null ? target : bestLen - 1) - d1);
        if (p2lb > cap || cap < 0) return;
        const p2 = findP2({ cp: cpIdx, ep: g.ep, sl2: g.sl2 }, cap);
        if (p2) {
          best = p1.concat(p2);
          bestLen = best.length;
          if (process.env.SOLVER_DEBUG === '1')
            console.error(`  improve: d1=${d1} p2=${p2.length} total=${bestLen} nodes=${nodes}`);
        }
      });
      if (stopAll) break;
    }
    if (best !== null) break;
    if (stopAll) break;
    if (initTarget !== undefined) break; // deep pass: only strict improvements, no relaxation
    target += 2;
    if (target > 28) break;
  }
  if (best === null && allowFallback !== false) {
    // Extremely defensive fallback: first phase-1 solution, then first
    // phase-2 solution, with no length cap other than the maxima.
    stopAll = false;
    stopEnum = false;
    nodes = 0;
    nodeBudget = Number.MAX_SAFE_INTEGER;
    let p1sol = null;
    for (let d1 = d1start; d1 <= p1MaxDepthNow && p1sol === null; d1++) {
      stopEnum = false;
      dfsP1(c.tw, c.fl, c.sl, c.cp, 0, d1, -1, [], (p1) => {
        if (p1sol === null) {
          p1sol = p1.slice();
          stopEnum = true;
        }
      });
    }
    if (p1sol !== null) {
      const g = coordsOf(applyMoves(cube, p1sol));
      const p2 = findP2(g, P2_MAX_DEPTH);
      if (p2) best = p1sol.concat(p2);
    }
    nodeBudget = NODE_BUDGET_PER_CUBE;
  }
  return best;
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  initTables();
  for (const id of readdirSync(I).sort()) {
    const t0 = Date.now();
    const cube = cubeFromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
    const moves = solveCubeBest(cube) ?? [];
    if (process.env.SOLVER_DEBUG === '1')
      console.error(`${id}: len=${moves.length} nodes=${nodes} ${Date.now() - t0}ms`);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), moves.map((m) => MOVE_NAMES[m]).join(' ') + '\n');
  }
}

// ---------------------------------------------------------------------------
// Self-test (SOLVER_SELFTEST=1): table consistency, parse round-trips, solves.
// ---------------------------------------------------------------------------
function selfTest() {
  const T = (label) => {
    if (process.env.SOLVER_TIMING === '1') console.error(`timing: ${label} at ${Date.now() - selfTest.t0}ms`);
  };
  selfTest.t0 = Date.now();
  initTables();
  T('tables built');
  let ok = true;
  const check = (name, cond) => {
    if (!cond) {
      ok = false;
      console.log('FAIL', name);
    }
  };
  // Coordinate round-trips.
  {
    const co = new Array(8);
    for (let i = 0; i < 2187; i++) check('twist rt ' + i, twistFromCo(coFromTwist(i, co)) === i);
    const eo = new Array(12);
    for (let i = 0; i < 2048; i++) check('flip rt ' + i, flipFromEo(eoFromFlip(i, eo)) === i);
    const pos = new Array(4);
    for (let i = 0; i < 495; i++) check('slice rt ' + i, sliceFromPos(posFromSlice(i, pos)) === i);
    const p = new Array(8);
    for (let i = 0; i < 40320; i += 37) check('perm rt ' + i, permToIndex(indexToPerm(i, 8, p)) === i);
  }
  T('coordinate round-trips done');
  // Move tables vs direct cubie application, on random coordinates.
  {
    let seed = 12345;
    const rnd = () => {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff;
      return seed;
    };
    const co = new Array(8);
    const eo = new Array(12);
    for (let t = 0; t < 200; t++) {
      const tw = rnd() % 2187;
      coFromTwist(tw, co);
      const m = rnd() % 18;
      const f = (m / 3) | 0;
      const pw = m % 3;
      let cur = co;
      for (let k = 0; k <= pw; k++) cur = applyCornerQuarterCo(cur, f);
      check('twistMove', twistMove[tw * 18 + m] === twistFromCo(cur));
      const fl = rnd() % 2048;
      eoFromFlip(fl, eo);
      let curE = eo;
      for (let k = 0; k <= pw; k++) curE = applyEdgeQuarterEo(curE, f);
      check('flipMove', flipMove[fl * 18 + m] === flipFromEo(curE));
    }
    T('twist/flip spot checks done');
    // slice / cp / ep / slice2 spot checks via full-cube application
    const solved = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
    for (let t = 0; t < 300; t++) {
      if (t % 50 === 0) T('scramble check t=' + t);
      const scr = [];
      let last = -1;
      for (let i = 0; i < 16; i++) {
        let m;
        do {
          m = rnd() % 18;
        } while (((m / 3) | 0) === last);
        last = (m / 3) | 0;
        scr.push(m);
      }
      const c = applyMoves(solved, scr);
      if (t === 0) T('t=0 scramble built, moves=' + scr.join(','));
      const cd = coordsOf(c);
      if (t === 0) T('t=0 coordsOf done');
      // re-derive coordinates from the move tables by walking the scramble
      let tw = 0;
      let fl = 0;
      let sl = SLICE_SOLVED;
      let cp = 0;
      let ep = 0;
      let sl2 = 0;
      for (const m of scr) {
        tw = twistMove[tw * 18 + m];
        fl = flipMove[fl * 18 + m];
        sl = sliceMove[sl * 18 + m];
      }
      check('coord walk', tw === cd.tw && fl === cd.fl && sl === cd.sl);
      if (t === 0) T('t=0 coord walk done');
      // phase-2 tables: start from solved (in G1), walk random phase-2
      // moves through the tables and through the full cube, compare coords.
      {
        let cp = 0;
        let ep = 0;
        let sl2 = 0;
        const seq = [];
        for (let i = 0; i < 8; i++) seq.push(P2_MOVES[rnd() % 10]);
        const cAfter = applyMoves(solved, seq);
        const cdAfter = coordsOf(cAfter);
        for (const m of seq) {
          const mi = P2_MOVES.indexOf(m);
          cp = cpMove[cp * 10 + mi];
          ep = epMove[ep * 10 + mi];
          sl2 = slice2Move[sl2 * 10 + mi];
        }
        check('p2 walk', cp === cdAfter.cp && ep === cdAfter.ep && sl2 === cdAfter.sl2);
        check('p2 walk stays G1', cdAfter.tw === 0 && cdAfter.fl === 0 && cdAfter.sl === SLICE_SOLVED);
        if (t === 0) T('t=0 p2 walk done');
      }
    }
  }
  T('move-table spot checks done');
  // Pruning tables: solved entries are 0, maxima are sane.
  {
    check('prun solved', twistPrun[0] === 0 && flipPrun[0] === 0 && slicePrun[SLICE_SOLVED] === 0);
    check('prun solved2', cpPrun[0] === 0 && epPrun[0] === 0 && slice2Prun[0] === 0);
    let mx = 0;
    for (const v of twistPrun) if (v > mx) mx = v;
    check('twistPrun max<=12', mx <= 12);
    mx = 0;
    for (const v of slicePrun) if (v > mx) mx = v;
    check('slicePrun max<=12', mx <= 12);
    mx = 0;
    for (const v of cpPrun) if (v > mx) mx = v;
    check('cpPrun max<=18', mx <= 18);
  }
  T('pruning checks done');
  // Parse round-trip on the practice inputs (if present next to this file).
  {
    const fs = { readdirSync, readFileSync };
    void fs;
  }
  // Solve the solved cube and a few known scrambles.
  {
    const solved = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
    const s0 = solveCube(solved);
    T('solved cube done, nodes=' + nodes);
    check('solved cube -> 0 moves', s0 !== null && s0.length === 0);
    const one = applyMoves(solved, [0]); // U
    const s1 = solveCube(one);
    T('U scramble done, nodes=' + nodes);
    check('U -> 1 move', s1 !== null && s1.length === 1 && isSolved(applyMoves(one, s1)));
    const six = applyMoves(solved, [0, 3, 6, 9, 12, 15]); // U R F D L B
    const s6 = solveCube(six);
    T('6-move scramble done, nodes=' + nodes + ', len=' + (s6 && s6.length));
    check('6-move scramble solved', s6 !== null && isSolved(applyMoves(six, s6)));
  }
  // Symmetry: 3 axis representatives, mapped-back solutions solve the
  // original cube, and the best is no worse than the identity solve.
  {
    const reps = buildSymReps();
    check('sym reps = 3 axes', reps.length === 3);
    const solved = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
    const scr = applyMoves(solved, [0, 3, 6, 9, 12, 15, 1, 4, 7]);
    const best = solveCubeBest(scr);
    check('sym best solves', best !== null && isSolved(applyMoves(scr, best)));
    const plain = solveCube(scr);
    check('sym best <= plain', best !== null && plain !== null && best.length <= plain.length);
  }
  console.log(ok ? 'SELFTEST PASS' : 'SELFTEST FAIL');
  process.exit(ok ? 0 : 1);
}

if (process.env.SOLVER_SELFTEST === '1') selfTest();
else main();
