// Rubik's Cube solver entry for rubiks-cube-solver-01 (make.fun).
//
// Strategy: Kociemba's two-phase algorithm (the kit's cubejs-derived engine in twophase.mjs /
// cube.mjs, MIT — see NOTICE) is run as an *optimizing* search, not at its first solution, and
// the search is repeated over many views of the same cube: all 24 whole-cube rotations and the
// inverse cube (48 configurations). A rotation changes which pair of faces the two-phase
// decomposition treats as its axis, and the inverse gives a genuinely different decomposition,
// so the best solution over all views is usually several moves shorter than any single view's
// first solution. Every search is bounded by a deterministic node count (never the clock), and
// later searches only accept solutions strictly shorter than the best found so far, so the two
// grading executions produce byte-identical output.
//
// Budget per cube (search nodes; the plain engine counts ~19M nodes/sec on one core, the
// ordered engine ~2M/sec but reaches short decompositions in far fewer nodes):
//   - one first-solution run in the identity view (the guaranteed fallback answer),
//   - a 200k-node scan of all 48 views,
//   - a 6M-node deepening of the four most promising views,
//   - a 1.5M-node ordered-search polish of every view the scan solved.
// Total is roughly 38M nodes per cube — a few seconds of the 60 s wall.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, moveName } from './cube.mjs';
import { initTables, solve } from './twophase.mjs';
import { initTables as initTablesOrd, solve as solveOrd } from './twophase-ord.mjs';

// ---------------------------------------------------------------- whole-cube rotations
// Facelet index = face * 9 + row * 3 + col, faces in the order U, R, F, D, L, B, each face read
// row by row as seen from outside (the net in cube.mjs's header). Each facelet gets a 3D
// position and an outward normal (x: R+, y: U+, z: F+); a whole-cube rotation is a signed
// permutation matrix of determinant +1 acting on both.

function faceletCoord(idx) {
  const face = (idx / 9) | 0;
  const r = ((idx % 9) / 3) | 0;
  const c = idx % 3;
  switch (face) {
    case 0: return { p: [c - 1, 1, r - 1], n: [0, 1, 0] }; // U: x = c-1, z = r-1
    case 3: return { p: [c - 1, -1, 1 - r], n: [0, -1, 0] }; // D: x = c-1, z = 1-r
    case 2: return { p: [c - 1, 1 - r, 1], n: [0, 0, 1] }; // F
    case 5: return { p: [1 - c, 1 - r, -1], n: [0, 0, -1] }; // B: x = 1-c
    case 1: return { p: [1, 1 - r, 1 - c], n: [1, 0, 0] }; // R: z = 1-c
    default: return { p: [-1, 1 - r, c - 1], n: [-1, 0, 0] }; // L: z = c-1
  }
}

const FACE_NAMES = 'URFDLB';

function buildRotations() {
  const coordToIdx = new Map();
  for (let i = 0; i < 54; i++) {
    const { p, n } = faceletCoord(i);
    coordToIdx.set(p.join(',') + '|' + n.join(','), i);
  }
  const det3 = (m) =>
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
    m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const apply = (m, v) => [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
  const perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
  const out = [];
  for (const pm of perms) {
    for (let s = 0; s < 8; s++) {
      const signs = [(s & 1) ? -1 : 1, (s & 2) ? -1 : 1, (s & 4) ? -1 : 1];
      const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      for (let row = 0; row < 3; row++) m[row][pm[row]] = signs[row];
      if (det3(m) !== 1) continue;
      // Scatter: source facelet j lands on the slot its rotated coordinates name.
      const gather = new Array(54);
      const centerMap = new Array(6); // centerMap[f] = face the centre of face f moves to
      for (let j = 0; j < 54; j++) {
        const { p, n } = faceletCoord(j);
        const d = coordToIdx.get(apply(m, p).join(',') + '|' + apply(m, n).join(','));
        gather[d] = j;
        if (j % 9 === 4) centerMap[(j / 9) | 0] = (d / 9) | 0;
      }
      // A sticker naming face f is relabelled to the face f's centre moved to, so the rotated
      // string again has its centres in place. A move of face g in the rotated frame is a move
      // of face invFace[g] in the original frame (same power: rotations preserve orientation).
      const relabel = new Array(6);
      const invFace = new Array(6);
      for (let f = 0; f < 6; f++) {
        relabel[f] = FACE_NAMES[centerMap[f]];
        invFace[centerMap[f]] = f;
      }
      out.push({ gather, relabel, invFace });
    }
  }
  return out;
}

function applyRotation(facelets, rot) {
  let out = '';
  for (let i = 0; i < 54; i++) out += rot.relabel[FACE_NAMES.indexOf(facelets[rot.gather[i]])];
  return out;
}

// ---------------------------------------------------------------- the inverse cube
// Solving the inverse cube and inverting the solution (reverse order, swap quarter-turn
// powers 0 <-> 2) solves the original cube, with a different two-phase decomposition.

function invCube(c) {
  const n = new Cube();
  for (let i = 0; i < 8; i++) {
    n.cp[c.cp[i]] = i;
    n.co[c.cp[i]] = (3 - c.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    n.ep[c.ep[i]] = i;
    n.eo[c.ep[i]] = c.eo[i];
  }
  return n;
}

const INV_POWER = [2, 1, 0];
function invMoves(moves) {
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    out[i] = ((m / 3) | 0) * 3 + INV_POWER[m % 3];
  }
  return out;
}

// ---------------------------------------------------------------- the per-cube search

const SCAN_NODES = 200000; // per view, first pass over all 48 views
const DEEP_NODES = 6000000; // per view, second pass over the best four views
const DEEP_VIEWS = 4;
const POLISH_NODES = 1500000; // per view, ordered-search polish over every view the scan solved
const PAR_FLOOR = 14; // the smallest par in this competition (scrambles are 16-18, par = L-2)

function solveCube(facelets) {
  const cube = Cube.fromFacelets(facelets);
  if (cube === null) return [];
  // Guaranteed fallback: the house baseline's own setting (first solution of at most 22).
  const first = solve(cube, { maxLength: 22, first: true });
  let best = first.moves ?? [];
  if (best.length <= PAR_FLOOR) return best;

  // The 48 views: each rotation, plain and inverted. mapBack translates a view's solution
  // into moves on the original cube.
  const rotations = buildRotations();
  const views = [];
  for (const rot of rotations) {
    const rc = Cube.fromFacelets(applyRotation(facelets, rot));
    if (rc === null) continue;
    const unrotate = (moves) => moves.map((m) => rot.invFace[(m / 3) | 0] * 3 + (m % 3));
    views.push({ cube: rc, mapBack: unrotate });
    views.push({ cube: invCube(rc), mapBack: (moves) => unrotate(invMoves(moves)) });
  }

  // First pass: a short optimizing scan of every view.
  const scanned = [];
  for (const view of views) {
    if (best.length <= PAR_FLOOR) break;
    const r = solve(view.cube, { maxLength: best.length - 1, nodes: SCAN_NODES });
    if (r.moves) {
      scanned.push({ view, length: r.moves.length });
      if (r.moves.length < best.length) best = view.mapBack(r.moves);
    }
  }

  // Second pass: deepen the most promising views.
  scanned.sort((a, b) => a.length - b.length);
  for (const { view } of scanned.slice(0, DEEP_VIEWS)) {
    if (best.length <= PAR_FLOOR) break;
    const r = solve(view.cube, { maxLength: best.length - 1, nodes: DEEP_NODES });
    if (r.moves && r.moves.length < best.length) best = view.mapBack(r.moves);
  }

  // Third pass: polish every view that produced a scan solution with the heuristic-ordered
  // search, which reaches short decompositions in far fewer nodes on promising views.
  for (const { view } of scanned) {
    if (best.length <= PAR_FLOOR) break;
    const r = solveOrd(view.cube, { maxLength: best.length - 1, nodes: POLISH_NODES });
    if (r.moves && r.moves.length < best.length) best = view.mapBack(r.moves);
  }
  return best;
}

// ---------------------------------------------------------------- driver

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
initTables();
initTablesOrd();
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const moves = solveCube(facelets);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
