/**
 * The landing story, computed for real in the browser with the same code as
 * the lab: nothing in it is an animation made by hand.
 *
 * Scroll position is measured in viewport heights (u). Every beat of the
 * story, every camera move and every text block is placed on that one axis.
 */
import { GridEnv } from '@/rl/grid';
import { makeEnv } from '@/rl/envs';
import { makeAgent } from '@/rl/registry';
import { Trainer, rollout } from '@/rl/trainer';
import { Rng } from '@/rl/random';
import { ValueIteration } from '@/rl/algorithms/dp';
import { buildMind, type Mind } from './mind';

// ------------------------------------------------------------------ helpers
export const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
/** Where u is between a and b, as 0..1. */
export const remap = (u: number, a: number, b: number) => clamp01((u - a) / (b - a));
export const smooth = (x: number) => x * x * (3 - 2 * x);
/** Like smooth, but it also starts and stops with no jolt in speed. */
export const smoother = (x: number) => x * x * x * (x * (6 * x - 15) + 10);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

// ----------------------------------------------------------------- timeline
/** Length of the story, in viewport heights of scrolling. */
export const LENGTH = 13;

export const T = {
  /** The mind comes apart and lands on the maze, then fades into the tiles. */
  unfold: [0.06, 1.05],
  forget: [1.0, 1.5],
  wander: [0.95, 2.3],
  wanderFade: [2.4, 2.8],
  sweeps: [2.6, 4.7],
  arrows: [4.95, 5.4],
  path: [5.35, 6.1],
  qPath: [7.55, 8.35],
  sarsaPath: [8.25, 9.05],
  crowd: [10.3, 11.6],
  open: [11.8, 12.8],
} as const satisfies Record<string, readonly [number, number]>;

/** Where each world sits in the scene. */
export const WORLD = {
  maze: [0, 0, 0],
  cliff: [3, 0, -26],
  lake: [-5, 0, -50],
} as const satisfies Record<string, readonly [number, number, number]>;

export interface Shot {
  u: number;
  focus: readonly [number, number, number];
  /** Degrees around the vertical axis, 0 = looking north. */
  yaw: number;
  /** Degrees above the ground. */
  pitch: number;
  dist: number;
}

const [mx, , mz] = WORLD.maze;
const [cx, , cz] = WORLD.cliff;
const [lx, , lz] = WORLD.lake;

/** The camera path: one continuous curve through these shots. */
export const SHOTS: Shot[] = [
  { u: 0, focus: [mx, 4.5, mz], yaw: 0, pitch: 7, dist: 19 },
  { u: 1.0, focus: [mx, 0, mz], yaw: -18, pitch: 50, dist: 17 },
  { u: 2.4, focus: [mx, 0, mz], yaw: 12, pitch: 46, dist: 15.5 },
  { u: 3.8, focus: [mx, 0.4, mz], yaw: 32, pitch: 36, dist: 15 },
  { u: 5.0, focus: [mx, 0.4, mz], yaw: 18, pitch: 50, dist: 15 },
  { u: 6.3, focus: [mx + 1, 0.4, mz], yaw: -12, pitch: 34, dist: 13 },
  { u: 7.1, focus: [cx, 0, cz], yaw: 0, pitch: 54, dist: 15 },
  { u: 9.1, focus: [cx, 0, cz], yaw: -24, pitch: 42, dist: 14 },
  { u: 10.0, focus: [lx, 0, lz], yaw: 16, pitch: 56, dist: 15 },
  { u: 11.7, focus: [lx, 0, lz], yaw: -16, pitch: 46, dist: 14 },
  { u: 13, focus: [-1, 0, -25], yaw: 32, pitch: 40, dist: 76 },
];

/*
 * The camera runs on a monotone cubic (PCHIP) through the shots, one curve per
 * channel. Easing each segment on its own would bring the camera to a halt at
 * every shot; this keeps it moving through them, slowing only where a channel
 * turns around, and never overshoots a shot. It starts and ends at rest.
 */
const channels = (s: Shot) => [s.focus[0], s.focus[1], s.focus[2], s.yaw, s.pitch, s.dist];
const KNOTS = SHOTS.map((s) => s.u);
const VALUES = SHOTS.map(channels);
const SLOPES = VALUES.map(() => [0, 0, 0, 0, 0, 0]);
for (let ch = 0; ch < 6; ch++) {
  for (let i = 1; i < SHOTS.length - 1; i++) {
    const h0 = KNOTS[i] - KNOTS[i - 1];
    const h1 = KNOTS[i + 1] - KNOTS[i];
    const d0 = (VALUES[i][ch] - VALUES[i - 1][ch]) / h0;
    const d1 = (VALUES[i + 1][ch] - VALUES[i][ch]) / h1;
    if (d0 * d1 <= 0) continue;
    const w0 = 2 * h1 + h0;
    const w1 = h1 + 2 * h0;
    SLOPES[i][ch] = (w0 + w1) / (w0 / d0 + w1 / d1);
  }
}

/** The camera at scroll position u. With reduced motion it cuts instead of gliding. */
export function shotAt(u: number, reduced: boolean): Shot {
  let i = 0;
  while (i < SHOTS.length - 2 && u >= SHOTS[i + 1].u) i++;
  const a = SHOTS[i];
  const b = SHOTS[i + 1];
  if (reduced) return u >= b.u ? b : a;
  const h = b.u - a.u;
  const t = remap(u, a.u, b.u);
  const t2 = t * t;
  const t3 = t2 * t;
  const c = VALUES[i].map(
    (y0, ch) =>
      (2 * t3 - 3 * t2 + 1) * y0 +
      (t3 - 2 * t2 + t) * h * SLOPES[i][ch] +
      (-2 * t3 + 3 * t2) * VALUES[i + 1][ch] +
      (t3 - t2) * h * SLOPES[i + 1][ch],
  );
  return { u, focus: [c[0], c[1], c[2]], yaw: c[3], pitch: c[4], dist: c[5] };
}

// --------------------------------------------------------------------- data
const MAZE = [
  'S...#.......',
  '.##.#.####..',
  '.#....#..#..',
  '.#.####.##.#',
  '.#......#...',
  '.####.###.#.',
  '......#...#G',
];

export type Fate = 'goal' | 'hole' | 'time';

export interface Story {
  mind: Mind;
  maze: {
    env: GridEnv;
    /** V after 0, 1, 2, ... sweeps of Value Iteration, until it stops changing. */
    sweeps: Float64Array[];
    pi: Float64Array[];
    /** The greedy path once V has converged. */
    path: number[];
    /** A random walk from the start: what an agent does before it knows anything. */
    wander: number[];
  };
  cliff: {
    env: GridEnv;
    q: { path: number[]; ret: number };
    sarsa: { path: number[]; ret: number };
  };
  lake: {
    env: GridEnv;
    V: Float64Array;
    /** One trajectory per agent, all following the same greedy policy. */
    runs: { states: number[]; fate: Fate }[];
    steps: number;
  };
}

export function buildStory(): Story {
  // The maze: the reward is 1 at the goal, discounted by 0.93 per step.
  const maze = new GridEnv({ layout: MAZE, rewards: { step: 0, goal: 1 }, maxSteps: 200, name: 'Maze' }, 1);
  const vi = new ValueIteration(maze, { gamma: 0.93 }, 1);
  const sweeps = [Float64Array.from(vi.V)];
  for (let k = 0; k < 200; k++) {
    const delta = vi.planStep();
    sweeps.push(Float64Array.from(vi.V));
    if (delta < 1e-9) break;
  }
  const path = rollout(maze.clone(2), vi, true).states;

  // The mind: the same maze, with enough time to find the goal by chance the first time.
  const { rows, cols } = maze;
  const mind = buildMind(new GridEnv({ layout: MAZE, rewards: { step: 0, goal: 1 }, maxSteps: 5000, name: 'Maze' }, 4), (s) => {
    const [r, c] = maze.toCell(s);
    return [WORLD.maze[0] + c - (cols - 1) / 2, 0.2, WORLD.maze[2] + r - (rows - 1) / 2];
  });

  const rng = new Rng(11);
  const walker = maze.clone(3);
  const wander = [walker.reset()];
  for (let i = 0; i < 90; i++) {
    const res = walker.step(rng.int(4));
    wander.push(res.state);
    if (res.terminated) break;
  }

  // The cliff: Sutton & Barto Example 6.6, both learners with the same settings.
  const learn = (id: string) => {
    const env = makeEnv('cliffwalking', 5);
    const agent = makeAgent(id, env, { alpha: 0.5, epsilon: 0.1, gamma: 1 }, 5);
    new Trainer(env, agent, 5).runEpisodes(500);
    const run = rollout(makeEnv('cliffwalking', 6), agent, true);
    return { path: run.states, ret: run.ret };
  };

  // The lake: slippery, so the same plan sends a hundred agents a hundred ways.
  // A patient plan (gamma close to 1, 200 steps) takes the long way round the holes.
  const lake = makeEnv('frozenlake8', 7);
  const patient = new GridEnv({ ...lakeConfig(lake), maxSteps: 200 }, 7);
  const plan = new ValueIteration(patient, { gamma: 0.999 }, 7);
  for (let k = 0; k < 10000 && plan.planStep() > 1e-8; k++);
  const runs = Array.from({ length: 100 }, (_, i) => {
    const run = rollout(patient.clone(1000 + i), plan, true);
    const last = run.states[run.states.length - 1];
    const fate: Fate = !run.terminated ? 'time' : patient.tile(last) === 'G' ? 'goal' : 'hole';
    return { states: run.states, fate };
  });

  return {
    mind,
    maze: { env: maze, sweeps, pi: vi.pi, path, wander },
    cliff: { env: makeEnv('cliffwalking'), q: learn('q_learning'), sarsa: learn('sarsa') },
    lake: { env: patient, V: plan.V, runs, steps: Math.max(...runs.map((r) => r.states.length)) },
  };
}

function lakeConfig(env: GridEnv) {
  const { layout, rewards, slip, name } = env;
  return { layout, rewards, slip, name };
}

/** How far the crowd has walked at u, in steps. */
export const crowdTime = (u: number, story: Story) => remap(u, ...T.crowd) * (story.lake.steps - 1);

export function crowdCounts(story: Story, t: number) {
  let goal = 0;
  let hole = 0;
  let walking = 0;
  let stopped = 0;
  for (const r of story.lake.runs) {
    if (t < r.states.length - 1) walking++;
    else if (r.fate === 'goal') goal++;
    else if (r.fate === 'hole') hole++;
    else stopped++;
  }
  return { goal, hole, walking, stopped };
}

/** The sweep shown at u, as a fraction (scrolling interpolates between sweeps). */
export const sweepAt = (u: number, story: Story) => remap(u, ...T.sweeps) * (story.maze.sweeps.length - 1);
