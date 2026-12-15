/**
 * The agent's mind, for the opening of the landing: a cloud of dots in the
 * shape of a brain. It is data, not decoration:
 *  - a dot is one step that a Dyna-Q agent took in the maze;
 *  - its colour is the value the agent learned for the state it reached, so the
 *    cloud runs from cold (far from the goal, or never rewarded) to blush;
 *  - a thread joins two states the agent has moved between.
 *
 * Every dot has two places: one on the brain, one on its tile in the maze.
 * Scrolling moves it from the first to the second (see MindCloud.tsx).
 */
import type { GridEnv } from '@/rl/grid';
import { makeAgent } from '@/rl/registry';
import { Rng } from '@/rl/random';
import { Trainer } from '@/rl/trainer';
import { C, light, mix, type RGB } from '@/components/lab/colors';

type V3 = [number, number, number];

/** Steps of experience, and so dots in the cloud. */
export const EXPERIENCE = 14000;
/** Points along each thread: enough for a smooth curve. */
const THREAD = 18;

/** Vertices that know both of their places. Dots are points, threads are line segments. */
export interface Cloud {
  brain: Float32Array;
  normal: Float32Array;
  tile: Float32Array;
  color: Float32Array;
  /** When it leaves the brain, 0 (first) to 1 (last). */
  delay: Float32Array;
  /** Dots: size. Threads: position along the thread, for the signal that runs on it. */
  extra: Float32Array;
}

export interface Mind {
  dots: Cloud;
  threads: Cloud;
}

const cloud = (n: number): Cloud => ({
  brain: new Float32Array(n * 3),
  normal: new Float32Array(n * 3),
  tile: new Float32Array(n * 3),
  color: new Float32Array(n * 3),
  delay: new Float32Array(n),
  extra: new Float32Array(n),
});

/** A value in [0, 1] as light: cold steel, then crimson, then blush. */
function glow(v: number): RGB {
  const cold: RGB = [128, 152, 186];
  if (v < 0.22) return light(cold, 0.8);
  if (v < 0.5) return light(mix(cold, C.flare, (v - 0.22) / 0.28), 0.85);
  return light(mix(C.flare, C.blush, (v - 0.5) / 0.5), 0.9 + 0.3 * (v - 0.5));
}

// ------------------------------------------------------------------- shape

/** How deep in a fold a point of the cortex lies: 1 at the bottom of a groove, 0 on a ridge. */
function fold([x, y, z]: V3): number {
  // A warped gyroid: its zero level draws winding, never-ending grooves.
  const a = 7.5 * x + 1.1 * Math.sin(5 * y + 1.3);
  const b = 7.5 * y + 1.1 * Math.sin(5 * z + 4.1);
  const c = 7.5 * z + 1.1 * Math.sin(5 * x + 2.2);
  const g = Math.sin(a) * Math.cos(b) + Math.sin(b) * Math.cos(c) + Math.sin(c) * Math.cos(a);
  return Math.exp(-((g / 0.4) ** 2));
}

interface Site {
  p: V3;
  n: V3;
}

function direction(rng: Rng): V3 {
  const y = 2 * rng.random() - 1;
  const a = 2 * Math.PI * rng.random();
  const r = Math.sqrt(1 - y * y);
  return [r * Math.cos(a), y, r * Math.sin(a)];
}

/** Points on a brain about two units long: x across, y up, z towards the forehead. */
function brainSites(count: number, rng: Rng): Site[] {
  const out: Site[] = [];
  while (out.length < count) {
    const part = rng.random();
    const d = direction(rng);
    if (part < 0.86) {
      // A hemisphere: an ellipsoid, flat on the inner side, with a temporal lobe.
      const side = rng.random() < 0.5 ? -1 : 1;
      const inner = d[0] * side < 0;
      // Few dots between the hemispheres: seen from the side they would pile up.
      if (inner && rng.random() < 0.6) continue;
      const p: V3 = [d[0] * (inner ? 0.1 : 0.56), d[1] * 0.66, d[2] * 0.98];
      p[0] *= 1 - 0.22 * Math.max(0, d[2]) ** 2;
      if (p[1] < 0) p[1] *= 0.55;
      const lateral = inner ? 0 : Math.abs(d[0]);
      p[1] -= 0.3 * lateral * Math.max(0, -d[1] + 0.25) * Math.exp(-(((d[2] - 0.22) / 0.42) ** 2));
      p[1] -= 0.14 * d[2] * d[2];
      p[0] += side * 0.13;
      const groove = fold(p);
      if (rng.random() < groove * 1.15) continue;
      const k = 1 - 0.06 * groove;
      out.push({ p: [p[0] * k, p[1] * k, p[2] * k], n: d });
    } else if (part < 0.97) {
      // The cerebellum, low at the back, with its fine level folds.
      const p: V3 = [d[0] * 0.46, -0.43 + d[1] * 0.2, -0.62 + d[2] * 0.3];
      if (rng.random() < Math.abs(Math.sin(p[1] * 62)) ** 3) continue;
      out.push({ p, n: d });
    } else {
      const t = rng.random();
      const r = 0.1 - 0.03 * t;
      const a = Math.atan2(d[2], d[0]);
      out.push({ p: [Math.cos(a) * r, -0.35 - 0.55 * t, -0.3 - 0.14 * t + Math.sin(a) * r], n: [Math.cos(a), 0, Math.sin(a)] });
    }
  }
  return out;
}

// -------------------------------------------------------------------- data

/** Train for EXPERIENCE steps and lay the memory out. `cell` gives a state's place in the scene. */
export function buildMind(env: GridEnv, cell: (s: number) => V3): Mind {
  const rng = new Rng(23);
  const agent = makeAgent('dyna_q', env, { alpha: 0.5, epsilon: 0.3, gamma: 0.93, planningSteps: 10 }, 9);
  const trainer = new Trainer(env, agent, 9);
  const reached: number[] = [];
  const moves = new Map<string, [number, number]>();
  for (let i = 0; i < EXPERIENCE; i++) {
    const ended = trainer.step();
    const path = ended ? trainer.lastEpisode : trainer.current;
    const to = path[path.length - 1];
    const from = path[path.length - 2];
    reached.push(to);
    if (from !== to) moves.set(`${Math.min(from, to)}-${Math.max(from, to)}`, [from, to]);
  }

  // The goal has no value of its own: it is where the reward is, so it counts as the best place.
  const V = Array.from(agent.values());
  const best = Math.max(...V) || 1;
  const value = (s: number) => (env.tile(s) === 'G' ? 1 : Math.max(0, V[s]) / best);

  // Like goes with like: the dots, sorted by value, fill the brain from the back
  // of the head to the forehead, so nearby states end up in the same region.
  const along = ({ p }: Site) => p[2] + 0.22 * Math.sin(4.1 * p[1] + 1) + 0.16 * Math.sin(6.3 * p[0] + 2.4 * p[2]);
  const sites = brainSites(reached.length, rng).sort((a, b) => along(a) - along(b));
  const order = reached.map((s) => ({ s, v: value(s) })).sort((a, b) => a.v - b.v || a.s - b.s);

  const leave = (s: number) => 1 - value(s);
  const nodes = new Map<number, Site>();
  const dots = cloud(reached.length);
  const half = new Map<number, number>();
  for (const { s } of order) half.set(s, (half.get(s) ?? 0) + 1);
  const seen = new Map<number, number>();
  order.forEach(({ s, v }, i) => {
    const site = sites[i];
    const k = (seen.get(s) ?? 0) + 1;
    seen.set(s, k);
    // One dot per state, from the middle of its region, stands for the state itself.
    const isNode = !nodes.has(s) && k >= half.get(s)! / 2;
    if (isNode) nodes.set(s, site);
    const [x, y, z] = cell(s);
    const spread = isNode ? 0 : 0.8;
    dots.brain.set(site.p, i * 3);
    dots.normal.set(site.n, i * 3);
    dots.tile.set([x + (rng.random() - 0.5) * spread, y, z + (rng.random() - 0.5) * spread], i * 3);
    dots.color.set(glow(v), i * 3);
    dots.delay[i] = leave(s);
    dots.extra[i] = isNode ? 3.4 : 0.7 + 0.8 * rng.random() ** 3;
  });

  const pairs = [...moves.values()];
  const threads = cloud(pairs.length * (THREAD - 1) * 2);
  let j = 0;
  pairs.forEach(([from, to]) => {
    const a = nodes.get(from);
    const b = nodes.get(to);
    if (!a || !b) return;
    const [ta, tb] = [cell(from), cell(to)];
    const [va, vb] = [value(from), value(to)];
    const phase = rng.random();
    const put = (t: number) => {
      // A curve that dips towards the middle of the brain, as fibres do.
      const dip = 1 - 1.5 * t * (1 - t);
      for (let c = 0; c < 3; c++) {
        threads.brain[j * 3 + c] = (a.p[c] + (b.p[c] - a.p[c]) * t) * dip;
        threads.normal[j * 3 + c] = a.n[c] + (b.n[c] - a.n[c]) * t;
        threads.tile[j * 3 + c] = ta[c] + (tb[c] - ta[c]) * t;
      }
      threads.color.set(glow(va + (vb - va) * t), j * 3);
      threads.delay[j] = leave(from) + (leave(to) - leave(from)) * t;
      // The signal runs towards the better state.
      threads.extra[j] = phase + (vb >= va ? t : 1 - t) * 0.999;
      j++;
    };
    for (let i = 0; i < THREAD - 1; i++) {
      put(i / (THREAD - 1));
      put((i + 1) / (THREAD - 1));
    }
  });
  return { dots, threads };
}
