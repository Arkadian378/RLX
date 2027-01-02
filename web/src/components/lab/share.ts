/**
 * A whole experiment in a link: the world (also one you drew), the algorithms,
 * every parameter that is not at its default, the seed, and how many episodes
 * to train. Same link, same seed, same run.
 *
 *     /lab#a=q_learning&w=cliffwalking&alpha=0.5&vs=sarsa&seed=3&train=500
 *
 * It lives after the #, so the site stays static and nothing reaches a server.
 * Explanations can link to experiments in the same way.
 */
import { getPreset } from '@/rl/envs';
import { TILES } from '@/rl/grid';
import { CONTROL_PRESETS } from '@/rl/control';
import { controlParams, defaultParams, getAlgorithm, type AlgorithmInfo } from '@/rl/registry';
import type { ControlEngine } from './control-engine';
import type { LabEngine, WorldConfig } from './engine';
import type { ViewOptions } from './view';

export interface Shared {
  algo?: string;
  /** The agent it is compared with. */
  versus?: string;
  params: Record<string, number>;
  versusParams: Record<string, number>;
  worldId?: string;
  world?: WorldConfig;
  /** A continuous world, instead of a grid. */
  controlId?: string;
  seed: number;
  train: number;
  dim?: ViewOptions['dim'];
  layer?: ViewOptions['layer'];
}

/** The most a link can train on its own: enough for every lesson, never a frozen page. */
const MAX_TRAIN = 20_000;
const MAX_SIDE = 16;
/** A URL cannot hold # and does not like dots at the end. */
const TO_URL: Record<string, string> = { '#': 'W', '.': '-' };
const FROM_URL: Record<string, string> = { W: '#', '-': '.' };

const short = (v: number) => String(Number(v.toPrecision(6)));

export function encode(s: Shared): string {
  const q = new URLSearchParams();
  const params = (id: string | undefined, values: Record<string, number>, prefix: string) => {
    const info = id && getAlgorithm(id);
    if (!info) return;
    const defaults = s.controlId ? controlParams(info, s.controlId) : defaultParams(info);
    for (const [k, v] of Object.entries(values)) if (short(v) !== short(defaults[k])) q.set(prefix + k, short(v));
  };
  if (s.algo) q.set('a', s.algo);
  if (s.world) {
    q.set('map', s.world.layout.map((row) => [...row].map((t) => TO_URL[t] ?? t).join('')).join('_'));
    const { step, goal, hole, cliff } = s.world.rewards;
    q.set('r', [step, goal, hole, cliff].map(short).join('_'));
    q.set('slip', short(s.world.slip));
    q.set('limit', String(s.world.maxSteps));
    if (s.world.chase) q.set('chase', '1');
  } else if (s.controlId ?? s.worldId) q.set('w', (s.controlId ?? s.worldId)!);
  params(s.algo, s.params, '');
  if (s.versus) q.set('vs', s.versus);
  params(s.versus, s.versusParams, 'vs.');
  if (s.seed) q.set('seed', String(s.seed));
  if (s.train) q.set('train', String(Math.min(MAX_TRAIN, s.train)));
  if (s.dim === '2d') q.set('view', '2d');
  if (s.layer && s.layer !== 'values') q.set('show', s.layer);
  return q.toString();
}

/** Read a link. Anything unknown or out of range is dropped: links are typed by people too. */
export function decode(hash: string): Shared | null {
  // What has no = is the name of a place on the page, such as a footnote: not an experiment.
  if (!hash.includes('=')) return null;
  const q = new URLSearchParams(hash.replace(/^#/, ''));
  /** Only who can live in a lab with an engine: not the bandits, nor the lessons with a lab of their own. */
  const known = (id: string | null) => {
    const info = id ? getAlgorithm(id) : undefined;
    return info && (info.make || info.makeTeam || info.control) ? info.id : undefined;
  };
  const whole = (key: string, max: number) => {
    const n = Math.floor(Number(q.get(key)));
    return Number.isFinite(n) ? Math.max(0, Math.min(max, n)) : 0;
  };
  const w = q.get('w');
  const show = q.get('show');
  const world = worldIn(q);
  return {
    algo: known(q.get('a')),
    versus: known(q.get('vs')),
    // Which algorithm they belong to is only known once the lab has chosen it: see `paramsFor`.
    params: numbers(q, ''),
    versusParams: numbers(q, 'vs.'),
    worldId: !world && w && getPreset(w) ? w : undefined,
    controlId: CONTROL_PRESETS.find((p) => p.id === w)?.id,
    world,
    seed: whole('seed', 1e9),
    train: whole('train', MAX_TRAIN),
    dim: q.get('view') === '2d' ? '2d' : undefined,
    layer: show === 'q' || show === 'plain' || show === 'trace' ? show : undefined,
  };
}

function numbers(q: URLSearchParams, prefix: string): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [k, v] of q) {
    const key = prefix ? (k.startsWith(prefix) ? k.slice(prefix.length) : '') : k.includes('.') ? '' : k;
    if (key && v !== '' && Number.isFinite(Number(v))) out[key] = Number(v);
  }
  return out;
}

/** The parameters of a link that this algorithm has, inside the range of their sliders. */
export function paramsFor(info: AlgorithmInfo, values: Record<string, number>): Record<string, number> {
  return Object.fromEntries(info.params.filter((p) => p.key in values).map((p) => [p.key, Math.max(p.min, Math.min(p.max, values[p.key]))]));
}

function worldIn(q: URLSearchParams): WorldConfig | undefined {
  const rows = q.get('map')?.split('_').map((row) => [...row].map((t) => FROM_URL[t] ?? t).join(''));
  if (!rows) return undefined;
  const cols = rows[0].length;
  const tiles = rows.join('');
  const fits = rows.length >= 2 && rows.length <= MAX_SIDE && cols >= 2 && cols <= MAX_SIDE && rows.every((r) => r.length === cols);
  if (!fits || ![...tiles].every((t) => (TILES as readonly string[]).includes(t)) || !tiles.includes('S')) return undefined;
  const r = (q.get('r') ?? '').split('_').map(Number);
  const [step, goal, hole, cliff] = [0, 1, 0, -100].map((d, i) => (Number.isFinite(r[i]) && q.has('r') ? r[i] : d));
  const slip = Number(q.get('slip') ?? 0);
  const limit = Math.floor(Number(q.get('limit') ?? 200));
  return {
    layout: rows,
    rewards: { step, goal, hole, cliff },
    slip: slip >= 0 && slip <= 1 ? slip : 0,
    maxSteps: limit >= 1 ? Math.min(5000, limit) : 200,
    ...(q.get('chase') === '1' && { chase: true }),
  };
}

/** What a link to the lab as it is now has to say. */
export function snapshot(engine: LabEngine | ControlEngine, view?: ViewOptions): Shared {
  const { main } = engine;
  const rival = engine.panes.length === 2 ? engine.panes[0] : null;
  const grid = 'world' in engine ? engine : null;
  return {
    algo: main.info.id,
    versus: rival?.info.id,
    params: main.params,
    versusParams: rival?.params ?? {},
    worldId: grid?.worldId,
    world: grid?.worldId === 'custom' ? grid.world : undefined,
    controlId: grid ? undefined : engine.worldId,
    seed: engine.seed,
    train: main.trainer.count,
    dim: view?.dim,
    layer: view?.layer,
  };
}
