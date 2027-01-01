/**
 * The engine of the continuous lab: carts, cars and rockets instead of a board.
 *
 * Training usually runs far faster than the world, so what you see while it
 * learns is a rehearsal: the policy of this very moment, played in real time.
 * Slowed down, you see the training itself.
 */
import type { NetworkInfo, Params } from '@/rl/agent';
import { ControlTrainer, between, makeControl, type ControlEnv, type Keys } from '@/rl/control';
import type { Input } from '@/rl/nn';
import { controlParams, getAlgorithm, livesIn, makeControlAgent, type AlgorithmInfo } from '@/rl/registry';
import { C, accentOf, type RGB } from './colors';
import { Film } from './film';
import type { Insight, Memories, WorldMap } from './insight';
import { Player, type Mission } from './player';
import { paramsFor, type Shared } from './share';

/** Side of the value landscape, in points. */
export const SIDE = 36;
/** Rows of it computed in one frame: a network takes a while to answer a thousand questions. */
const ROWS = 6;
export const CROWD = 20;
/** Seconds between the end of a rehearsal and the next one. */
const BREATH = 0.7;
const THINK_MS = 260;

export interface ControlFrame {
  count: number;
  land: Float32Array;
  /** The episode that had just ended. */
  episode: Float64Array[];
  weights: Float32Array[];
}

export interface ControlPane {
  info: AlgorithmInfo;
  params: Params;
  trainer: ControlTrainer;
  film: Film<ControlFrame>;
  /** V over the two dimensions that matter most, row by row. */
  land: Float32Array;
  row: number;
}

/** Somebody acting in a copy of the world, at the pace of a clock. */
interface Actor {
  env: ControlEnv;
  prev: Float64Array;
  state: Float64Array;
  /** Where the clock is between the two. */
  part: number;
  /** Null before the first move. */
  action: number | null;
  ret: number;
  over: 'well' | 'badly' | 'time' | null;
  /** Seconds since it was over. */
  rest: number;
  color: RGB;
  act: (state: Float64Array, env: ControlEnv) => number;
}

/** What the scene draws: one per lane. */
export interface Body {
  state: Float64Array;
  action: number;
  color: RGB;
  over: Actor['over'];
}

type Show = { kind: 'watch' | 'crowd'; actors: Actor[] };

export class ControlEngine extends Player<ControlPane> implements Insight {
  worldId: string;
  /** Used for its description only: names, ranges, encoding. */
  env: ControlEnv;
  stage: Show | null = null;
  /** The visitor against the clock, or against the agent. */
  play: { you: Actor; rival: Actor | null; verdict: 'you' | 'agent' | 'draw' | null } | null = null;
  tally = { you: 0, agent: 0, draw: 0 };
  readonly keys: Keys = { left: false, right: false, up: false };
  private rehearsals: Actor[] = [];
  private replayClock = 0;

  constructor(worldId: string, algoIds: string[], seed = 0, mission: Mission | null = null) {
    super();
    this.mission = mission;
    this.speed = 4; // episodes are hundreds of steps long
    this.worldId = worldId;
    this.env = makeControl(worldId);
    this.seed = seed;
    for (const id of algoIds) this.panes.push(this.makePane(id));
  }

  // ------------------------------------------------------------ building
  private makePane(algoId: string, params?: Params): ControlPane {
    const info = getAlgorithm(algoId)!;
    const env = makeControl(this.worldId, this.seed, info.control?.continuous);
    const p = { ...controlParams(info, this.worldId), ...params };
    const agent = makeControlAgent(algoId, env, p, this.seed);
    const trainer = new ControlTrainer(env, agent);
    const pane: ControlPane = { info, params: p, trainer, film: new Film(), land: new Float32Array(SIDE * SIDE), row: 0 };
    trainer.onEpisode = () =>
      pane.film.record(trainer.count, () => {
        this.survey(pane, SIDE);
        return { land: pane.land.slice(), episode: trainer.lastEpisode, weights: this.networksOf(pane).map(({ net }) => Float32Array.from(net.theta)) };
      });
    trainer.onEpisode();
    return this.challenge(pane);
  }

  readonly crowdLabel = `Send ${CROWD} agents`;

  protected again(pane: ControlPane): ControlPane {
    return this.makePane(pane.info.id, pane.params);
  }

  setParam(index: number, key: string, value: number) {
    const pane = this.panes[index];
    if (pane.params[key] === value) return;
    super.setParam(index, key, value);
    if (!pane.info.params.find((p) => p.key === key)?.rebuild) return;
    this.live();
    this.panes[index] = this.again(pane);
    this.notify();
  }

  /** The worlds where every agent of the lab can live. */
  canLiveIn(worldId: string): boolean {
    const env = makeControl(worldId);
    return this.panes.every((p) => livesIn(p.info, env));
  }

  setWorld(id: string) {
    if (!this.canLiveIn(id)) return;
    this.pause();
    this.live();
    this.tally = { you: 0, agent: 0, draw: 0 };
    this.worldId = id;
    this.env = makeControl(id);
    // Each world has parameters that suit it: start from those.
    this.panes = this.panes.map((p) => this.makePane(p.info.id));
    this.notify();
  }

  setAlgorithm(index: number, id: string) {
    this.pause();
    this.live();
    const info = getAlgorithm(id)!;
    if (!livesIn(info, this.env)) {
      // It needs a world with a single push: everybody moves to the one it knows best.
      this.worldId = info.control!.defaultEnv;
      this.env = makeControl(this.worldId);
      this.panes = this.panes.map((p) => this.makePane(p.info.id));
    }
    this.panes[index] = this.makePane(id);
    this.notify();
  }

  setComparing(on: boolean) {
    this.pause();
    this.live();
    const rival = this.main.info.id === 'semi_gradient_sarsa' ? 'ppo' : 'semi_gradient_sarsa';
    if (on && this.panes.length === 1) this.panes.unshift(this.makePane(rival));
    if (!on && this.panes.length === 2) this.panes.shift();
    this.notify();
  }

  apply(link: Shared, fixed?: string) {
    const world = makeControl(link.controlId ?? this.worldId);
    const lives = (id: string | undefined) => (id && livesIn(getAlgorithm(id)!, world) ? id : undefined);
    const main = fixed ?? lives(link.algo) ?? this.main.info.id;
    if (!lives(main)) return; // a push for a world without one
    this.pause();
    this.live();
    this.worldId = world.id;
    this.env = world;
    this.seed = link.seed;
    const pane = (id: string, params: Params) => this.makePane(id, paramsFor(getAlgorithm(id)!, params));
    const versus = lives(link.versus);
    this.panes = [...(versus ? [pane(versus, link.versusParams)] : []), pane(main, link.params)];
    if (link.train) this.trainEpisodes(link.train);
    else this.notify();
  }

  colorOf(index: number): RGB {
    return accentOf(this.panes[index].info.id, index < this.panes.length - 1);
  }

  // ------------------------------------------------------------ the landscape
  /** The state at a point of the landscape: the other numbers stay in the middle of their range. */
  stateAt(k: number, side = SIDE): Float64Array {
    const { dims, plane } = this.env;
    const s = Float64Array.from(dims, (d) => (d.lo + d.hi) / 2);
    const [x, y] = [k % side, Math.floor(k / side)];
    s[plane[0]] = dims[plane[0]].lo + ((dims[plane[0]].hi - dims[plane[0]].lo) * x) / (side - 1);
    s[plane[1]] = dims[plane[1]].lo + ((dims[plane[1]].hi - dims[plane[1]].lo) * y) / (side - 1);
    return s;
  }

  /** Where a state is over the landscape, each axis in [0, 1]. */
  placeOf(s: Float64Array): [number, number] {
    const { dims, plane } = this.env;
    return plane.map((d) => Math.max(0, Math.min(1, (s[d] - dims[d].lo) / (dims[d].hi - dims[d].lo)))) as [number, number];
  }

  /** The path drawn over the landscape: the last episode, or the one on screen in the time machine. */
  walk(index: number): readonly Float64Array[] {
    return this.past(index)?.episode ?? this.panes[index].trainer.lastEpisode;
  }

  private survey(pane: ControlPane, rows: number) {
    for (let r = 0; r < rows; r++) {
      const y = pane.row;
      for (let x = 0; x < SIDE; x++) pane.land[y * SIDE + x] = pane.trainer.agent.valueAt(this.stateAt(y * SIDE + x));
      pane.row = (y + 1) % SIDE;
    }
  }

  land(index: number): Float32Array {
    return this.past(index)?.land ?? this.panes[index].land;
  }

  // ------------------------------------------------------------ who is on stage
  private actor(color: RGB, act: Actor['act'], seed?: number, continuous = false): Actor {
    const env = makeControl(this.worldId, seed, continuous);
    const state = env.reset();
    return { env, prev: state, state, part: 0, action: null, ret: 0, over: null, rest: 0, color, act };
  }

  private performer(index: number, seed?: number): Actor {
    // Always the agent of the pane as it is now, even while it keeps learning.
    return this.actor(this.colorOf(index), (s) => this.panes[index].trainer.agent.act(s, true), seed, this.panes[index].info.control?.continuous);
  }

  /** Let an actor live `seconds` of its world. */
  private advanceActor(a: Actor, seconds: number) {
    if (a.over) {
      a.rest += seconds;
      a.part = 1;
      return;
    }
    a.part += seconds / a.env.dt;
    while (a.part >= 1 && !a.over) {
      a.part -= 1;
      a.prev = a.state;
      a.action = a.act(a.state, a.env);
      const res = a.env.step(a.action);
      a.state = res.state;
      a.ret += res.reward;
      if (res.terminated) a.over = a.env.success(res.state) ? 'well' : 'badly';
      else if (res.truncated) a.over = 'time';
    }
    if (a.over) a.part = 1;
  }

  protected live() {
    super.live();
    this.stage = null;
    this.play = null;
    this.rehearsals = [];
    this.replayClock = 0;
  }

  protected show(_now: number, dt: number): boolean {
    const seconds = dt / 1000;
    if (this.running) for (const p of this.panes) this.survey(p, ROWS);

    if (this.play) {
      const { you, rival } = this.play;
      const pace = seconds * this.env.pace;
      this.advanceActor(you, pace);
      if (rival) this.advanceActor(rival, pace);
      this.judge();
      return !(you.over && (!rival || rival.over));
    }
    if (this.rewind !== null) {
      this.replayClock += seconds;
      return true;
    }
    if (this.stage) {
      for (const a of this.stage.actors) this.advanceActor(a, seconds);
      return this.stage.actors.some((a) => !a.over);
    }
    if (this.running && !this.stepping) {
      if (this.rehearsals.length !== this.panes.length) this.rehearsals = this.panes.map((_, i) => this.performer(i));
      this.rehearsals.forEach((a, i) => {
        this.advanceActor(a, seconds);
        if (a.over && a.rest > BREATH) this.rehearsals[i] = this.performer(i);
      });
      return true;
    }
    return false;
  }

  rewindTo(frame: number | null) {
    super.rewindTo(frame);
    this.wake(); // the old episode plays on its own
  }

  /** Something is moving, so the views have to keep drawing. */
  get lively(): boolean {
    return this.running || this.rewind !== null || !!this.stage?.actors.some((a) => !a.over) || (!!this.play && !(this.play.you.over && (!this.play.rival || this.play.rival.over)));
  }

  /** Everybody to draw, one per lane. */
  bodies(): Body[] {
    const seen = (a: Actor): Body => ({ state: between(a.env, a.prev, a.state, Math.min(1, a.part)), action: a.over || a.action === null ? -1 : a.env.nearest(a.action), color: a.color, over: a.over });
    if (this.play) return this.play.rival ? [seen(this.play.rival), seen(this.play.you)] : [seen(this.play.you)];
    if (this.rewind !== null) {
      return this.panes.map((_, i) => {
        const { episode } = this.past(i)!;
        const state = episode.length ? episode[Math.floor(this.replayClock / this.env.dt) % episode.length] : this.panes[i].trainer.env.state;
        return { state, action: -1, color: this.colorOf(i), over: null };
      });
    }
    if (this.stage) return this.stage.actors.map(seen);
    if (this.running && !this.stepping && this.rehearsals.length) return this.rehearsals.map(seen);
    return this.panes.map((p, i) => ({ state: p.trainer.env.state, action: -1, color: this.colorOf(i), over: null }));
  }

  watch() {
    this.release(1);
  }

  crowd() {
    this.release(CROWD);
  }

  private release(n: number) {
    if (this.notReady) return;
    this.pause();
    this.live();
    // Two agents get the same starts: the k-th of each begins in the same state.
    const actors = Array.from({ length: n }, (_, k) => this.panes.map((_, i) => this.performer(i, 1000 * this.seed + k))).flat();
    this.stage = { kind: n === 1 ? 'watch' : 'crowd', actors };
    this.wake();
    this.notify();
  }

  /** How those on stage are doing. */
  score() {
    const actors = this.stage?.actors ?? [];
    const over = actors.filter((a) => a.over);
    return {
      n: actors.length,
      over: over.length,
      well: actors.filter((a) => a.over === 'well').length,
      time: actors.filter((a) => a.over === 'time').length,
      mean: over.length ? over.reduce((sum, a) => sum + a.ret, 0) / over.length : null,
    };
  }

  // ------------------------------------------------------------ play yourself
  startPlay(versus = false) {
    this.pause();
    this.live();
    const seed = Math.floor(Math.random() * 2 ** 31);
    const you = this.actor(C.frost, (_, env) => env.drive(this.keys), seed);
    this.play = { you, rival: versus ? this.performer(this.panes.length - 1, seed) : null, verdict: null };
    this.wake();
    this.notify();
  }

  hold(key: keyof Keys, down: boolean) {
    if (this.keys[key] === down) return;
    this.keys[key] = down;
    this.notify();
  }

  letGo() {
    this.keys.left = this.keys.right = this.keys.up = false;
  }

  stopPlay() {
    this.live();
    this.notify();
  }

  private judge() {
    const p = this.play;
    if (!p?.rival || p.verdict || !p.you.over || !p.rival.over) return;
    const gap = p.you.ret - p.rival.ret;
    p.verdict = Math.abs(gap) < 1e-9 ? 'draw' : gap > 0 ? 'you' : 'agent';
    this.tally[p.verdict]++;
  }

  // ------------------------------------------------------------ inside the networks
  private networksOf(pane: ControlPane): NetworkInfo[] {
    const agent = pane.trainer.agent as { networks?: () => NetworkInfo[] };
    return agent.networks?.() ?? [];
  }

  networks(index: number): NetworkInfo[] {
    return this.networksOf(this.panes[index]);
  }

  weights(index: number, network: number): ArrayLike<number> {
    return this.past(index)?.weights[network] ?? this.networks(index)[network].net.theta;
  }

  /** The state on everybody's mind: the one on stage, or a slow walk along the last episode. */
  private attention(index: number): Float64Array {
    const { trainer } = this.panes[index];
    if (this.running || this.stage || this.play || this.rewind !== null) return this.bodies()[this.play || this.stage ? 0 : index].state;
    const walk = trainer.lastEpisode;
    return walk.length ? walk[Math.floor(performance.now() / THINK_MS) % walk.length] : trainer.env.state;
  }

  thought(index: number): Input {
    return this.env.encode(this.attention(index));
  }

  private cellOf(s: Float64Array, side: number): number {
    const [x, y] = this.placeOf(s);
    return Math.round(y * (side - 1)) * side + Math.round(x * (side - 1));
  }

  map(index: number): WorldMap {
    const side = 18;
    const { dims, plane } = this.env;
    return { rows: side, cols: side, input: (k) => this.env.encode(this.stateAt(k, side)), here: this.cellOf(this.attention(index), side), axes: [dims[plane[0]].name, dims[plane[1]].name] };
  }

  memories(index: number): Memories | null {
    const { memory } = this.panes[index].trainer.agent as { memory?: { size: number; capacity: number; all: readonly { state: Float64Array }[]; drawn: { state: Float64Array }[] } | null };
    if (!memory) return null;
    const side = 18;
    const counts = new Array<number>(side * side).fill(0);
    for (const t of memory.all) counts[this.cellOf(t.state, side)]++;
    return { size: memory.size, capacity: memory.capacity, counts, drawn: memory.drawn.map((t) => this.cellOf(t.state, side)) };
  }
}
