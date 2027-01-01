/**
 * Worlds with continuous states: a cart, a car, a rocket. The state is a few
 * real numbers instead of a cell, so no table can hold it, and values have to be
 * approximated: by tiles (algorithms/semi_gradient.ts) or by a network.
 *
 * Actions are few and discrete, or, for the agents that can, one number: how
 * hard to push. The equations are the classic ones: Mountain
 * Car from S&B 10.1, CartPole from Barto, Sutton & Anderson (1983), Acrobot from
 * Sutton (1996), the pendulum of OpenAI Gym, and a small rocket of our own.
 */
import type { Transition } from './agent';
import { Rng } from './random';
import { TrainLoop, type Rollout } from './trainer';

/** One number of the state. The range is what the pictures and the tiles cover. */
export interface Dim {
  name: string;
  lo: number;
  hi: number;
}

export interface ControlStep {
  state: Float64Array;
  reward: number;
  terminated: boolean;
  truncated: boolean;
}

/** The arrow keys a visitor is holding down. */
export interface Keys {
  left: boolean;
  right: boolean;
  up: boolean;
}

export abstract class ControlEnv {
  abstract readonly id: string;
  abstract readonly dims: readonly Dim[];
  abstract readonly actions: readonly string[];
  /** Seconds of the world in one step. */
  abstract readonly dt: number;
  abstract readonly maxSteps: number;
  /** The two numbers of the state that say the most: the axes of the value landscape. */
  abstract readonly plane: readonly [number, number];
  /** What the network is given, and what those numbers are called. By default, the state scaled to [-1, 1]. */
  get inputs(): readonly string[] {
    return this.dims.map((d) => d.name);
  }

  /** What the visitor does when playing. Most worlds are: push one way, nothing, push the other way. */
  drive({ left, right }: Keys): number {
    return left === right ? 1 : left ? 0 : 2;
  }
  /**
   * Whether an action is a number in [-1, 1], how hard to push and which way,
   * instead of one of a short list. Same physics: only the agent's hands change.
   */
  continuous = false;
  /** Worlds with a single push can be driven both ways. The rocket has an engine and two thrusters. */
  readonly steers: boolean = true;

  /** The push of an action, from -1 (all the way left) to 1. */
  protected push(a: number): number {
    return this.continuous ? clamp(a, -1, 1) : (2 * a) / (this.nActions - 1) - 1;
  }

  /** The action of the list that looks most like this one, for the pictures. */
  nearest(a: number): number {
    return this.continuous ? Math.round(((clamp(a, -1, 1) + 1) / 2) * (this.nActions - 1)) : a;
  }

  /** How fast the world runs for the visitor: 1 is real time. */
  readonly pace: number = 1;
  /** Whether an episode that ended here went well, for the pictures. */
  success(_s: Float64Array): boolean {
    return true;
  }

  state = new Float64Array();
  t = 0;
  rng: Rng;

  constructor(seed?: number) {
    this.rng = new Rng(seed);
  }

  get nActions(): number {
    return this.actions.length;
  }

  protected abstract start(): number[];
  /** The physics: the state after `action`, its reward, and whether the episode is over. */
  protected abstract move(s: Float64Array, action: number): { next: number[]; reward: number; done: boolean };

  /** A new object at every step: a state already handed out never changes. */
  reset(from?: ArrayLike<number>): Float64Array {
    this.state = Float64Array.from(from ?? this.start());
    this.t = 0;
    return this.state;
  }

  step(action: number): ControlStep {
    const { next, reward, done } = this.move(this.state, action);
    this.state = Float64Array.from(next);
    this.t++;
    return { state: this.state, reward, terminated: done, truncated: !done && this.t >= this.maxSteps };
  }

  encode(s: Float64Array): Float64Array {
    return s.map((x, i) => (2 * (x - this.dims[i].lo)) / (this.dims[i].hi - this.dims[i].lo) - 1);
  }
}

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
/** An angle in [-pi, pi). */
const wrap = (a: number) => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));

/** The engine is weaker than gravity: to get up the hill on the right, go back up the left one first. */
export class MountainCar extends ControlEnv {
  readonly id = 'mountaincar';
  readonly dims = [
    { name: 'position', lo: -1.2, hi: 0.5 },
    { name: 'speed', lo: -0.07, hi: 0.07 },
  ];
  readonly actions = ['push left', 'coast', 'push right'];
  readonly dt = 1 / 40;
  readonly maxSteps = 1000;
  readonly plane = [0, 1] as const;

  protected start() {
    return [-0.6 + 0.2 * this.rng.random(), 0];
  }

  protected move([x, v]: Float64Array, a: number) {
    let speed = clamp(v + 0.001 * this.push(a) - 0.0025 * Math.cos(3 * x), -0.07, 0.07);
    const at = clamp(x + speed, -1.2, 0.5);
    if (at === -1.2) speed = 0; // the wall on the left
    return { next: [at, speed], reward: -1, done: at >= 0.5 };
  }
}

/** Keep the pole up by pushing the cart left or right. */
export class CartPole extends ControlEnv {
  readonly id = 'cartpole';
  readonly dims = [
    { name: 'position', lo: -2.4, hi: 2.4 },
    { name: 'speed', lo: -3, hi: 3 },
    { name: 'angle', lo: -0.21, hi: 0.21 },
    { name: 'turning', lo: -3, hi: 3 },
  ];
  readonly actions = ['push left', 'push right'];
  readonly dt = 0.02;
  readonly maxSteps = 500;
  readonly plane = [2, 3] as const;
  readonly pace = 0.6;

  /** There is no way to do nothing here: with no key down, push once left and once right. */
  drive({ left, right }: Keys) {
    return left === right ? this.t % 2 : left ? 0 : 1;
  }

  success() {
    return false; // it only ends early by falling
  }

  protected start() {
    return Array.from({ length: 4 }, () => -0.05 + 0.1 * this.rng.random());
  }

  protected move([x, v, angle, spin]: Float64Array, a: number) {
    const [gravity, cart, pole, half] = [9.8, 1, 0.1, 0.5]; // half the length of the pole
    const force = 10 * this.push(a);
    const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
    const push = (force + pole * half * spin * spin * sin) / (cart + pole);
    const turn = (gravity * sin - cos * push) / (half * (4 / 3 - (pole * cos * cos) / (cart + pole)));
    const slide = push - (pole * half * turn * cos) / (cart + pole);
    const next = [x + this.dt * v, v + this.dt * slide, angle + this.dt * spin, spin + this.dt * turn];
    return { next, reward: 1, done: Math.abs(next[0]) > 2.4 || Math.abs(next[2]) > (12 * Math.PI) / 180 };
  }
}

/** Two links hanging from a bar, and a motor only at the joint between them: swing the tip above the line. */
export class Acrobot extends ControlEnv {
  readonly id = 'acrobot';
  readonly dims = [
    { name: 'shoulder', lo: -Math.PI, hi: Math.PI },
    { name: 'elbow', lo: -Math.PI, hi: Math.PI },
    { name: 'shoulder speed', lo: -4 * Math.PI, hi: 4 * Math.PI },
    { name: 'elbow speed', lo: -9 * Math.PI, hi: 9 * Math.PI },
  ];
  readonly actions = ['torque left', 'coast', 'torque right'];
  readonly dt = 0.2;
  readonly maxSteps = 500;
  readonly plane = [0, 1] as const;
  get inputs() {
    return ['cos shoulder', 'sin shoulder', 'cos elbow', 'sin elbow', 'shoulder speed', 'elbow speed'];
  }

  protected start() {
    return Array.from({ length: 4 }, () => -0.1 + 0.2 * this.rng.random());
  }

  protected move(s: Float64Array, a: number) {
    const torque = this.push(a);
    let y = Array.from(s);
    // Runge-Kutta, in four small steps: Euler would add energy that is not there.
    const h = this.dt / 4;
    for (let i = 0; i < 4; i++) {
      const add = (k: number[], f: number) => y.map((v, j) => v + f * k[j]);
      const k1 = this.slope(y, torque);
      const k2 = this.slope(add(k1, h / 2), torque);
      const k3 = this.slope(add(k2, h / 2), torque);
      const k4 = this.slope(add(k3, h), torque);
      y = y.map((v, j) => v + (h / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]));
    }
    const next = [wrap(y[0]), wrap(y[1]), clamp(y[2], -4 * Math.PI, 4 * Math.PI), clamp(y[3], -9 * Math.PI, 9 * Math.PI)];
    const done = -Math.cos(next[0]) - Math.cos(next[0] + next[1]) > 1;
    return { next, reward: done ? 0 : -1, done };
  }

  /** Time derivative of the state: masses, lengths and moments of inertia are all 1, centres of mass at 0.5. */
  private slope([a1, a2, w1, w2]: number[], torque: number): number[] {
    const g = 9.8;
    const d1 = 0.25 + (1 + 0.25 + Math.cos(a2)) + 2;
    const d2 = 0.25 + 0.5 * Math.cos(a2) + 1;
    const phi2 = 0.5 * g * Math.cos(a1 + a2 - Math.PI / 2);
    const phi1 = -0.5 * w2 * w2 * Math.sin(a2) - w2 * w1 * Math.sin(a2) + 1.5 * g * Math.cos(a1 - Math.PI / 2) + phi2;
    const acc2 = (torque + (d2 / d1) * phi1 - 0.5 * w1 * w1 * Math.sin(a2) - phi2) / (0.25 + 1 - (d2 * d2) / d1);
    return [w1, w2, -(d2 * acc2 + phi1) / d1, acc2];
  }

  encode([a1, a2, w1, w2]: Float64Array) {
    return Float64Array.of(Math.cos(a1), Math.sin(a1), Math.cos(a2), Math.sin(a2), w1 / (4 * Math.PI), w2 / (9 * Math.PI));
  }
}

/** Swing up and stay up. The motor cannot lift it in one go. It never ends early: every moment away from the top costs. */
export class Pendulum extends ControlEnv {
  readonly id = 'pendulum';
  readonly dims = [
    { name: 'angle', lo: -Math.PI, hi: Math.PI },
    { name: 'turning', lo: -8, hi: 8 },
  ];
  readonly actions = ['torque left', 'coast', 'torque right'];
  readonly dt = 0.05;
  readonly maxSteps = 200;
  readonly plane = [0, 1] as const;
  get inputs() {
    return ['cos angle', 'sin angle', 'turning'];
  }

  protected start() {
    return [Math.PI * (2 * this.rng.random() - 1), 2 * this.rng.random() - 1];
  }

  protected move([angle, spin]: Float64Array, a: number) {
    const torque = 2 * this.push(a);
    // Gym's costs, divided by 10 so that returns have the size of the other worlds'. 0 is straight up.
    const reward = -(angle * angle + 0.1 * spin * spin + 0.001 * torque * torque) / 10;
    const w = clamp(spin + (15 * Math.sin(angle) + 3 * torque) * this.dt, -8, 8);
    return { next: [wrap(angle + w * this.dt), w], reward, done: false };
  }

  encode([angle, spin]: Float64Array) {
    return Float64Array.of(Math.cos(angle), Math.sin(angle), spin / 8);
  }
}

/** Land on the pad: slowly, upright, without wasting fuel. */
export class Rocket extends ControlEnv {
  readonly id = 'rocket';
  readonly dims = [
    { name: 'sideways', lo: -1.5, hi: 1.5 },
    { name: 'height', lo: 0, hi: 2 },
    { name: 'speed sideways', lo: -1.5, hi: 1.5 },
    { name: 'speed up', lo: -1.5, hi: 1.5 },
    { name: 'tilt', lo: -1, hi: 1 },
    { name: 'turning', lo: -2, hi: 2 },
  ];
  readonly actions = ['coast', 'turn left', 'main engine', 'turn right'];
  readonly dt = 0.05;
  readonly maxSteps = 300;
  readonly plane = [0, 1] as const;
  readonly pace = 0.7;
  readonly steers = false;

  drive({ left, right, up }: Keys) {
    return up ? 2 : left === right ? 0 : left ? 1 : 3;
  }

  success(s: Float64Array) {
    return this.landed(s);
  }

  protected start() {
    const side = () => 2 * this.rng.random() - 1;
    return [0.8 * side(), 1.6 + 0.2 * this.rng.random(), 0.4 * side(), -0.2 * this.rng.random(), 0.2 * side(), 0];
  }

  protected move([x, y, vx, vy, tilt, spin]: Float64Array, a: number) {
    const { dt } = this;
    const [gravity, engine, turn] = [0.45, 1.15, 2.4];
    const lift = a === 2 ? engine : 0;
    const w = clamp(spin + dt * (a === 1 ? turn : a === 3 ? -turn : 0), -2, 2);
    const u = vx - dt * lift * Math.sin(tilt); // tilt > 0 leans left
    const v = vy + dt * (lift * Math.cos(tilt) - gravity);
    const next = [x + dt * u, Math.max(0, y + dt * v), u, v, tilt + dt * w, w];

    // Getting closer, slower and straighter is worth something along the way: a landing alone is too rare to find.
    const good = (s: ArrayLike<number>) => -2 * Math.hypot(s[0], s[1]) - 2 * Math.hypot(s[2], s[3]) - 2 * Math.abs(s[4]);
    let reward = good(next) - good([x, y, vx, vy, tilt, spin]) - (a === 2 ? 0.02 : 0);
    const lost = Math.abs(next[0]) > 1.5 || next[1] > 2.4 || Math.abs(next[4]) > 1.4;
    const down = next[1] === 0;
    if (down) reward += this.landed(next) ? 10 : -10;
    else if (lost) reward -= 10;
    return { next, reward, done: down || lost };
  }

  /** Touching the ground in one piece, on the pad. */
  landed(s: ArrayLike<number>): boolean {
    return s[1] === 0 && Math.abs(s[0]) < 0.3 && Math.hypot(s[2], s[3]) < 0.55 && Math.abs(s[4]) < 0.3;
  }
}

/** The angles of a state go round: between two states take the short way. */
export function between(env: ControlEnv, a: Float64Array, b: Float64Array, f: number): Float64Array {
  return a.map((x, i) => {
    const { lo, hi } = env.dims[i];
    const round = lo === -Math.PI && hi === Math.PI;
    const step = round ? wrap(b[i] - x) : b[i] - x;
    return x + step * f;
  });
}

export interface ControlPreset {
  id: string;
  label: string;
  description: string;
  make: (seed?: number) => ControlEnv;
}

export const CONTROL_PRESETS: ControlPreset[] = [
  {
    id: 'mountaincar',
    label: 'Mountain Car',
    description: 'Sutton & Barto Example 10.1. The engine is weaker than gravity: go back to go up. -1 per step.',
    make: (seed) => new MountainCar(seed),
  },
  {
    id: 'cartpole',
    label: 'CartPole',
    description: 'Balance the pole by pushing the cart. +1 for every step it stays up, 500 at most.',
    make: (seed) => new CartPole(seed),
  },
  {
    id: 'pendulum',
    label: 'Pendulum',
    description: 'Swing it up and hold it there. The motor is too weak to lift it in one go.',
    make: (seed) => new Pendulum(seed),
  },
  {
    id: 'acrobot',
    label: 'Acrobot',
    description: 'Two links and one motor, at the elbow. Swing the tip above the line. -1 per step.',
    make: (seed) => new Acrobot(seed),
  },
  {
    id: 'rocket',
    label: 'Rocket',
    description: 'Land on the pad, slowly and upright: +10. Crash, or fly away: -10.',
    make: (seed) => new Rocket(seed),
  },
];

export function makeControl(id: string, seed?: number, continuous = false): ControlEnv {
  const preset = CONTROL_PRESETS.find((p) => p.id === id);
  if (!preset) throw new Error(`Unknown world '${id}'.`);
  const env = preset.make(seed);
  if (continuous && !env.steers) throw new Error(`'${id}' has no single push to control.`);
  env.continuous = continuous;
  return env;
}

/** What the loop and the pages ask of an agent in a continuous world. */
export interface ControlAgent {
  act(state: Float64Array, greedy?: boolean): number;
  beginEpisode(state: Float64Array): void;
  observe(t: Transition<Float64Array>): void;
  endEpisode(): void;
  /** V(s), for the landscape. */
  valueAt(state: Float64Array): number;
}

/** Trainer, for continuous worlds. */
export class ControlTrainer extends TrainLoop {
  /** The states of the last finished episode. */
  lastEpisode: Float64Array[] = [];
  current: Float64Array[] = [];
  private episodeReturn = 0;
  private inEpisode = false;

  constructor(
    readonly env: ControlEnv,
    readonly agent: ControlAgent,
  ) {
    super();
    this.slow = !(agent as { quick?: boolean }).quick;
    env.reset();
  }

  step(): boolean {
    const { env, agent } = this;
    if (!this.inEpisode) {
      const start = env.reset();
      agent.beginEpisode(start);
      this.current = [start];
      this.episodeReturn = 0;
      this.inEpisode = true;
    }
    const { state } = env;
    const action = agent.act(state);
    const res = env.step(action);
    agent.observe({ state, action, reward: res.reward, next: res.state, terminated: res.terminated, truncated: res.truncated });
    this.current.push(res.state);
    this.episodeReturn += res.reward;
    this.totalSteps++;
    if (!res.terminated && !res.truncated) return false;

    agent.endEpisode();
    this.returns.push(this.episodeReturn);
    this.lengths.push(env.t);
    this.lastEpisode = this.current;
    this.inEpisode = false;
    this.onEpisode?.();
    return true;
  }
}

/** One greedy episode without learning; only its return and how it ended. */
export function tryOut(env: ControlEnv, agent: ControlAgent): Omit<Rollout, 'states'> & { steps: number } {
  let state = env.reset();
  let ret = 0;
  for (;;) {
    const res = env.step(agent.act(state, true));
    ret += res.reward;
    state = res.state;
    if (res.terminated || res.truncated) return { ret, terminated: res.terminated, steps: env.t };
  }
}

