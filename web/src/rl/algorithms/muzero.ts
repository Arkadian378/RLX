/**
 * MuZero (Schrittwieser et al. 2020), at the size of a page.
 *
 * MCTS needs a model of the world. MuZero is not given one, and does not try to
 * copy the world either: it learns three networks that are only asked to be
 * right about what matters for deciding.
 *
 *     h, representation    z^0 = h(o)               what it sees, as a few numbers
 *     g, dynamics          r^k, z^k = g(z^(k-1), a)   imagine a move
 *     f, prediction        p^k, v^k = f(z^k)          what to do there, what it is worth
 *
 * Before every move it searches a tree of imagined moves, all inside z, where
 *
 *     a = argmax  Q(z, a) + P(z, a) * sqrt(sum_b N(z, b)) / (1 + N(z, a)) * c
 *
 * and plays in proportion to the visits. Then it learns from what it played: take
 * a moment of the past, imagine the K moves that really followed, and make
 *
 *     r^k match the reward received,
 *     v^k match the n-step return, with the value the search gave at its end,
 *     p^k match the visits of the search.
 */
import { Agent, type NetworkInfo, type Params, type Transition } from '../agent';
import { ACTIONS, type GridEnv } from '../grid';
import { MLP, ReplayBuffer, softmax } from '../nn';
import { argmaxRandom } from '../random';
import { cellFeatures } from '../senses';
import type { TreeNode } from './mcts';

/** How many numbers it thinks with. */
const LATENT = 16;
const HIDDEN = 48;
const CAPACITY = 5000;
/** K, the moves imagined in training, and n, the rewards counted before trusting the search. */
const UNROLL = 4;
const N_STEP = 8;
/** Real moves between two training steps. */
const EVERY = 2;

/** Values and rewards are learned squeezed, h(x) of the paper: large returns do not drown small ones. */
const squeeze = (x: number) => Math.sign(x) * (Math.sqrt(Math.abs(x) + 1) - 1);
const stretch = (y: number) => Math.sign(y) * ((Math.abs(y) + 1) ** 2 - 1);

/** A step it lived, with what the search thought before it. */
interface Moment {
  state: number;
  action: number;
  reward: number;
  pi: Float64Array;
  value: number;
  next: Moment | null;
  /** The world ended here: nothing after it is worth anything. */
  terminated: boolean;
}

/** A node of the imagined tree: a point in z, not a cell. */
interface Thought extends TreeNode {
  z: Float64Array;
  edges: (TreeNode['edges'][number] & { prior: number; child: Thought | null; reward: number })[];
}

export class MuZero extends Agent {
  readonly h: MLP;
  readonly g: MLP;
  readonly f: MLP;
  private readonly past = new ReplayBuffer<Moment>(CAPACITY);
  private root: Thought | null = null;
  private drawn: Thought | null = null;
  private last: Moment | null = null;
  private steps = 0;
  private lo = Infinity;
  private hi = -Infinity;

  constructor(
    private readonly env: GridEnv,
    params: Params,
    seed?: number,
  ) {
    super(env.nStates, env.nActions, params, seed);
    this.h = new MLP([env.rows + env.cols, HIDDEN, LATENT], this.rng);
    this.g = new MLP([LATENT + env.nActions, HIDDEN, LATENT + 1], this.rng);
    this.f = new MLP([LATENT, HIDDEN, env.nActions + 1], this.rng);
    // The last layer of a network starts near 0. Here that would make every z the same: start it larger.
    for (const net of [this.h, this.g]) {
      const { W, nIn, nOut } = net.layers[1];
      for (let i = 0; i < nIn * nOut; i++) net.theta[W + i] = this.rng.normal(0, 1 / Math.sqrt(nIn));
    }
  }

  // ------------------------------------------------------------ the three networks
  /** z^0 = h(o). The tanh keeps every z within reach of the others. */
  represent(state: number): Float64Array {
    return this.h.forward(cellFeatures(this.env, state)).map(Math.tanh);
  }

  /** z and an action, side by side. */
  private join(z: Float64Array, action: number): Float64Array {
    const x = new Float64Array(LATENT + this.nActions);
    x.set(z);
    x[LATENT + action] = 1;
    return x;
  }

  imagine(z: Float64Array, action: number): { z: Float64Array; reward: number } {
    const y = this.g.forward(this.join(z, action));
    return { z: y.slice(0, LATENT).map(Math.tanh), reward: stretch(y[LATENT]) };
  }

  predict(z: Float64Array): { p: Float64Array; v: number } {
    const y = this.f.forward(z);
    return { p: softmax(y.subarray(0, this.nActions)), v: stretch(y[this.nActions]) };
  }

  // ------------------------------------------------------------ search
  private node(z: Float64Array): Thought {
    const { p, v } = this.predict(z);
    return {
      z,
      state: -1,
      visits: 1,
      value: v,
      done: false,
      edges: Array.from(p, (prior) => ({ prior, visits: 0, q: 0, reward: 0, child: null, next: new Map() })),
    };
  }

  private search(state: number, explore: boolean): Thought {
    const root = this.node(this.represent(state));
    root.state = state;
    if (explore) {
      // Dirichlet(1) noise on the priors of the root: now and then, try what looks bad.
      const noise = root.edges.map(() => -Math.log(1 - this.rng.random()));
      const total = noise.reduce((a, b) => a + b, 0);
      root.edges.forEach((e, a) => (e.prior = (1 - this.params.noise) * e.prior + (this.params.noise * noise[a]) / total));
    }
    this.lo = Infinity;
    this.hi = -Infinity;
    for (let i = 0; i < Math.round(this.params.simulations); i++) this.simulate(root);
    return root;
  }

  /** One imagined future from this node; returns what it was worth. */
  private simulate(node: Thought): number {
    const a = this.select(node);
    const edge = node.edges[a];
    let G: number;
    if (edge.child) {
      G = edge.reward + this.params.gamma * this.simulate(edge.child);
    } else {
      const { z, reward } = this.imagine(node.z, a);
      edge.reward = reward;
      edge.child = this.node(z);
      edge.next.set(0, edge.child);
      G = reward + this.params.gamma * edge.child.value;
    }
    edge.visits++;
    edge.q += (G - edge.q) / edge.visits;
    this.lo = Math.min(this.lo, edge.q);
    this.hi = Math.max(this.hi, edge.q);
    node.visits++;
    node.value += (G - node.value) / node.visits;
    return G;
  }

  /** What looks good, plus a bonus for what the policy likes and the search has seen little. */
  private select({ edges, visits }: Thought): number {
    const range = this.hi - this.lo;
    let best = 0;
    let top = -Infinity;
    for (let a = 0; a < edges.length; a++) {
      const e = edges[a];
      const q = e.visits && range > 0 ? (e.q - this.lo) / range : 0;
      const u = q + (this.params.c * e.prior * Math.sqrt(visits)) / (1 + e.visits);
      if (u > top) [top, best] = [u, a];
    }
    return best;
  }

  // ------------------------------------------------------------ acting
  beginEpisode(): void {
    this.last = null;
  }

  act(state: number, greedy = false): number {
    this.root = this.search(state, !greedy);
    const visits = this.root.edges.map((e) => e.visits);
    if (greedy) return argmaxRandom(visits, this.rng);
    const total = visits.reduce((a, b) => a + b, 0);
    return this.rng.categorical(visits.map((n) => n / total));
  }

  observe({ state, action, reward, terminated }: Transition): void {
    const { edges, value } = this.root!;
    const total = edges.reduce((n, e) => n + e.visits, 0);
    const moment: Moment = { state, action, reward, pi: Float64Array.from(edges, (e) => e.visits / total), value, next: null, terminated };
    if (this.last) this.last.next = moment;
    this.last = moment;
    this.past.push(moment);
    if (++this.steps % EVERY === 0 && this.past.size >= this.params.batch) this.learn();
  }

  // ------------------------------------------------------------ learning
  /** r_1 + gamma r_2 + ... + gamma^n v: the value a moment should have had. */
  private worth(from: Moment): number {
    let G = 0;
    let discount = 1;
    let m = from;
    for (let i = 0; i < N_STEP; i++) {
      G += discount * m.reward;
      discount *= this.params.gamma;
      if (m.terminated) return G;
      if (!m.next) return G + discount * m.value; // cut short: the best guess is the last one
      m = m.next;
    }
    return G + discount * m.value;
  }

  private learn(): void {
    const batch = Math.round(this.params.batch);
    for (const moment of this.past.sample(batch, this.rng)) this.unroll(moment, 1 / batch);
    for (const net of [this.h, this.g, this.f]) net.step(this.params.lr);
  }

  /** Imagine the moves that really followed, and push every guess towards what happened. */
  private unroll(start: Moment, weight: number): void {
    const path: Moment[] = [];
    for (let m: Moment | null = start; m && path.length < UNROLL; m = m.next) path.push(m);

    const zs = [this.represent(start.state)];
    for (const { action } of path) zs.push(this.imagine(zs[zs.length - 1], action).z);

    // Backwards through the imagined moves. The networks remember only their last input, so each one looks again first.
    const scale = weight / path.length;
    let dz = new Float64Array(LATENT);
    for (let k = path.length; k >= 0; k--) {
      const here = path[k];
      if (here) {
        const y = this.f.forward(zs[k]);
        const dy = new Float64Array(this.nActions + 1);
        softmax(y.subarray(0, this.nActions)).forEach((p, a) => (dy[a] = scale * (p - here.pi[a])));
        dy[this.nActions] = 0.5 * scale * (y[this.nActions] - squeeze(this.worth(here)));
        this.f.backward(dy)!.forEach((d, j) => (dz[j] += d));
      } else if (path[k - 1].terminated) {
        // After the end there is nothing left to win.
        const y = this.f.forward(zs[k]);
        const dy = new Float64Array(this.nActions + 1);
        dy[this.nActions] = 0.5 * scale * y[this.nActions];
        this.f.backward(dy)!.forEach((d, j) => (dz[j] += d));
      }
      if (k === 0) break;
      const { action, reward } = path[k - 1];
      const y = this.g.forward(this.join(zs[k - 1], action));
      const dy = new Float64Array(LATENT + 1);
      for (let j = 0; j < LATENT; j++) dy[j] = dz[j] * (1 - zs[k][j] ** 2); // through the tanh
      dy[LATENT] = scale * (y[LATENT] - squeeze(reward));
      dz = this.g.backward(dy)!.slice(0, LATENT).map((d) => d / 2); // halved, as in the paper: long chains stay calm
    }
    this.h.forward(cellFeatures(this.env, start.state));
    this.h.backward(dz.map((d, j) => d * (1 - zs[0][j] ** 2)));
  }

  // ------------------------------------------------------------ for the pictures
  /**
   * The last tree. Its nodes are points in z, not places: each is drawn on the
   * cell whose own z is the nearest, that is, where it imagines to be.
   */
  get thought(): TreeNode | null {
    if (!this.root || this.root === this.drawn) return this.root;
    const cells = Array.from({ length: this.nStates }, (_, s) => (this.env.tile(s) === '#' ? null : this.represent(s)));
    const place = (node: Thought) => {
      if (node !== this.root) {
        let best = Infinity;
        cells.forEach((z, s) => {
          if (!z) return;
          let far = 0;
          for (let j = 0; j < LATENT; j++) far += (z[j] - node.z[j]) ** 2;
          if (far < best) [best, node.state] = [far, s];
        });
      }
      for (const e of node.edges) if (e.child) place(e.child);
    };
    place(this.root);
    return (this.drawn = this.root);
  }

  get searches(): boolean {
    return true;
  }

  perceive(state: number) {
    return cellFeatures(this.env, state);
  }

  networks(): NetworkInfo[] {
    const z = Array.from({ length: LATENT }, (_, j) => `z ${j + 1}`);
    const see = (state: number) => cellFeatures(this.env, state);
    const { rows, cols } = this.env;
    const cell = [...Array.from({ length: rows }, (_, r) => `row ${r}`), ...Array.from({ length: cols }, (_, c) => `column ${c}`)];
    /** What the policy would do there: the move that the dynamics network is shown imagining. */
    const likely = (s: number) => {
      const from = this.represent(s);
      return this.join(from, argmaxRandom(this.predict(from).p, this.rng));
    };
    return [
      { name: 'representation', net: this.h, inputs: cell, outputs: z, see },
      { name: 'dynamics', net: this.g, inputs: [...z, ...ACTIONS], outputs: [...z, 'reward'], see: likely },
      { name: 'prediction', net: this.f, inputs: z, outputs: [...ACTIONS, 'value'], see: (s) => this.represent(s) },
    ];
  }

  values(): Float64Array {
    return Float64Array.from({ length: this.nStates }, (_, s) => this.predict(this.represent(s)).v);
  }

  policy(): Float64Array[] {
    return Array.from({ length: this.nStates }, (_, s) => this.predict(this.represent(s)).p);
  }
}
