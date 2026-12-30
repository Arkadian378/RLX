/**
 * Monte Carlo Tree Search (S&B 8.11), with UCT to choose where to look (Kocsis
 * & Szepesvari 2006).
 *
 * It learns nothing in advance. Before every move it imagines `simulations`
 * futures with the model of the world, and grows a tree of the promising ones:
 *
 *     selection     from the root, follow   argmax_a  Q(n, a) + c * sqrt( ln N(n) / N(n, a) )
 *     expansion     at an action never tried, add one node
 *     simulation    from there, play at random until the end (or a limit)
 *     backup        add the return to every node on the way
 *
 * Then it takes the action it has looked at the most, keeps the part of the
 * tree below it, and starts thinking again. Q is rescaled to [0, 1] over what the
 * tree has seen, so that c means the same whatever the rewards are.
 */
import { Agent, type Params, type Transition } from '../agent';
import type { GridEnv } from '../grid';
import { argmaxRandom } from '../random';

/** How long a random simulation may last. */
const ROLLOUT = 60;

/** A state reached by some sequence of imagined moves. */
export interface TreeNode {
  state: number;
  /** Times the search passed through here. */
  visits: number;
  /** Mean return from here on. */
  value: number;
  done: boolean;
  /** For each action: reward received on the way (its mean), and what followed. */
  edges: { visits: number; q: number; next: Map<number, TreeNode> }[];
}

export class MCTS extends Agent {
  root: TreeNode | null = null;
  private decided: TreeNode | null = null;
  /** The values and visit counts of the roots so far: all it has to show on the map. */
  private readonly V: Float64Array;
  private readonly pi: Float64Array[];
  private lo = Infinity;
  private hi = -Infinity;

  constructor(
    private readonly env: GridEnv,
    params: Params,
    seed?: number,
  ) {
    super(env.nStates, env.nActions, params, seed);
    this.V = new Float64Array(env.nStates);
    this.pi = Array.from({ length: env.nStates }, () => new Float64Array(env.nActions).fill(1 / env.nActions));
  }

  beginEpisode(_state: number): void {
    this.root = null;
  }

  act(state: number): number {
    if (this.root?.state !== state) this.root = this.node(state, false);
    this.think(this.root, Math.round(this.params.simulations));
    this.decided = this.root;
    const visits = this.root.edges.map((e) => e.visits);
    this.V[state] = Math.max(...this.root.edges.map((e) => (e.visits ? e.q : -Infinity)));
    this.pi[state] = Float64Array.from(visits, (n) => n / visits.reduce((a, b) => a + b, 0));
    return argmaxRandom(visits, this.rng);
  }

  /** What really happened decides which part of the tree is still useful. */
  observe(t: Transition): void {
    this.root = (t.terminated ? undefined : this.root?.edges[t.action].next.get(t.next)) ?? null;
  }

  think(root: TreeNode, simulations: number): void {
    this.lo = Infinity;
    this.hi = -Infinity;
    for (let i = 0; i < simulations; i++) this.simulate(root);
  }

  private node(state: number, done: boolean): TreeNode {
    return { state, visits: 0, value: 0, done, edges: Array.from({ length: this.nActions }, () => ({ visits: 0, q: 0, next: new Map() })) };
  }

  /** One imagined future from this node; returns what it was worth. */
  private simulate(node: TreeNode): number {
    let G = 0;
    if (!node.done) {
      const a = this.select(node);
      const edge = node.edges[a];
      const o = this.sample(node.state, a);
      let child = edge.next.get(o.next);
      if (child) {
        G = o.reward + this.params.gamma * this.simulate(child);
      } else {
        child = this.node(o.next, o.done);
        edge.next.set(o.next, child);
        child.visits = 1;
        child.value = o.done ? 0 : this.rollout(o.next);
        G = o.reward + this.params.gamma * child.value;
      }
      edge.visits++;
      edge.q += (G - edge.q) / edge.visits;
      this.lo = Math.min(this.lo, edge.q);
      this.hi = Math.max(this.hi, edge.q);
    }
    node.visits++;
    node.value += (G - node.value) / node.visits;
    return G;
  }

  /** UCT: what looked good, plus a bonus for what was looked at little. */
  private select({ edges }: TreeNode): number {
    let N = 0;
    for (const e of edges) N += e.visits;
    const range = this.hi - this.lo || 1;
    return argmaxRandom(
      edges.map((e) => (e.visits === 0 ? Infinity : (e.q - this.lo) / range + this.params.c * Math.sqrt(Math.log(N) / e.visits))),
      this.rng,
    );
  }

  private sample(state: number, action: number) {
    const outcomes = this.env.P[state][action];
    return outcomes.length === 1 ? outcomes[0] : outcomes[this.rng.categorical(outcomes.map((o) => o.p))];
  }

  /** The return of playing at random from here. */
  private rollout(state: number): number {
    let G = 0;
    let discount = 1;
    for (let t = 0; t < ROLLOUT; t++) {
      const o = this.sample(state, this.rng.int(this.nActions));
      G += discount * o.reward;
      if (o.done) break;
      discount *= this.params.gamma;
      state = o.next;
    }
    return G;
  }

  /** Whole, as it was when it decided: `root` has already moved on. */
  get thought(): TreeNode | null {
    return this.decided;
  }

  get searches(): boolean {
    return true;
  }

  values(): Float64Array {
    return this.V;
  }

  policy(): Float64Array[] {
    return this.pi;
  }
}
