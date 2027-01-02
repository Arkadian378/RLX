/**
 * Agent interfaces, the same shape as `rlx/core/agent.py`.
 *
 * The training loop talks to every agent through a few hooks:
 *
 *     beginEpisode(s) -> act(s) -> observe(transition) -> ... -> endEpisode()
 *
 * Planning agents (Dynamic Programming) do not need experience at all: they
 * read the model P of the environment and improve through `planStep`.
 *
 * Hyperparameters live in `params` and are read every time they are used, so
 * a slider moved in the middle of training takes effect on the next update.
 */
import type { TreeNode } from './algorithms/mcts';
import type { GridEnv } from './grid';
import type { Input, MLP, ReplayBuffer } from './nn';
import { Rng, argmaxRandom } from './random';

/** One step of experience. A state is the number of a cell, or in continuous worlds (control.ts) a vector. */
export interface Transition<S = number> {
  state: S;
  action: number;
  reward: number;
  next: S;
  terminated: boolean;
  truncated: boolean;
}

/** What a deep agent can stand in: a cell of a grid, or a continuous state. */
export type Obs = number | Float64Array;

export type Params = Record<string, number>;

/** A network inside an agent, with the names of what goes in and what comes out: for the pictures. */
export interface NetworkInfo {
  name: string;
  net: MLP;
  inputs: readonly string[];
  outputs: readonly string[];
  /** In a team: whose network it is, or 'state' when it reads the full state. */
  of?: number | 'state';
  /** What it is given in a cell, when that is not simply what the agent perceives. */
  see?: (state: number) => Input;
}

/** One update, with the numbers that went into it: for who follows the training step by step. */
export interface Update {
  state: number;
  action: number;
  /** Where the agent arrived; null when the episode ended there. */
  next: number | null;
  /** The value before and after, the target, and whatever else the rule has, by name. */
  n: Record<string, number>;
  /** The rewards summed in the target, for the methods that wait for more than one. */
  rewards?: number[];
}

export abstract class Agent {
  readonly nStates: number;
  readonly nActions: number;
  params: Params;
  rng: Rng;
  /** Somebody is looking at every step: keep the numbers of the next update. */
  explain = false;
  lastUpdate: Update | null = null;

  constructor(nStates: number, nActions: number, params: Params, seed?: number) {
    this.nStates = nStates;
    this.nActions = nActions;
    this.params = params;
    this.rng = new Rng(seed);
  }

  /** Choose an action. `greedy` turns exploration off (evaluation). */
  abstract act(state: number, greedy?: boolean): number;
  beginEpisode(_state: Obs): void {}
  observe(_t: Transition): void {}
  endEpisode(): void {}

  /** State values V(s), for colours and heights. */
  abstract values(): Float64Array;
  /** Action probabilities pi(a|s), for the arrows. */
  abstract policy(): Float64Array[];
  /** Action values Q(s, a), if the agent has them. */
  qValues(): Float64Array[] | null {
    return null;
  }
  /** Eligibility of every state (its most eligible action), if the agent keeps traces. */
  traces(): Float64Array | null {
    return null;
  }
  /** The tree behind its last decision, if it searches. */
  get thought(): TreeNode | null {
    return null;
  }
  /** Every decision is a search: one step takes long enough to look at the clock. */
  get searches(): boolean {
    return false;
  }
  /** The networks it learns with, if any, and what they are given for a state. */
  networks(): NetworkInfo[] {
    return [];
  }
  perceive(_state: Obs): Input {
    return [];
  }
  /** Its replay buffer, if it has one. */
  readonly memory: ReplayBuffer<Transition<Obs>> | null = null;
}

/** The epsilon-greedy policy of one row of Q; tied best actions share the greedy mass. */
export function epsilonGreedy(q: Float64Array, eps: number): Float64Array {
  let best = -Infinity;
  for (const v of q) best = Math.max(best, v);
  let ties = 0;
  for (const v of q) if (v === best) ties++;
  return q.map((v) => eps / q.length + (v === best ? (1 - eps) / ties : 0));
}

/**
 * An agent backed by a Q table and an epsilon-greedy behaviour policy.
 * Most control algorithms only differ in how they update Q, so the table,
 * the exploration and V = max_a Q live here.
 */
export class TabularAgent extends Agent {
  Q: Float64Array[];

  constructor(nStates: number, nActions: number, params: Params, seed?: number) {
    super(nStates, nActions, params, seed);
    this.Q = Array.from({ length: nStates }, () => new Float64Array(nActions));
  }

  get gamma() {
    return this.params.gamma;
  }
  get alpha() {
    return this.params.alpha;
  }
  get epsilon() {
    return this.params.epsilon;
  }

  /**
   * Keep the numbers of an update that is about to happen, only the first of a step.
   * It changes nothing of what the agent learns.
   */
  protected note(state: number, action: number, next: number | null, n: Record<string, number>, rewards?: number[]): void {
    if (!this.explain || this.lastUpdate) return;
    const { alpha, gamma } = this;
    const from = n.from ?? this.Q[state][action];
    this.lastUpdate = { state, action, next, rewards, n: { alpha, gamma, from, error: n.target - from, to: from + alpha * (n.target - from), ...n } };
  }

  /** argmax_a Q(s, a), ties broken at random: all zeros at the start must not mean "always up". */
  greedyAction(state: number): number {
    return argmaxRandom(this.Q[state], this.rng);
  }

  act(state: number, greedy = false): number {
    if (!greedy && this.rng.random() < this.epsilon) return this.rng.int(this.nActions);
    return this.greedyAction(state);
  }

  /** pi(.|s) of the epsilon-greedy policy. */
  actionProbs(state: number): Float64Array {
    return epsilonGreedy(this.Q[state], this.epsilon);
  }

  values(): Float64Array {
    return Float64Array.from(this.Q, (q) => Math.max(...q));
  }

  policy(): Float64Array[] {
    return this.Q.map((_, s) => this.actionProbs(s));
  }

  qValues(): Float64Array[] {
    return this.Q;
  }
}

/**
 * An agent that computes its policy from the known model P (Dynamic Programming).
 * `planStep` does one unit of work and returns the largest change in V,
 * which the trainer uses to detect convergence.
 */
export abstract class PlanningAgent extends Agent {
  readonly env: GridEnv;
  V: Float64Array;
  /** The values the last sweep started from. */
  before: Float64Array;
  pi: Float64Array[];

  constructor(env: GridEnv, params: Params, seed?: number) {
    super(env.nStates, env.nActions, params, seed);
    this.env = env;
    this.V = this.before = new Float64Array(env.nStates);
    this.pi = Array.from({ length: env.nStates }, () => new Float64Array(env.nActions).fill(1 / env.nActions));
  }

  get gamma() {
    return this.params.gamma;
  }

  abstract planStep(): number;

  act(state: number, greedy = false): number {
    const probs = this.pi[state];
    if (greedy) return argmaxRandom(probs, this.rng);
    return this.rng.categorical(probs);
  }

  values(): Float64Array {
    return this.V;
  }

  policy(): Float64Array[] {
    return this.pi;
  }

  qValues(): Float64Array[] {
    return this.qFromV(this.V);
  }

  /** One-step lookahead: Q(s,a) = sum over outcomes of p * (r + gamma * V(s') * (not done)). */
  qFromV(V: Float64Array): Float64Array[] {
    const gamma = this.gamma;
    return this.env.P.map((actions) =>
      Float64Array.from(actions, (outcomes) => {
        let q = 0;
        for (const o of outcomes) q += o.p * (o.reward + (o.done ? 0 : gamma * V[o.next]));
        return q;
      }),
    );
  }
}

/** The deterministic greedy policy of Q, splitting probability evenly among (near) ties. */
export function greedyPolicy(Q: Float64Array[]): Float64Array[] {
  return Q.map((q) => {
    const best = Math.max(...q);
    const isBest = Array.from(q, (v) => Math.abs(v - best) <= 1e-8 + 1e-5 * Math.abs(best));
    const n = isBest.filter(Boolean).length;
    return Float64Array.from(isBest, (b) => (b ? 1 / n : 0));
  });
}
