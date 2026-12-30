/**
 * DQN (Mnih et al. 2015) and Double DQN (van Hasselt et al. 2016).
 *
 * Q-learning where Q is a neural network. One update now moves the value of
 * every state at once, so two things keep it stable:
 *
 *     replay buffer    learn from random past steps, not from the last few in a row;
 *     target network   theta^-, an old copy of the weights, computes the targets,
 *                      so they do not move at every update.
 *
 * On a random minibatch of past steps (s, a, r, s'), go down the gradient of
 *
 *     ( r + gamma * max_a' Q(s', a'; theta^-) - Q(s, a; theta) )^2
 *
 * As in the paper, the error is clipped to [-1, 1] inside the gradient. The
 * exploration rate is a constant here (a slider) instead of slowly going down.
 */
import { Agent, epsilonGreedy, type NetworkInfo, type Params, type Transition } from '../agent';
import { ACTIONS, type GridEnv } from '../grid';
import { HIDDEN, MLP, ReplayBuffer, largest, type Features } from '../nn';
import { argmaxRandom } from '../random';

/** What a network sees of a cell: its row and its column. Cells of the same row share weights, so learning spreads. */
export const cellFeatures = (env: GridEnv, state: number): Features => {
  const [row, col] = env.toCell(state);
  return [row, env.rows + col];
};

/** The names of those inputs. */
export const cellNames = (env: GridEnv): string[] => [
  ...Array.from({ length: env.rows }, (_, r) => `row ${r}`),
  ...Array.from({ length: env.cols }, (_, c) => `column ${c}`),
];

const CAPACITY = 10_000;
export const clip = (x: number, limit: number) => Math.max(-limit, Math.min(limit, x));

export class DQN extends Agent {
  readonly net: MLP;
  readonly target: MLP;
  readonly memory = new ReplayBuffer<Transition>(CAPACITY);
  protected readonly x: Features[];
  private readonly inputs: string[];
  private updates = 0;

  constructor(env: GridEnv, params: Params, seed?: number) {
    super(env.nStates, env.nActions, params, seed);
    this.x = Array.from({ length: env.nStates }, (_, s) => cellFeatures(env, s));
    this.inputs = cellNames(env);
    const sizes = [env.rows + env.cols, ...HIDDEN, env.nActions];
    this.net = new MLP(sizes, this.rng);
    this.target = new MLP(sizes, this.rng);
    this.target.copyFrom(this.net);
  }

  act(state: number, greedy = false): number {
    if (!greedy && this.rng.random() < this.params.epsilon) return this.rng.int(this.nActions);
    return argmaxRandom(this.net.forward(this.x[state]), this.rng);
  }

  observe(t: Transition): void {
    this.memory.push(t);
    const batch = Math.round(this.params.batch);
    if (this.memory.size < batch) return;

    for (const { state, action, reward, next, terminated } of this.memory.sample(batch, this.rng)) {
      const y = reward + this.params.gamma * (terminated ? 0 : this.future(next));
      const error = this.net.forward(this.x[state])[action] - y;
      const dQ = new Float64Array(this.nActions); // only the action taken has an error
      dQ[action] = clip(error, 1) / batch;
      this.net.backward(dQ);
    }
    this.net.step(this.params.lr);

    if (++this.updates % Math.round(this.params.targetEvery) === 0) this.target.copyFrom(this.net);
  }

  /** The guess of the future inside the target: the best action, according to the old weights. */
  protected future(next: number): number {
    return largest(this.target.forward(this.x[next]));
  }

  qValues(): Float64Array[] {
    return this.x.map((x) => this.net.forward(x));
  }

  values(): Float64Array {
    return Float64Array.from(this.qValues(), largest);
  }

  networks(): NetworkInfo[] {
    const names = { inputs: this.inputs, outputs: [...ACTIONS] };
    return [
      { name: 'Q', net: this.net, ...names },
      { name: 'Q target', net: this.target, ...names },
    ];
  }

  perceive(state: number): Features {
    return this.x[state];
  }

  policy(): Float64Array[] {
    return this.qValues().map((q) => epsilonGreedy(q, this.params.epsilon));
  }
}

/**
 * The max of noisy estimates is too high on average: DQN is optimistic.
 * Double DQN splits the two jobs of the max. The current network picks the
 * action, the target network says what it is worth:
 *
 *     r + gamma * Q(s', argmax_a' Q(s', a'; theta); theta^-)
 */
export class DoubleDQN extends DQN {
  protected future(next: number): number {
    const best = argmaxRandom(this.net.forward(this.x[next]), this.rng);
    return this.target.forward(this.x[next])[best];
  }
}
