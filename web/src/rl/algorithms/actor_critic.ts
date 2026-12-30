/**
 * What REINFORCE, A2C and PPO share: an actor, the policy pi(a|s; theta), and a
 * critic, the value V(s; w). They only differ in how they train the two.
 */
import { Agent, type NetworkInfo, type Params } from '../agent';
import { ACTIONS, type GridEnv } from '../grid';
import { HIDDEN, MLP, softmax, type Features } from '../nn';
import { argmaxRandom } from '../random';
import { cellFeatures, cellNames } from './dqn';

export abstract class ActorCritic extends Agent {
  readonly actor: MLP;
  readonly critic: MLP;
  protected readonly x: Features[];
  private readonly inputs: string[];

  constructor(env: GridEnv, params: Params, seed?: number) {
    super(env.nStates, env.nActions, params, seed);
    this.x = Array.from({ length: env.nStates }, (_, s) => cellFeatures(env, s));
    this.inputs = cellNames(env);
    this.actor = new MLP([env.rows + env.cols, ...HIDDEN, env.nActions], this.rng);
    this.critic = new MLP([env.rows + env.cols, ...HIDDEN, 1], this.rng);
  }

  /** pi(.|s). */
  probs(state: number): Float64Array {
    return softmax(this.actor.forward(this.x[state]));
  }

  V(state: number): number {
    return this.critic.forward(this.x[state])[0];
  }

  /** The policy is random by itself: it explores by sampling, until it is sure. */
  act(state: number, greedy = false): number {
    const pi = this.probs(state);
    return greedy ? argmaxRandom(pi, this.rng) : this.rng.categorical(pi);
  }

  networks(): NetworkInfo[] {
    return [
      { name: 'policy', net: this.actor, inputs: this.inputs, outputs: [...ACTIONS] },
      { name: 'critic', net: this.critic, inputs: this.inputs, outputs: ['V'] },
    ];
  }

  perceive(state: number): Features {
    return this.x[state];
  }

  values(): Float64Array {
    return Float64Array.from(this.x, (_, s) => this.V(s));
  }

  policy(): Float64Array[] {
    return this.x.map((_, s) => this.probs(s));
  }
}
