/**
 * What REINFORCE, A2C and PPO share: an actor, the policy pi(a|s; theta), and a
 * critic, the value V(s; w). They only differ in how they train the two.
 */
import { Agent, type NetworkInfo, type Obs, type Params, type Transition } from '../agent';
import type { ControlEnv } from '../control';
import type { GridEnv } from '../grid';
import { HIDDEN, MLP, softmax, type Input } from '../nn';
import { argmaxRandom } from '../random';
import { Senses } from '../senses';

export abstract class ActorCritic extends Agent {
  readonly actor: MLP;
  readonly critic: MLP;
  protected readonly senses: Senses;
  private readonly outputs: readonly string[];

  /** `outputs`: what the policy network gives. One logit per action, unless a subclass says otherwise. */
  constructor(env: GridEnv | ControlEnv, params: Params, seed?: number, outputs?: readonly string[]) {
    const senses = new Senses(env);
    super(senses.nStates, senses.nActions, params, seed);
    this.senses = senses;
    this.outputs = outputs ?? senses.actions;
    this.actor = new MLP([senses.inputs.length, ...HIDDEN, this.outputs.length], this.rng);
    this.critic = new MLP([senses.inputs.length, ...HIDDEN, 1], this.rng);
  }

  /** Every one of them learns from the steps of the policy itself. */
  abstract observe(t: Transition<Obs>): void;

  /** pi(.|s). */
  probs(state: Obs): Float64Array {
    return softmax(this.actor.forward(this.senses.of(state)));
  }

  V(state: Obs): number {
    return this.critic.forward(this.senses.of(state))[0];
  }

  /** The policy is random by itself: it explores by sampling, until it is sure. */
  act(state: Obs, greedy = false): number {
    const pi = this.probs(state);
    return greedy ? argmaxRandom(pi, this.rng) : this.rng.categorical(pi);
  }

  networks(): NetworkInfo[] {
    const { inputs } = this.senses;
    return [
      { name: 'policy', net: this.actor, inputs, outputs: this.outputs },
      { name: 'critic', net: this.critic, inputs, outputs: ['V'] },
    ];
  }

  perceive(state: Obs): Input {
    return this.senses.of(state);
  }

  valueAt(state: Obs): number {
    return this.V(state);
  }

  values(): Float64Array {
    return Float64Array.from({ length: this.nStates }, (_, s) => this.V(s));
  }

  policy(): Float64Array[] {
    return Array.from({ length: this.nStates }, (_, s) => this.probs(s));
  }
}
