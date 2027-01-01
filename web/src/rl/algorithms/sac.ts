/**
 * Soft Actor-Critic (Haarnoja et al. 2018), for actions that are numbers.
 *
 * It learns from a replay buffer, like DQN, and it is paid for staying random:
 * the temperature alpha says how much one unit of entropy is worth in reward.
 *
 *     critics   Q1 and Q2 go toward  r + gamma * ( min(Q1^-, Q2^-)(s', a') - alpha * ln pi(a'|s') )
 *               with a' drawn from the policy now; the min is the cure for the
 *               optimism of the max, as in Double DQN;
 *     actor     goes up              min(Q1, Q2)(s, a) - alpha * ln pi(a|s)
 *
 * The actor can follow the slope of Q with respect to the action because the
 * action is a smooth function of the network and of some noise:
 *
 *     a = tanh(mu(s) + sigma(s) * noise)        always inside (-1, 1)
 */
import { Agent, type NetworkInfo, type Obs, type Params, type Transition } from '../agent';
import type { ControlEnv } from '../control';
import { HIDDEN, MLP, ReplayBuffer, type Input } from '../nn';
import { Senses } from '../senses';

const CAPACITY = 20_000;
/** How much of the critics flows into their slow copies at every update. */
const TAU = 0.01;
/** Random steps before learning starts: the buffer needs something in it. */
const WARMUP = 300;
const [NARROW, WIDE] = [-4, 1];

export class SAC extends Agent {
  readonly actor: MLP;
  readonly critics: [MLP, MLP];
  readonly targets: [MLP, MLP];
  readonly memory = new ReplayBuffer<Transition<Obs>>(CAPACITY);
  private readonly senses: Senses;

  constructor(env: ControlEnv, params: Params, seed?: number) {
    const senses = new Senses(env);
    super(0, 1, params, seed);
    this.senses = senses;
    const n = senses.inputs.length;
    const critic = () => new MLP([n + 1, ...HIDDEN, 1], this.rng);
    this.actor = new MLP([n, ...HIDDEN, 2], this.rng);
    this.critics = [critic(), critic()];
    this.targets = [critic(), critic()];
    this.targets.forEach((t, i) => t.copyFrom(this.critics[i]));
  }

  /** An action of the policy, with what its gradient needs. */
  private draw(x: Input, noise: number) {
    const [mu, width] = this.actor.forward(x);
    const ln = Math.max(NARROW, Math.min(WIDE, width));
    const sigma = Math.exp(ln);
    const a = Math.tanh(mu + sigma * noise);
    // The density of the bell curve, corrected for the squeeze of the tanh.
    const lnPi = -0.5 * noise * noise - ln - 0.5 * Math.log(2 * Math.PI) - Math.log(1 - a * a + 1e-6);
    return { a, lnPi, sigma, free: ln === width };
  }

  act(state: Obs, greedy = false): number {
    if (!greedy && this.memory.size < WARMUP) return 2 * this.rng.random() - 1;
    return this.draw(this.senses.of(state), greedy ? 0 : this.rng.normal()).a;
  }

  observe(t: Transition<Obs>): void {
    this.memory.push(t);
    if (this.memory.size < WARMUP) return;
    const { gamma, lr, temperature } = this.params;
    const batch = this.memory.sample(Math.round(this.params.batch), this.rng);
    const n = batch.length;

    for (const { state, action, reward, next, terminated } of batch) {
      const then = this.draw(this.senses.of(next), this.rng.normal());
      const after = join(this.senses.of(next), then.a);
      const future = Math.min(this.targets[0].forward(after)[0], this.targets[1].forward(after)[0]) - temperature * then.lnPi;
      const y = reward + (terminated ? 0 : gamma * future);
      const now = join(this.senses.of(state), action);
      for (const critic of this.critics) critic.backward([(critic.forward(now)[0] - y) / n]);
    }
    for (const critic of this.critics) critic.step(lr);

    for (const { state } of batch) {
      const x = this.senses.of(state);
      const noise = this.rng.normal();
      const { a, sigma, free } = this.draw(x, noise);
      const at = join(x, a);
      const [q1, q2] = this.critics.map((c) => c.forward(at)[0]);
      const slope = this.critics[q1 <= q2 ? 0 : 1].backward([1])!.at(-1)!; // dQ/da
      // d/du of alpha * ln pi - Q, where a = tanh(u): through u pass both the centre and the width.
      const du = temperature * 2 * a - slope * (1 - a * a);
      this.actor.backward([du / n, free ? (du * sigma * noise - temperature) / n : 0]);
    }
    this.actor.step(lr);
    // That pass through the critics was only to read a slope: nothing for them to learn.
    for (const critic of this.critics) critic.grad.fill(0);

    this.targets.forEach((target, i) => {
      const { theta } = this.critics[i];
      for (let k = 0; k < theta.length; k++) target.theta[k] += TAU * (theta[k] - target.theta[k]);
    });
  }

  /** What the critics expect from the centre of the policy. */
  valueAt(state: Obs): number {
    const x = this.senses.of(state);
    const at = join(x, this.draw(x, 0).a);
    return Math.min(this.critics[0].forward(at)[0], this.critics[1].forward(at)[0]);
  }

  networks(): NetworkInfo[] {
    const { inputs } = this.senses;
    // A critic reads the action too: in the pictures, the one the policy would take.
    return [{ name: 'policy', net: this.actor, inputs, outputs: ['centre', 'width'] }];
  }

  perceive(state: Obs): Input {
    return this.senses.of(state);
  }

  // It lives only where there are no cells to paint.
  values(): Float64Array {
    return new Float64Array(0);
  }
  policy(): Float64Array[] {
    return [];
  }
}

/** The state with the action after it: what a critic reads. */
function join(x: Input, a: number): Float64Array {
  const out = new Float64Array(x.length + 1);
  out.set(x);
  out[x.length] = a;
  return out;
}
