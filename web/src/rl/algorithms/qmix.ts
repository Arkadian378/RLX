/**
 * QMIX (Rashid et al. 2018).
 *
 * VDN can only add the agents' values up. QMIX mixes them with a small network,
 * so how much each one counts can depend on the others and on the state:
 *
 *     Q_tot = w2(s) . elu( W1(s) q + b1(s) ) + b2(s)         q = (Q_1, ..., Q_n)
 *
 * The weights come from another network, the hypernetwork, that reads the full
 * state s. The state is only needed while training; to act, each agent uses its
 * own Q_i. For that to be right, a better Q_i must never make Q_tot worse:
 *
 *     dQ_tot / dQ_i >= 0
 *
 * which is why W1 and w2 go through an absolute value.
 */
import type { NetworkInfo, Params } from '../agent';
import { MLP, type Features } from '../nn';
import type { TeamWorld } from '../team';
import { VDN } from './vdn';

/** Units in the mixing network. */
const EMBED = 8;
const SHIFT = 5;
const elu = (x: number) => (x > 0 ? x : Math.exp(x) - 1);
const dElu = (x: number) => (x > 0 ? 1 : Math.exp(x));

/** The mixing network. Its weights are not parameters: they are the output of `hyper`. */
export class Mixer {
  /** state -> [W1 (a row per agent), b1, w2, b2] */
  readonly hyper: MLP;
  private last: { qs: number[]; out: Float64Array; z: Float64Array } = { qs: [], out: new Float64Array(), z: new Float64Array() };

  constructor(
    readonly nAgents: number,
    stateSize: number,
    rng: ConstructorParameters<typeof MLP>[1],
    shift = SHIFT,
  ) {
    const n = nAgents * EMBED;
    this.hyper = new MLP([stateSize, 32, n + EMBED + EMBED + 1], rng);
    // A smaller shift starts closer to the bend of the elu: less safe, but quicker to stop being a sum.
    // Start as VDN, Q_tot = sum of the Q_i, and learn from there: W1 = 1, w2 averages the units, and b1
    // keeps the elu on its straight side (b2 takes it back). Very negative z would let no gradient through.
    const bias = this.hyper.theta.subarray(this.hyper.layers[1].b);
    bias.fill(1, 0, n);
    bias.fill(shift, n, n + EMBED);
    bias.fill(1 / EMBED, n + EMBED, n + 2 * EMBED);
    bias[n + 2 * EMBED] = -shift;
  }

  forward(qs: number[], state: Features): number {
    const out = this.hyper.forward(state);
    const n = this.nAgents * EMBED;
    const z = new Float64Array(EMBED);
    let total = out[n + 2 * EMBED]; // b2
    for (let k = 0; k < EMBED; k++) {
      z[k] = out[n + k]; // b1
      for (let i = 0; i < this.nAgents; i++) z[k] += Math.abs(out[i * EMBED + k]) * qs[i];
      total += Math.abs(out[n + EMBED + k]) * elu(z[k]);
    }
    this.last = { qs, out, z };
    return total;
  }

  /** Given d = dLoss/dQ_tot: adds the gradient of the hypernetwork, returns dLoss/dQ_i. */
  backward(d: number): number[] {
    const { qs, out, z } = this.last;
    const n = this.nAgents * EMBED;
    const dOut = new Float64Array(out.length);
    const dq = qs.map(() => 0);
    dOut[n + 2 * EMBED] = d;
    for (let k = 0; k < EMBED; k++) {
      const w2 = out[n + EMBED + k];
      dOut[n + EMBED + k] = d * Math.sign(w2) * elu(z[k]);
      const dz = d * Math.abs(w2) * dElu(z[k]);
      dOut[n + k] = dz;
      for (let i = 0; i < this.nAgents; i++) {
        const w1 = out[i * EMBED + k];
        dOut[i * EMBED + k] = dz * Math.sign(w1) * qs[i];
        dq[i] += dz * Math.abs(w1);
      }
    }
    this.hyper.backward(dOut);
    return dq;
  }
}

export class QMIX extends VDN {
  readonly mixer: Mixer;
  readonly targetMixer: Mixer;

  constructor(env: TeamWorld, params: Params, seed?: number) {
    super(env, params, seed);
    this.mixer = new Mixer(env.nAgents, env.stateSize, this.rng, params.shift);
    this.targetMixer = new Mixer(env.nAgents, env.stateSize, this.rng, params.shift);
    this.sync();
  }

  protected mix(qs: number[], state: Features, old: boolean): number {
    return (old ? this.targetMixer : this.mixer).forward(qs, state);
  }

  protected mixBackward(d: number): number[] {
    return this.mixer.backward(d);
  }

  protected sync(): void {
    super.sync();
    this.targetMixer?.hyper.copyFrom(this.mixer.hyper); // not there yet when VDN's constructor calls this
  }

  networks(): NetworkInfo[] {
    const [n, k] = [this.nAgents, EMBED];
    const outputs = [
      ...Array.from({ length: n * k }, (_, j) => `W1: agent ${Math.floor(j / k) + 1} to unit ${(j % k) + 1}`),
      ...Array.from({ length: k }, (_, j) => `b1: unit ${j + 1}`),
      ...Array.from({ length: k }, (_, j) => `w2: unit ${j + 1}`),
      'b2',
    ];
    return [...super.networks(), { name: 'mixer', net: this.mixer.hyper, inputs: this.inputs.state, outputs, of: 'state' }];
  }

  protected stepMixer(): void {
    this.mixer.hyper.step(this.params.lr);
  }
}
