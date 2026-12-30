/**
 * Episodic semi-gradient SARSA with tile coding (S&B 10.1 and 9.5.4).
 *
 * The state is a few real numbers, so there is no row of a table to update.
 * Tile coding lays several grids over the state space, each shifted a little: a
 * state is described by the one tile it falls in, in every grid. The value is
 * linear in those tiles, that is, just the sum of their weights:
 *
 *     q(s, a, w) = sum of w[a][tile] over the active tiles
 *
 * and SARSA moves the weights along the gradient, which is 1 on those tiles:
 *
 *     w <- w + alpha / tilings * [ r + gamma * q(s', a', w) - q(s, a, w) ]
 *
 * States that share tiles share what they learn. With lambda > 0 the tiles seen
 * lately keep a trace, as in SARSA(lambda) with replacing traces (S&B 12.7).
 */
import { epsilonGreedy, type Params, type Transition } from '../agent';
import type { ControlAgent, ControlEnv } from '../control';
import { largest } from '../nn';
import { Rng, argmaxRandom } from '../random';

/** Several grids over a box, each moved by a fraction of a tile. */
export class TileCoder {
  /** Tiles in all the grids together. */
  readonly size: number;

  constructor(
    private readonly env: Pick<ControlEnv, 'dims'>,
    readonly tilings: number,
    readonly bins: number,
  ) {
    this.size = tilings * (bins + 1) ** env.dims.length;
  }

  /** The active tile of every grid. */
  tiles(s: ArrayLike<number>): number[] {
    const { env, tilings, bins } = this;
    const out: number[] = [];
    for (let k = 0; k < tilings; k++) {
      let index = 0;
      env.dims.forEach(({ lo, hi }, d) => {
        // Moving each grid by 1, 3, 5... in the different directions covers the space better than along the diagonal.
        const shift = ((k * (2 * d + 1)) % tilings) / tilings;
        const x = ((s[d] - lo) / (hi - lo)) * bins + shift;
        index = index * (bins + 1) + Math.max(0, Math.min(bins, Math.floor(x)));
      });
      out.push(k * (bins + 1) ** env.dims.length + index);
    }
    return out;
  }
}

const FADED = 0.01;

export class SemiGradientSarsa implements ControlAgent {
  readonly coder: TileCoder;
  /** One weight per action and tile. */
  readonly w: Float64Array[];
  readonly rng: Rng;
  /** Steps are cheap: no need to look at the clock after each. */
  readonly quick = true;
  /** How eligible each weight still is, as action * size + tile. */
  private trace = new Map<number, number>();
  private next: number | null = null;

  constructor(
    env: ControlEnv,
    readonly params: Params,
    seed?: number,
  ) {
    this.rng = new Rng(seed);
    this.coder = new TileCoder(env, Math.round(params.tilings), Math.round(params.bins));
    this.w = env.actions.map(() => new Float64Array(this.coder.size));
  }

  /** q(s, ., w). */
  q(s: ArrayLike<number>): Float64Array {
    const tiles = this.coder.tiles(s);
    return Float64Array.from(this.w, (w) => tiles.reduce((sum, i) => sum + w[i], 0));
  }

  beginEpisode(): void {
    this.next = null;
    this.trace.clear();
  }

  act(s: Float64Array, greedy = false): number {
    if (!greedy && this.next !== null) {
      const a = this.next;
      this.next = null;
      return a;
    }
    if (!greedy && this.rng.random() < this.params.epsilon) return this.rng.int(this.w.length);
    return argmaxRandom(this.q(s), this.rng);
  }

  observe({ state, action, reward, next, terminated }: Transition<Float64Array>): void {
    const { gamma, alpha, lambda } = this.params;
    const tiles = this.coder.tiles(state);
    let delta = reward - tiles.reduce((sum, i) => sum + this.w[action][i], 0);
    if (!terminated) {
      this.next = this.act(next); // the action it will really take
      delta += gamma * this.q(next)[this.next];
    }
    const { size, tilings } = this.coder;
    for (const i of tiles) this.trace.set(action * size + i, 1);
    const step = (alpha / tilings) * delta;
    for (const [key, e] of this.trace) {
      this.w[Math.floor(key / size)][key % size] += step * e;
      const faded = e * gamma * lambda;
      if (faded < FADED) this.trace.delete(key);
      else this.trace.set(key, faded);
    }
  }

  endEpisode(): void {}

  valueAt(s: Float64Array): number {
    return largest(this.q(s));
  }

  policyAt(s: Float64Array): Float64Array {
    return epsilonGreedy(this.q(s), this.params.epsilon);
  }
}
