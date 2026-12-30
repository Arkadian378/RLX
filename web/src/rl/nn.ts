/**
 * A small neural network, written out: what the deep and multi-agent methods
 * use where the tabular ones have a table.
 *
 *     h = relu(W x + b)   for every hidden layer
 *     y = W h + b         for the output
 *
 * `forward` computes y; `backward` takes dLoss/dy and adds dLoss/dW and
 * dLoss/db to `grad` (backpropagation); `step` moves the weights with Adam.
 * A test compares the gradients with finite differences.
 *
 * On a grid the inputs are features that are on or off ("row 3", "column 5"),
 * given as the list of those that are on: W x is then just a sum of a few columns
 * of W. In continuous worlds they are plain numbers, given as a Float64Array.
 */
import type { Rng } from './random';

/** Indices of the inputs that are 1; all the others are 0. */
export type Features = readonly number[];
/** The input of a network: which features are on, or all the numbers. */
export type Input = Features | Float64Array;

interface Layer {
  nIn: number;
  nOut: number;
  /** Where its weights (nOut per input, one input after the other) and biases start in `theta`. */
  W: number;
  b: number;
}

/** Hidden layers shared by every agent: small enough to train on the page, big enough for a 16x16 grid. */
export const HIDDEN = [32, 32];

export class MLP {
  readonly layers: Layer[] = [];
  /** All the weights and biases, one after the other. */
  theta: Float64Array;
  /** dLoss/dtheta, summed over the `backward` calls since the last `step`. */
  grad: Float64Array;

  // What the last `forward` computed: `backward` needs it.
  private x: Input = [];
  private out: Float64Array[];
  /** dLoss/d(output of each layer), reused by every `backward`. */
  private d: Float64Array[];

  // Adam: running means of the gradient and of its square.
  private m: Float64Array;
  private v: Float64Array;
  private t = 0;

  /** `sizes` = [inputs, ...hidden, outputs]. */
  constructor(
    readonly sizes: readonly number[],
    rng: Rng,
  ) {
    let n = 0;
    for (let l = 0; l + 1 < sizes.length; l++) {
      const [nIn, nOut] = [sizes[l], sizes[l + 1]];
      this.layers.push({ nIn, nOut, W: n, b: n + nIn * nOut });
      n += nIn * nOut + nOut;
    }
    this.theta = new Float64Array(n);
    this.grad = new Float64Array(n);
    this.m = new Float64Array(n);
    this.v = new Float64Array(n);
    this.out = this.layers.map((l) => new Float64Array(l.nOut));
    this.d = this.layers.map((l) => new Float64Array(l.nOut));

    this.layers.forEach(({ nIn, nOut, W }, l) => {
      // He initialisation. The last layer starts close to 0: values start near 0, policies near uniform.
      // (The first layer sees only a few active inputs, so its scale does not depend on how many there are.)
      const last = l === this.layers.length - 1;
      const std = last ? 0.01 : l === 0 ? 1 : Math.sqrt(2 / nIn);
      for (let i = 0; i < nIn * nOut; i++) this.theta[W + i] = rng.normal(0, std);
    });
  }

  forward(x: Input): Float64Array {
    this.x = x;
    const { theta, layers } = this;
    for (let l = 0; l < layers.length; l++) {
      const { nOut, W, b } = layers[l];
      const y = this.out[l];
      for (let j = 0; j < nOut; j++) y[j] = theta[b + j];
      if (l === 0) {
        if (x instanceof Float64Array) this.weigh(x, l, y);
        else for (const i of x) for (let j = 0, w = W + i * nOut; j < nOut; j++) y[j] += theta[w + j];
      } else this.weigh(this.out[l - 1], l, y);
      if (l < layers.length - 1) for (let j = 0; j < nOut; j++) if (y[j] < 0) y[j] = 0; // relu
    }
    return new Float64Array(this.out[layers.length - 1]);
  }

  /** y += W h, for the weights of layer l. */
  private weigh(h: Float64Array, l: number, y: Float64Array): void {
    const { nIn, nOut, W } = this.layers[l];
    const { theta } = this;
    for (let i = 0; i < nIn; i++) {
      const hi = h[i];
      if (hi === 0) continue;
      for (let j = 0, w = W + i * nOut; j < nOut; j++) y[j] += theta[w + j] * hi;
    }
  }

  /**
   * Backpropagate dLoss/dy through the last `forward`, adding to `grad`. When the
   * input was a list of numbers, returns dLoss/dx too: a network can feed another.
   */
  backward(dy: ArrayLike<number>): Float64Array | null {
    const { theta, grad, layers } = this;
    this.d[layers.length - 1].set(dy);
    for (let l = layers.length - 1; l >= 0; l--) {
      const { nIn, nOut, W, b } = layers[l];
      const d = this.d[l];
      for (let j = 0; j < nOut; j++) grad[b + j] += d[j];
      if (l === 0 && !(this.x instanceof Float64Array)) {
        for (const i of this.x) for (let j = 0, w = W + i * nOut; j < nOut; j++) grad[w + j] += d[j];
        return null;
      }
      const h = l === 0 ? (this.x as Float64Array) : this.out[l - 1];
      const dh = l === 0 ? new Float64Array(nIn) : this.d[l - 1];
      for (let i = 0; i < nIn; i++) {
        const hi = h[i];
        dh[i] = 0;
        if (hi === 0 && l > 0) continue; // relu is off: no gradient through this unit
        let sum = 0;
        for (let j = 0, w = W + i * nOut; j < nOut; j++) {
          grad[w + j] += d[j] * hi;
          sum += d[j] * theta[w + j];
        }
        dh[i] = sum;
      }
      if (l === 0) return dh;
    }
    return null;
  }

  /** One Adam step down the gradient (Kingma & Ba 2015), then forget the gradient. */
  step(lr: number, maxNorm = 10): void {
    const { theta, grad, m, v } = this;
    let norm = 0;
    for (let i = 0; i < grad.length; i++) norm += grad[i] * grad[i];
    const clip = Math.min(1, maxNorm / (Math.sqrt(norm) + 1e-12)); // one wild batch must not wreck the weights
    const [beta1, beta2] = [0.9, 0.999];
    this.t++;
    const scale = (lr * Math.sqrt(1 - beta2 ** this.t)) / (1 - beta1 ** this.t);
    for (let i = 0; i < theta.length; i++) {
      const g = grad[i] * clip;
      m[i] = beta1 * m[i] + (1 - beta1) * g;
      v[i] = beta2 * v[i] + (1 - beta2) * g * g;
      theta[i] -= (scale * m[i]) / (Math.sqrt(v[i]) + 1e-8);
    }
    grad.fill(0);
  }

  /** What every layer gave in the last `forward`: how much each unit is on. For the pictures. */
  get units(): readonly Float64Array[] {
    return this.out;
  }

  copyFrom(other: MLP): void {
    this.theta.set(other.theta);
  }
}

/** pi(a) proportional to exp(logit a). */
export function softmax(logits: ArrayLike<number>): Float64Array {
  const p = new Float64Array(logits);
  const top = largest(p);
  let sum = 0;
  for (let a = 0; a < p.length; a++) sum += p[a] = Math.exp(p[a] - top); // minus the largest: exp cannot overflow
  for (let a = 0; a < p.length; a++) p[a] /= sum;
  return p;
}

/** max_a q[a]. */
export function largest(q: Float64Array): number {
  let best = -Infinity;
  for (let a = 0; a < q.length; a++) if (q[a] > best) best = q[a];
  return best;
}

/**
 * The gradient of a policy loss with respect to the logits of a softmax policy.
 *
 *     loss = -weight * ln pi(a) - beta * H(pi)
 *
 * `weight` says how much more likely action a should become (the return, or the
 * advantage); the entropy H, times beta, keeps the policy from settling too early.
 */
export function policyGradient(pi: Float64Array, a: number, weight: number, beta = 0): Float64Array {
  let H = 0;
  for (const p of pi) if (p > 0) H -= p * Math.log(p);
  // d ln pi(a) / dz_b = 1[a = b] - pi(b);   dH / dz_b = -pi(b) * (ln pi(b) + H)
  return pi.map((p, b) => -weight * ((b === a ? 1 : 0) - p) + beta * (p > 0 ? p * (Math.log(p) + H) : 0));
}

/** The last `capacity` things that happened; the oldest are overwritten. */
export class ReplayBuffer<T> {
  private items: T[] = [];
  private at = 0;
  /** The last minibatch drawn, for the pictures. */
  drawn: T[] = [];

  constructor(readonly capacity: number) {}

  get size() {
    return this.items.length;
  }

  push(item: T): void {
    this.items[this.at] = item;
    this.at = (this.at + 1) % this.capacity;
  }

  /** Everything it holds, in no useful order. */
  get all(): readonly T[] {
    return this.items;
  }

  /** `n` items, uniformly at random (with replacement). */
  sample(n: number, rng: Rng): T[] {
    return (this.drawn = Array.from({ length: n }, () => this.items[rng.int(this.items.length)]));
  }
}

/**
 * Generalised advantage estimation (Schulman et al. 2016), walking backwards:
 *
 *     delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
 *     A_t     = delta_t + gamma * lambda * A_{t+1}
 *
 * lambda = 0 is the one-step TD error; lambda = 1 is the return minus V(s_t).
 * `end` marks the last step of an episode: nothing after it belongs to it.
 */
export function gae(
  steps: readonly { reward: number; v: number; vNext: number; terminated: boolean; end: boolean }[],
  gamma: number,
  lambda: number,
): Float64Array {
  const A = new Float64Array(steps.length);
  let next = 0;
  for (let t = steps.length - 1; t >= 0; t--) {
    const { reward, v, vNext, terminated, end } = steps[t];
    const delta = reward + gamma * (terminated ? 0 : vNext) - v;
    next = delta + gamma * lambda * (end ? 0 : next);
    A[t] = next;
  }
  return A;
}

/** Mean 0, standard deviation 1: the usual trick that makes one learning rate fit every reward scale. */
export function normalised(xs: Float64Array): Float64Array {
  const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
  const std = Math.sqrt(xs.reduce((a, b) => a + (b - mean) ** 2, 0) / xs.length);
  return xs.map((x) => (x - mean) / (std + 1e-8));
}

/** 0 ... n-1 in random order. */
export function shuffled(n: number, rng: Rng): number[] {
  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = rng.int(i + 1);
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}
