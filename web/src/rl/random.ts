/**
 * A small seeded random number generator.
 *
 * `Math.random` cannot be seeded, and a seed is what makes a run repeatable:
 * same seed, same episodes, same learning curve. The generator is sfc32
 * (Small Fast Counter), seeded through splitmix32 so that nearby seeds such as
 * 0 and 1 still give unrelated streams.
 */
export class Rng {
  private a: number;
  private b: number;
  private c: number;
  private d: number;
  private spareNormal: number | null = null;

  constructor(seed: number = Date.now()) {
    let s = seed >>> 0;
    const next = () => {
      s = (s + 0x9e3779b9) >>> 0;
      let z = s;
      z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
      z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
      return (z ^ (z >>> 16)) >>> 0;
    };
    this.a = next();
    this.b = next();
    this.c = next();
    this.d = next();
    for (let i = 0; i < 12; i++) this.random(); // warm up
  }

  /** Uniform in [0, 1). */
  random(): number {
    const t = (((this.a + this.b) >>> 0) + this.d) >>> 0;
    this.d = (this.d + 1) >>> 0;
    this.a = this.b ^ (this.b >>> 9);
    this.b = (this.c + (this.c << 3)) >>> 0;
    this.c = ((this.c << 21) | (this.c >>> 11)) >>> 0;
    this.c = (this.c + t) >>> 0;
    return t / 4294967296;
  }

  /** Uniform integer in [0, n). */
  int(n: number): number {
    return Math.floor(this.random() * n);
  }

  /** A uniformly chosen element. */
  pick<T>(items: readonly T[]): T {
    return items[this.int(items.length)];
  }

  /** An index drawn with the given probabilities (they should sum to 1). */
  categorical(probs: ArrayLike<number>): number {
    let u = this.random();
    for (let i = 0; i < probs.length; i++) {
      u -= probs[i];
      if (u < 0) return i;
    }
    // Rounding can leave u a hair above 0: fall back to the last possible index.
    for (let i = probs.length - 1; i >= 0; i--) if (probs[i] > 0) return i;
    return probs.length - 1;
  }

  /** Standard normal sample (Box-Muller, two at a time). */
  normal(mean = 0, std = 1): number {
    if (this.spareNormal !== null) {
      const z = this.spareNormal;
      this.spareNormal = null;
      return mean + std * z;
    }
    let u = 0;
    while (u === 0) u = this.random();
    const v = this.random();
    const r = Math.sqrt(-2 * Math.log(u));
    this.spareNormal = r * Math.sin(2 * Math.PI * v);
    return mean + std * r * Math.cos(2 * Math.PI * v);
  }
}

/** Index of the largest value, ties broken at random (not always the first). */
export function argmaxRandom(values: ArrayLike<number>, rng: Rng): number {
  let best = -Infinity;
  let count = 0;
  let chosen = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v > best) {
      best = v;
      count = 1;
      chosen = i;
    } else if (v === best) {
      // Reservoir sampling: each tied index ends up chosen with probability 1/count.
      count++;
      if (rng.int(count) === 0) chosen = i;
    }
  }
  return chosen;
}
