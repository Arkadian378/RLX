/**
 * A learning curve that never outgrows the page.
 *
 * A table trains at hundreds of thousands of episodes per second: keeping (and
 * drawing) every return would fill the memory in minutes. A Curve keeps at most
 * MAX_BUCKETS means instead. Each one covers `size` episodes in a row; when
 * there is no room left, neighbours merge in pairs and `size` doubles. So the
 * first few hundred episodes are exact, and later the whole story is still
 * there, only coarser.
 */
export const MAX_BUCKETS = 640;
const RECENT = 100;

export class Curve {
  /** How many values were pushed. */
  length = 0;
  last: number | undefined;
  /** Values in each finished bucket. */
  size = 1;
  private means: number[] = [];
  // The bucket being filled.
  private sum = 0;
  private filled = 0;
  // The last RECENT values, as they came.
  private ring = new Float64Array(RECENT);

  static of(values: readonly number[]): Curve {
    const c = new Curve();
    for (const v of values) c.push(v);
    return c;
  }

  push(value: number): void {
    this.ring[this.length % RECENT] = value;
    this.length++;
    this.last = value;
    this.sum += value;
    if (++this.filled < this.size) return;
    this.means.push(this.sum / this.size);
    this.sum = this.filled = 0;
    if (this.means.length < MAX_BUCKETS) return;
    for (let i = 0; i < MAX_BUCKETS / 2; i++) this.means[i] = (this.means[2 * i] + this.means[2 * i + 1]) / 2;
    this.means.length = MAX_BUCKETS / 2;
    this.size *= 2;
  }

  /** The curve as points: x is the middle of the bucket, counting episodes from 0. */
  points(): { x: number; y: number }[] {
    const out = this.means.map((y, i) => ({ x: (i + 0.5) * this.size - 0.5, y }));
    if (this.filled) out.push({ x: this.means.length * this.size + (this.filled - 1) / 2, y: this.sum / this.filled });
    return out;
  }

  /** Mean of the last `n` values (100 at most). */
  recent(n = RECENT): number {
    const k = Math.min(n, RECENT, this.length);
    let sum = 0;
    for (let i = 1; i <= k; i++) sum += this.ring[(this.length - i) % RECENT];
    return k ? sum / k : NaN;
  }
}
