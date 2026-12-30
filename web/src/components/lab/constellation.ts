/**
 * A network as a graph that arranges itself, like the graph view of a
 * notebook: units push each other away, strong weights pull theirs together.
 * As the weights change the graph moves, so what learns together ends up
 * close. Here are the forces; NetworkView draws the result.
 */
import type { MLP } from '@/rl/nn';

/** Strongest incoming weights drawn for each unit. */
const PER_UNIT = 3;

export interface Edge {
  /** Indices of the two units. */
  a: number;
  b: number;
  /** Where its weight is in theta. */
  w: number;
}

export type Shape = 'layers' | 'free';

const hash = (i: number) => {
  const x = Math.sin(i * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
};

export class Constellation {
  readonly n: number;
  /** Layer of each unit: 0 for the inputs. */
  readonly layer: Int32Array;
  /** Index of the first unit of each layer. */
  readonly first: number[] = [];
  readonly at: Float32Array;
  edges: Edge[] = [];
  /** The unit being dragged, which the forces leave alone. */
  held = -1;
  /** How much everything still moves; dragging and learning warm it up. */
  heat = 1;
  private readonly v: Float32Array;

  constructor(readonly sizes: readonly number[]) {
    this.n = sizes.reduce((a, b) => a + b, 0);
    this.layer = new Int32Array(this.n);
    this.at = new Float32Array(this.n * 3);
    this.v = new Float32Array(this.n * 3);
    let i = 0;
    sizes.forEach((size, l) => {
      this.first.push(i);
      for (let k = 0; k < size; k++, i++) {
        // A sunflower on a disc: even from the first frame.
        const r = 0.34 * Math.sqrt(k + 0.5);
        const angle = k * 2.39996 + l;
        this.layer[i] = l;
        this.at.set([this.anchor(l) + (hash(i) - 0.5) * 0.5, r * Math.sin(angle), r * Math.cos(angle)], i * 3);
      }
    });
  }

  /** Where a layer sits when the network is laid out from left to right. */
  private anchor(l: number): number {
    return (l - (this.sizes.length - 1) / 2) * 2.7;
  }

  /** Let everything move more freely again, for a while. */
  warm(heat: number): void {
    this.heat = Math.max(this.heat, heat);
  }

  /** Take a unit in hand (-1: let go). */
  hold(unit: number): void {
    this.held = unit;
  }

  drag(x: number, y: number, z: number): void {
    this.at.set([x, y, z], 3 * this.held);
    this.warm(0.6);
  }

  /** Choose the edges worth drawing: the strongest weights into every unit. */
  link(net: MLP, theta: ArrayLike<number>): void {
    this.edges = [];
    net.layers.forEach(({ nIn, nOut, W }, l) => {
      for (let j = 0; j < nOut; j++) {
        const best: { i: number; w: number; size: number }[] = [];
        for (let i = 0; i < nIn; i++) {
          const w = W + i * nOut + j;
          const size = Math.abs(theta[w]);
          if (best.length === PER_UNIT && size <= best[PER_UNIT - 1].size) continue;
          best.push({ i, w, size });
          best.sort((x, y) => y.size - x.size);
          best.length = Math.min(best.length, PER_UNIT);
        }
        for (const { i, w } of best) this.edges.push({ a: this.first[l] + i, b: this.first[l + 1] + j, w });
      }
    });
  }

  /** One step of the forces. */
  step(theta: ArrayLike<number>, shape: Shape): void {
    const { n, at, v, layer, edges, heat } = this;
    const push = shape === 'free' ? 0.011 : 0.007;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = at[3 * i] - at[3 * j];
        const dy = at[3 * i + 1] - at[3 * j + 1];
        const dz = at[3 * i + 2] - at[3 * j + 2];
        const f = (push * heat) / (dx * dx + dy * dy + dz * dz + 0.05);
        if (f < 0.0004 * heat) continue;
        v[3 * i] += dx * f;
        v[3 * i + 1] += dy * f;
        v[3 * i + 2] += dz * f;
        v[3 * j] -= dx * f;
        v[3 * j + 1] -= dy * f;
        v[3 * j + 2] -= dz * f;
      }
    }
    let strongest = 1e-9;
    for (const e of edges) strongest = Math.max(strongest, Math.abs(theta[e.w]));
    for (const { a, b, w } of edges) {
      const pull = heat * 0.02 * Math.min(1, (2 * Math.abs(theta[w])) / strongest);
      for (let k = 0; k < 3; k++) {
        if (k === 0 && shape === 'layers') continue; // there the layers decide left and right
        const f = (at[3 * b + k] - at[3 * a + k]) * pull;
        v[3 * a + k] += f;
        v[3 * b + k] -= f;
      }
    }
    for (let i = 0; i < n; i++) {
      const home = shape === 'layers' ? this.anchor(layer[i]) : 0;
      v[3 * i] += (home - at[3 * i]) * (shape === 'layers' ? 0.06 : 0.016 * heat);
      v[3 * i + 1] -= at[3 * i + 1] * 0.016 * heat;
      v[3 * i + 2] -= at[3 * i + 2] * 0.016 * heat;
      for (let k = 0; k < 3; k++) {
        v[3 * i + k] *= 0.82;
        if (i !== this.held) at[3 * i + k] += Math.max(-0.4, Math.min(0.4, v[3 * i + k]));
      }
    }
    this.heat = Math.max(0.15, this.heat * 0.995);
  }
}
