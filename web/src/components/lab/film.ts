/**
 * The film of a training: what the agent believed after each episode, so the
 * page can go back in time. Learning is fast at first and slow later, so the
 * frames are too: one per episode at the start, then further and further apart.
 * A million episodes fit in about two hundred frames.
 */
import type { Beliefs } from './engine';

const EVERY_EPISODE = 60;
const GROWTH = 1.07;

/** What one agent believed at one moment, copied. */
interface Still {
  V: Float64Array;
  pi: Float64Array[];
  Q: Float64Array[] | null;
}

export interface Frame {
  /** Episodes (or sweeps) finished by then. */
  count: number;
  /** One per agent of the team; a single agent has one. */
  stills: Still[];
  /** The path of the episode that had just ended, one per agent. */
  trails: number[][];
  /** The weights of its networks, in the order the agent lists them. */
  weights: Float32Array[];
}

export class Film<F extends { count: number }> {
  readonly frames: F[] = [];
  private next = 0;

  /** Called after every episode; `shoot` is only called when a frame is due. */
  record(count: number, shoot: () => Omit<F, 'count'>): void {
    if (count < this.next) return;
    this.frames.push({ count, ...shoot() } as F);
    this.next = count < EVERY_EPISODE ? count + 1 : Math.ceil(count * GROWTH);
  }

  /** The last frame at or before `count`. */
  at(count: number): F {
    let lo = 0;
    let hi = this.frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.frames[mid].count <= count) lo = mid;
      else hi = mid - 1;
    }
    return this.frames[lo];
  }
}

export const still = (b: Beliefs): Still => ({
  V: b.values().slice(),
  pi: b.policy().map((row) => row.slice()),
  Q: b.qValues()?.map((row) => row.slice()) ?? null,
});

export const beliefsIn = ({ V, pi, Q }: Still): Beliefs => ({ values: () => V, policy: () => pi, qValues: () => Q });
