/**
 * Something to reach while training: "a mean return of -20 over 20 episodes, within
 * the first 200". It is checked at the end of every episode, so it does not matter how
 * fast the page trains or how often it draws.
 */
import type { Params } from './agent';
import type { TrainLoop } from './trainer';

export interface Goal {
  /** For a learner: the mean return to reach, over the last `over` episodes. A planner has to converge instead. */
  mean?: number;
  /** Or the mean number of steps of an episode to get down to. */
  steps?: number;
  over?: number;
  /** At most this many episodes, or sweeps. */
  within?: number;
  /** Parameters that may not go below these values: no shortcuts. */
  keep?: Record<string, number>;
}

export const WINDOW = 20;

export class Milestone {
  /** The episode (or sweep) at which it was reached. */
  reachedAt: number | null = null;

  /** The last episode played with a parameter below its limit: the count starts again from there. */
  private cheated = 0;

  constructor(readonly goal: Goal) {}

  /** Look at the training now. Call it at the end of every episode. */
  check(trainer: TrainLoop, params: Params = {}): void {
    if (this.reachedAt !== null || !trainer.count) return;
    const { mean, steps, within = Infinity, keep = {} } = this.goal;
    const over = mean === undefined && steps === undefined ? 0 : (this.goal.over ?? WINDOW);
    if (Object.entries(keep).some(([key, least]) => params[key] < least)) this.cheated = trainer.count;
    if (trainer.count > within || trainer.count - this.cheated < over) return;
    const there =
      steps !== undefined ? trainer.lengths.recent(over) <= steps : mean !== undefined ? trainer.returns.recent(over) >= mean : trainer.converged;
    if (there) this.reachedAt = trainer.count;
  }
}
