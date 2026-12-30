/**
 * Many runs of the same experiment. One run is mostly luck; the mean of thirty,
 * with its spread, says something about the method.
 *
 * `runSeed` is one of those runs, start to end, without a page: the workers
 * call it (see study.worker.ts), `Study` hands out the seeds and collects the
 * curves as they arrive.
 */
import type { Params } from '@/rl/agent';
import { GridEnv } from '@/rl/grid';
import { getAlgorithm, makeAgent, makeTeamAgent, type ParamSpec } from '@/rl/registry';
import { TeamEnv, TeamTrainer } from '@/rl/team';
import { Trainer } from '@/rl/trainer';
import type { WorldConfig } from './engine';

/** Points per curve: more episodes than this are averaged in groups. */
const POINTS = 100;

export interface Job {
  /** Which curve of the study it belongs to. */
  group: number;
  algo: string;
  params: Params;
  world: WorldConfig;
  episodes: number;
  seed: number;
}

export interface Result {
  group: number;
  seed: number;
  /** Mean return of each group of episodes. */
  curve: number[];
}

export function runSeed({ group, algo, params, world, episodes, seed }: Job): Result {
  const { layout, rewards, slip, maxSteps } = world;
  const team = getAlgorithm(algo)?.kind === 'team';
  let trainer: Trainer | TeamTrainer;
  if (team) {
    const env = new TeamEnv({ layout, rewards, maxSteps });
    trainer = new TeamTrainer(env, makeTeamAgent(algo, env, params, seed));
  } else {
    const env = new GridEnv({ layout, rewards, slip, maxSteps }, seed);
    trainer = new Trainer(env, makeAgent(algo, env, params, seed), seed);
  }
  const n = Math.min(POINTS, episodes);
  const curve: number[] = [];
  for (let k = 0, done = 0; k < n; k++) {
    const upTo = Math.round(((k + 1) * episodes) / n);
    let sum = 0;
    for (let i = done; i < upTo; i++) {
      trainer.runEpisodes(1);
      sum += trainer.returns.last ?? 0;
    }
    curve.push(sum / (upTo - done));
    done = upTo;
  }
  return { group, seed, curve };
}

/** The values a sweep tries: spread over the slider, evenly in the scale it uses. */
export function sweepValues(spec: ParamSpec, count = 11): number[] {
  const { min, max } = spec;
  const whole = spec.step >= 1;
  const geometric = spec.log || (whole && max >= 16);
  const from = geometric ? Math.max(min, spec.log ? min : 1) : min;
  const values = Array.from({ length: count }, (_, i) => {
    const f = i / (count - 1);
    const v = geometric ? from * (max / from) ** f : from + (max - from) * f;
    return whole ? Math.round(v) : Number(v.toPrecision(3));
  });
  if (geometric && min < from) values.unshift(min);
  return [...new Set(values)];
}

export const mean = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
export const deviation = (xs: readonly number[]) => {
  const m = mean(xs);
  return Math.sqrt(mean(xs.map((x) => (x - m) ** 2)));
};

/** Runs jobs on every core but one, and says when a curve arrives. */
export class Study {
  readonly results: Result[] = [];
  private workers: Worker[] = [];
  private queue: Job[];
  private readonly started = performance.now();
  /** Milliseconds from the first run to the last, once done. */
  took = Infinity;
  stopped = false;

  constructor(
    readonly jobs: readonly Job[],
    private readonly onChange: () => void,
  ) {
    this.queue = [...jobs];
    const n = Math.min(jobs.length, 8, Math.max(1, (navigator.hardwareConcurrency || 4) - 1));
    for (let i = 0; i < n; i++) {
      const worker = new Worker(new URL('./study.worker.ts', import.meta.url), { type: 'module' });
      worker.onmessage = (e: MessageEvent<Result>) => {
        this.results.push(e.data);
        this.feed(worker);
        if (this.done) {
          this.took = performance.now() - this.started;
          this.stop();
        }
        this.onChange();
      };
      this.workers.push(worker);
      this.feed(worker);
    }
  }

  private feed(worker: Worker) {
    const job = this.queue.shift();
    if (job) worker.postMessage(job);
  }

  get done(): boolean {
    return this.results.length === this.jobs.length;
  }

  /** The curves of one group, in the order they arrived. */
  curves(group: number): number[][] {
    return this.results.filter((r) => r.group === group).map((r) => r.curve);
  }

  stop() {
    this.stopped = true;
    for (const w of this.workers) w.terminate();
    this.workers = [];
    this.queue = [];
  }
}
