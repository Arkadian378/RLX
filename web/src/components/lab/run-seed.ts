/**
 * One run of an experiment, start to end, without a page: what a worker does.
 *
 * It is a file of its own so that the worker does not import study.ts, which
 * creates the workers: with that circle the production build never ends.
 */
import type { Params } from '@/rl/agent';
import { ControlTrainer, makeControl } from '@/rl/control';
import { GridEnv } from '@/rl/grid';
import { getAlgorithm, makeAgent, makeControlAgent, makeTeamAgent } from '@/rl/registry';
import { makeTeamEnv } from '@/rl/chase';
import { TeamTrainer } from '@/rl/team';
import { Trainer, type TrainLoop } from '@/rl/trainer';
import type { WorldConfig } from './engine';

/** Points per curve: more episodes than this are averaged in groups. */
const POINTS = 100;

export interface Job {
  /** Which curve of the study it belongs to. */
  group: number;
  algo: string;
  params: Params;
  /** A grid, or the name of a continuous world. */
  world: WorldConfig | string;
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
  const info = getAlgorithm(algo);
  let trainer: TrainLoop;
  if (typeof world === 'string') {
    const env = makeControl(world, seed, info?.control?.continuous);
    trainer = new ControlTrainer(env, makeControlAgent(algo, env, params, seed));
  } else if (info?.kind === 'team') {
    const { layout, rewards, maxSteps, chase } = world;
    const env = makeTeamEnv({ layout, rewards, maxSteps, chase }, seed);
    trainer = new TeamTrainer(env, makeTeamAgent(algo, env, params, seed));
  } else {
    const env = new GridEnv(world, seed);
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
