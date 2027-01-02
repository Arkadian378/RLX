/** Every mission can be reached, and the ones that ask to change something cannot be reached without. */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { runTestbed, BanditTestbed, UCB } from '@/rl/algorithms/bandits';
import { runBias } from '@/rl/algorithms/maximization';
import { PROBLEMS, samplingError } from '@/rl/algorithms/off_policy';
import { averageError } from '@/rl/algorithms/prediction';
import type { Params } from '@/rl/agent';
import { CONTROL_PRESETS, ControlTrainer, makeControl } from '@/rl/control';
import { makeTeamEnv } from '@/rl/chase';
import { CHASE_PRESETS, TEAM_PRESETS, makeEnv } from '@/rl/envs';
import { Milestone } from '@/rl/milestone';
import { ALGORITHMS, LESSONS, controlParams, defaultParams, getAlgorithm, makeAgent, makeControlAgent, makeTeamAgent } from '@/rl/registry';
import { TeamTrainer } from '@/rl/team';
import { Trainer, type TrainLoop } from '@/rl/trainer';
import { MISSIONS, inLab } from './missions';

/** What a visitor would change, where the sliders have to move. */
const SOLUTIONS: Record<string, Params> = {
  policy_evaluation: { gamma: 0.5 },
  value_iteration: { gamma: 0.9 },
  q_learning: { epsilon: 0 },
  expected_sarsa: { alpha: 1 },
  n_step_sarsa: { alpha: 0.5, epsilon: 0.02 },
  dyna_q: { planningSteps: 50, epsilon: 0.02, alpha: 0.5 },
  prioritized_sweeping: { epsilon: 0.02 },
};
/** Not within this many episodes with the sliders untouched. */
const NOT_BY_ITSELF = ['policy_evaluation', 'value_iteration', 'q_learning', 'dyna_q'];

function trainerOf(id: string, world: string, changed: Params, seed: number): [TrainLoop, Params] {
  const info = getAlgorithm(id)!;
  if (CONTROL_PRESETS.some((p) => p.id === world)) {
    const env = makeControl(world, seed, info.control!.continuous);
    const params = { ...controlParams(info, world), ...changed };
    return [new ControlTrainer(env, makeControlAgent(id, env, params, seed)), params];
  }
  const params = { ...defaultParams(info), ...changed };
  const team = [...TEAM_PRESETS, ...CHASE_PRESETS].find((p) => p.id === world);
  if (team) {
    const env = makeTeamEnv(team.config, seed);
    return [new TeamTrainer(env, makeTeamAgent(id, env, params, seed)), params];
  }
  const env = makeEnv(world, seed);
  return [new Trainer(env, makeAgent(id, env, params, seed), seed), params];
}

function reached(id: string, changed: Params, seed: number, episodes: number): number | null {
  const mission = MISSIONS[id];
  assert.ok(inLab(mission));
  const [trainer, params] = trainerOf(id, mission.world, changed, seed);
  const milestone = new Milestone(mission.goal);
  trainer.onEpisode = () => milestone.check(trainer, params);
  for (let e = 0; e < episodes && milestone.reachedAt === null && !trainer.done; e++) trainer.runEpisodes(1);
  return milestone.reachedAt;
}

it('every lesson has a mission, and every mission a lesson', () => {
  assert.deepEqual(Object.keys(MISSIONS).sort(), LESSONS.map((l) => l.id).sort());
});

describe('missions of the grid and continuous labs', () => {
  for (const { id } of ALGORITHMS.filter((a) => inLab(MISSIONS[a.id]))) {
    it(`${id} can be done`, () => {
      assert.ok([0, 1, 2].some((seed) => reached(id, SOLUTIONS[id] ?? {}, seed, 1500) !== null));
    });
  }
  for (const id of NOT_BY_ITSELF) {
    it(`${id} asks for a change`, () => assert.equal(reached(id, {}, 0, 300), null));
  }
  it('Dyna-Q never finds the shortcut that Dyna-Q+ finds', () => {
    const mission = MISSIONS.dyna_q_plus;
    assert.ok(inLab(mission));
    const [trainer] = trainerOf('dyna_q', mission.world, {}, 0);
    const milestone = new Milestone(mission.goal);
    trainer.onEpisode = () => milestone.check(trainer);
    trainer.runEpisodes(1000);
    assert.equal(milestone.reachedAt, null);
  });
});

describe('missions of the other labs', () => {
  it('bandits: UCB with a smaller bonus passes 90%, with the one at the start it does not', () => {
    const late = (c: number) => {
      let best = 0;
      for (let i = 0; i < 200; i++) {
        const { optimal } = runTestbed(new UCB(10, { c }, 7919 * i + 1), new BanditTestbed(10, 100_000 + i), 1000);
        best += optimal.slice(-100).reduce((a, b) => a + b, 0) / 200;
      }
      return best;
    };
    assert.ok(late(1) > 90);
    assert.ok(late(2) < 90);
  });
  it('TD(0): a smaller step goes under 0.04, the one at the start does not', () => {
    const end = (alpha: number) => averageError('td', alpha, 5, 100, 100)[100];
    assert.ok(end(0.04) < 0.04 && end(0.1) > 0.04);
  });
  it('off-policy: a behaviour closer to the target goes under 0.1, the one at the start does not', () => {
    const off = (b: number) => samplingError(PROBLEMS[0], b, 1000, 100).ordinary[999];
    assert.ok(off(0.9) < 0.1 && off(0.5) > 0.1);
  });
  it('the bias: more actions fool Q-learning and not its double', () => {
    const left = (double: boolean, arms: number) => runBias(double, { alpha: 0.1, epsilon: 0.1, arms }, 300, 600).wentLeft.slice(-50).reduce((a, b) => a + b, 0) / 50;
    assert.ok(left(false, 50) >= 50 && left(true, 50) <= 15 && left(false, 10) < 50);
  });
});

it('a goal with a limit on a parameter does not count the episodes below it', () => {
  const [trainer] = trainerOf('q_learning', 'cliffwalking', { epsilon: 0 }, 0);
  const honest = new Milestone({ mean: -14, keep: { epsilon: 0.1 } });
  trainer.onEpisode = () => honest.check(trainer, { epsilon: 0 });
  trainer.runEpisodes(300);
  assert.equal(honest.reachedAt, null);
});
