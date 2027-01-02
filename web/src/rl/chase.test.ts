import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { SelfPlay, tournament } from './algorithms/self_play';
import { ChaseEnv, makeTeamEnv, roleOf } from './chase';
import { CHASE_PRESETS, getPreset } from './envs';
import { ALGORITHMS, defaultParams, fitsChase, getAlgorithm, makeTeamAgent } from './registry';
import { TeamTrainer } from './team';

const [UP, RIGHT, , LEFT, STAY] = [0, 1, 2, 3, 4];
const world = (layout: string[]) => new ChaseEnv({ layout, rewards: { step: -0.05, goal: 1 }, maxSteps: 10, chase: true });
const put = (env: ChaseEnv, cells: number[]) => {
  env.cells = cells;
  return env;
};

describe('the chase', () => {
  const corridor = ['S.S.S'];
  it('the prey is caught when a hunter reaches it, and when they run into each other', () => {
    for (const [cells, actions] of [
      [[0, 1, 2], [STAY, RIGHT, STAY]],
      [[0, 1, 2], [STAY, RIGHT, LEFT]],
    ]) {
      const { rewards, terminated } = put(world(corridor), cells).step(actions);
      assert.ok(terminated);
      assert.deepEqual(rewards, [1, 1, -1]);
    }
  });
  it('hunters do not share a cell, and what they pay the prey gets', () => {
    const env = put(world(corridor), [0, 1, 4]);
    const { rewards, terminated } = env.step([RIGHT, STAY, STAY]);
    assert.deepEqual(env.cells, [0, 1, 4]);
    assert.ok(!terminated);
    assert.deepEqual(rewards, [-0.05, -0.05, 0.05]);
  });
  it('a prey that lasts long enough gets away', () => {
    const env = put(world(['S.#.S']), [0, 4]);
    for (let t = 1; t < 10; t++) assert.ok(!env.step([UP, STAY]).truncated);
    assert.ok(env.step([UP, STAY]).truncated);
  });
  it('the prey never starts next to a hunter, nor in a wall', () => {
    for (const { config } of CHASE_PRESETS) {
      const env = makeTeamEnv(config, 4);
      for (let i = 0; i < 300; i++) {
        env.reset();
        const [r, c] = env.grid.toCell(env.cells[env.nAgents - 1]);
        assert.notEqual(env.grid.layout[r][c], '#');
        for (const h of env.starts.slice(0, -1)) {
          const [r2, c2] = env.grid.toCell(h);
          assert.ok(Math.abs(r - r2) + Math.abs(c - c2) >= 3);
        }
      }
    }
  });
  it('everybody has a name, and only who can be alone against others lives here', () => {
    const env = makeTeamEnv(getPreset('courtyard')!.config);
    assert.deepEqual([0, 1, 2].map((i) => roleOf(env, i)), ['hunter 1', 'hunter 2', 'prey']);
    assert.deepEqual(ALGORITHMS.filter((a) => fitsChase(a, true)).map((a) => a.id), ['independent_learners', 'self_play']);
    assert.ok(!fitsChase(getAlgorithm('self_play'), false));
  });
});

describe('self-play', () => {
  const env = makeTeamEnv(getPreset('courtyard')!.config, 0);
  const agent = makeTeamAgent('self_play', env, defaultParams(getAlgorithm('self_play')!), 0) as SelfPlay;
  const trainer = new TeamTrainer(env, agent);
  trainer.runEpisodes(4200);

  it('keeps its past versions, further and further apart', () => assert.deepEqual(agent.versions.map((v) => v.episode), [0, 125, 250, 500, 1000, 2000, 4000]));

  it('each side gets better against the opponent it started with', () => {
    const all = agent.versions;
    const last = all.length - 1;
    const beginners = tournament(agent, env, all, 200, 0);
    const experts = tournament(agent, env, all, 200, last);
    assert.ok(experts[0] > 0.85, `the hunters of today catch the first prey ${experts[0]}`);
    assert.ok(beginners[last] < beginners[0] - 0.3, `the first hunters catch the prey of today ${beginners[last]}, and ${beginners[0]} at the start`);
  });

  it('a stored version does not change any more, and an old side does not learn', () => {
    const before = JSON.stringify([...agent.versions[2].prey]);
    agent.params.past = 1;
    trainer.runEpisodes(1); // the next episode is against a ghost
    const side = agent.ghost!.side;
    const table = () => JSON.stringify([...agent.tables[side === 'prey' ? 2 : 0]]);
    const was = table();
    for (let i = 0; i < 5; i++) if (!trainer.step()) assert.equal(table(), was);
    assert.equal(JSON.stringify([...agent.versions[2].prey]), before);
  });
});
