/** The multi-agent world, rule by rule, and every team method learning in it. */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Mixer } from './algorithms/qmix';
import { TEAM_PRESETS, getPreset } from './envs';
import { Rng } from './random';
import { makeTeamAgent } from './registry';
import { SIGHT, TEAM_ACTIONS, TeamEnv, TeamTrainer } from './team';

const [UP, RIGHT, DOWN, LEFT, STAY] = TEAM_ACTIONS.keys();
const world = (layout: string[]) => new TeamEnv({ layout, rewards: { step: -0.1, goal: 1 }, maxSteps: 60 });
const preset = (id: string) => new TeamEnv(getPreset(id)!.config);

/** The best return the team can get, by trying every joint move from every joint state. */
function best(env: TeamEnv): number {
  const { nAgents, nActions } = env;
  const joint = Array.from({ length: nActions ** nAgents }, (_, k) => Array.from({ length: nAgents }, (_, i) => Math.floor(k / nActions ** i) % nActions));
  let frontier = new Map([[env.starts.join(), { cells: env.starts, ret: 0 }]]);
  const seen = new Map<string, number>();
  let top = -Infinity;
  while (frontier.size) {
    const next: typeof frontier = new Map();
    for (const { cells, ret } of frontier.values()) {
      for (const actions of joint) {
        env.cells = [...cells];
        env.t = 0;
        const { rewards, terminated } = env.step(actions);
        const r = ret + rewards.reduce((a, b) => a + b);
        const key = env.cells.join();
        if (terminated) top = Math.max(top, r);
        else if (r > (seen.get(key) ?? -Infinity) + 1e-9) {
          seen.set(key, r);
          next.set(key, { cells: env.cells, ret: r });
        }
      }
    }
    frontier = next;
  }
  env.reset();
  return top;
}

describe('the team world', () => {
  it('nobody shares a cell or swaps places', () => {
    const env = world(['S.S', '#.#', 'G.G']);
    env.step([RIGHT, LEFT]); // both want the middle
    assert.deepEqual(env.cells, [0, 2]);
    env.step([RIGHT, STAY]);
    assert.deepEqual(env.cells, [1, 2]);
    env.step([RIGHT, LEFT]); // swap
    assert.deepEqual(env.cells, [1, 2]);
    env.step([DOWN, LEFT]); // following into a cell that is being left is fine
    assert.deepEqual(env.cells, [4, 1]);
  });

  it('an agent held back holds back the one behind it', () => {
    const env = world(['SSS.', 'GGG.']);
    env.step([RIGHT, RIGHT, STAY]);
    assert.deepEqual(env.cells, [0, 1, 2]);
    env.step([RIGHT, RIGHT, RIGHT]);
    assert.deepEqual(env.cells, [1, 2, 3]);
  });

  it('pays each agent until it is home, then leaves it alone', () => {
    const env = world(['S.S', 'G.G']);
    assert.deepEqual(env.step([DOWN, STAY]), { rewards: [1, -0.1], terminated: false, truncated: false });
    assert.deepEqual(env.step([UP, LEFT]).rewards, [0, -0.1]);
    assert.equal(env.cells[0], env.homes[0]); // it did not move
    env.step([STAY, RIGHT]);
    assert.deepEqual(env.step([STAY, DOWN]), { rewards: [0, 1], terminated: true, truncated: false });
  });

  it('an agent sees the others only when they are close; the state sees everybody', () => {
    const env = world(['S......S', 'G......G']);
    const alone = env.observation(0, [0, SIGHT + 1]);
    assert.equal(alone.length, 2); // its own row and column
    assert.equal(env.observation(0, [0, SIGHT]).length, 3);
    assert.notDeepEqual(env.state([0, SIGHT + 1]), env.state([0, SIGHT + 2]));
    for (const [obs, size] of [[env.observation(1, [0, 1]), env.obsSize], [env.state(), env.stateSize]] as const) assert.ok(Math.max(...obs) < size);
  });
});

describe('the team methods', () => {
  it('QMIX starts as VDN: Q_tot is the sum', () => {
    const got = new Mixer(2, 10, new Rng(0)).forward([0.7, -1.1], [2, 7]);
    assert.ok(Math.abs(got - -0.4) < 0.3, `got ${got}`);
  });

  // [episodes, how far from the best return the greedy team may end]
  const plan: Record<string, [string, number, number][]> = {
    independent_learners: [['switch', 1000, 0.15], ['rushhour', 3000, 0.6]],
    centralised_critics: [['switch', 1000, 0.15], ['rushhour', 1000, 0.6]],
    value_decomposition: [['crossing', 500, 0.15], ['switch', 500, 0.15]],
    qmix: [['crossing', 500, 0.15]],
  };
  const optimum = Object.fromEntries(TEAM_PRESETS.map(({ id }) => [id, best(preset(id))]));
  for (const [algo, worlds] of Object.entries(plan)) {
    for (const [id, episodes, slack] of worlds) {
      it(`${algo} brings everybody home in ${id}`, () => {
        const env = preset(id);
        const trainer = new TeamTrainer(env, makeTeamAgent(algo, env, {}, 0));
        trainer.runEpisodes(episodes);
        const team = trainer.rollout();
        assert.ok(team.every((r) => r.terminated), `return ${team[0].ret}`);
        assert.ok(team[0].ret <= optimum[id] + 1e-9 && team[0].ret >= optimum[id] - slack, `return ${team[0].ret}, best ${optimum[id]}`);
      });
    }
  }
});
