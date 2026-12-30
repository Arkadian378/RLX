/**
 * Every algorithm learns, and learns what the book says it should.
 * The same checks as `python/tests/test_algorithms_learn.py`: hand-worked
 * examples, exact equivalences, and results from Sutton & Barto.
 */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { TabularAgent } from './agent';
import { BanditTestbed, EpsilonGreedy, GradientBandit, UCB, runTestbed, type BanditAgent } from './algorithms/bandits';
import { MonteCarloControl } from './algorithms/mc';
import type { TreeNode } from './algorithms/mcts';
import { MuZero } from './algorithms/muzero';
import { NStepSarsa } from './algorithms/nstep';
import { SarsaLambda } from './algorithms/traces';
import { ExpectedSarsa, QLearning, Sarsa } from './algorithms/td';
import { makeEnv } from './envs';
import { GridEnv } from './grid';
import { ALGORITHMS, makeAgent } from './registry';
import { Trainer } from './trainer';

const close = (got: number, want: number, what = 'value') =>
  assert.ok(Math.abs(got - want) < 1e-9, `${what}: got ${got}, want ${want}`);

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

function trained(algo: string, envId: string, episodes: number, params = {}, seed = 0) {
  const env = makeEnv(envId, seed);
  const agent = makeAgent(algo, env, params, seed);
  const trainer = new Trainer(env, agent, seed);
  trainer.runEpisodes(episodes);
  return { agent, trainer };
}

describe('learning at all', () => {
  for (const { id } of ALGORITHMS.filter((a) => a.kind === 'online' && !['mcts', 'muzero'].includes(a.id))) {
    it(`${id} finds the shortest path in GridWorld`, () => {
      const { trainer } = trained(id, 'gridworld', 500, { gamma: 0.95 });
      assert.equal(trainer.rollout().ret, 3); // 8 steps: 10 - 7
    });
  }
});

describe('eligibility traces', () => {
  const run = (algo: string, params: object) => (trained(algo, 'cliffwalking', 60, { epsilon: 0.2, alpha: 0.4, ...params }).agent as TabularAgent).Q;

  it('with lambda = 0 are the one-step method, number for number', () => {
    assert.deepEqual(run('sarsa_lambda', { lambda: 0 }), run('sarsa', {}));
  });

  it('teach the whole path at once', () => {
    // 0 -> 1 -> 2 -> end, reward only at the end: every pair gets its share of the one error.
    const agent = new SarsaLambda(3, 2, { gamma: 0.5, alpha: 1, epsilon: 0, lambda: 0.8, replacing: 1 }, 0);
    feed(agent, [[0, 0, 0, 1], [1, 0, 0, 2], [2, 0, 8, 2]]);
    close(agent.Q[2][0], 8);
    close(agent.Q[1][0], 8 * 0.4);
    close(agent.Q[0][0], 8 * 0.4 ** 2);
  });

  it('add up or start again when an action is repeated', () => {
    for (const [replacing, trace] of [[1, 1], [0, 1.5]] as const) {
      const agent = new SarsaLambda(1, 2, { gamma: 1, alpha: 0, epsilon: 0, lambda: 0.5, replacing }, 0);
      const step = { state: 0, action: 0, reward: 0, next: 0, terminated: false, truncated: false };
      agent.beginEpisode(0);
      agent.observe(step);
      agent.observe(step);
      close(agent.E[0][0], trace * 0.5); // already faded once
    }
  });
});

describe('worlds that change', () => {
  const after = (algo: string, world: string, steps: number, seed: number) => {
    const env = makeEnv(world, seed);
    const trainer = new Trainer(env, makeAgent(algo, env, { alpha: 0.5, planningSteps: 20 }, seed), seed);
    while (trainer.totalSteps < steps) trainer.step();
    return trainer.rollout().states.length - 1;
  };
  it('Dyna-Q+ finds the shortcut that Dyna-Q never sees (S&B Example 8.3)', () => {
    const seeds = [0, 1, 2, 3, 4];
    assert.ok(seeds.every((s) => after('dyna_q', 'shortcut', 8000, s) === 16));
    assert.ok(seeds.filter((s) => after('dyna_q_plus', 'shortcut', 8000, s) < 16).length >= 4);
  });
  it('Dyna-Q finds the way round when its path is blocked', () => assert.equal(after('dyna_q', 'blocking', 8000, 0), 16));
});

describe('planning at decision time', () => {
  const steps = (simulations: number) => mean([0, 1, 2, 3, 4, 5].map((seed) => trained('mcts', 'gridworld', 2, { simulations }, seed).trainer.lengths.recent()));
  it('MCTS learns nothing in advance, and thinks better when it thinks longer', () => {
    const [short, long] = [steps(10), steps(400)];
    assert.ok(long < 14 && long < short / 2, `${short} steps with 10 simulations, ${long} with 400`);
  });
});

describe('planning inside a learned model', () => {
  it('MuZero finds the shortest path, and its model knows what the goal is worth', () => {
    const env = makeEnv('gridworld', 5);
    const agent = new MuZero(env, { gamma: 0.95, lr: 1e-3, simulations: 20, c: 1.25, noise: 0.5, batch: 32 }, 5);
    const trainer = new Trainer(env, agent, 5);
    while (trainer.totalSteps < 3500) trainer.step();
    const { ret, states } = trainer.rollout();
    assert.equal(ret, 3);
    const before = states[states.length - 2];
    const last = env.P[before].findIndex(([o]) => o.done);
    const { reward } = agent.imagine(agent.represent(before), last);
    assert.ok(Math.abs(reward - 10) < 2, `imagined a reward of ${reward}, it is 10`);
    // Every node of its tree has a place on the map.
    const places = (n: TreeNode): number[] => [n.state, ...n.edges.flatMap((e) => [...e.next.values()].flatMap(places))];
    assert.ok(places(agent.thought!).every((c) => env.tile(c) !== '#'));
  });
});

/** Play a fixed episode into an agent: steps are [s, a, r, s']. */
function feed(agent: TabularAgent, steps: [number, number, number, number][]) {
  agent.beginEpisode(steps[0][0]);
  steps.forEach(([s, a, r, s2], i) =>
    agent.observe({ state: s, action: a, reward: r, next: s2, terminated: i === steps.length - 1, truncated: false }),
  );
  agent.endEpisode();
}

describe('hand-worked examples', () => {
  it('Monte Carlo updates first visits only', () => {
    // gamma = 0.5, walking back: G_2 = 4, G_1 = 2 + 2 = 4, G_0 = 1 + 2 = 3.
    const agent = new MonteCarloControl(3, 2, { gamma: 0.5, alpha: 0.5, epsilon: 0.1 }, 0);
    feed(agent, [[0, 0, 1, 1], [1, 0, 2, 0], [0, 0, 4, 2]]);
    close(agent.Q[0][0], 0.5 * 3, 'Q(0,0)'); // every-visit would give 2.5
    close(agent.Q[1][0], 0.5 * 4, 'Q(1,0)');
  });

  it('n-step SARSA', () => {
    const agent = new NStepSarsa(3, 2, { gamma: 0.5, alpha: 1, epsilon: 0.1, n: 2 }, 0);
    feed(agent, [[0, 0, 1, 1], [1, 0, 2, 2], [2, 0, 4, 2]]);
    close(agent.Q[0][0], 1 + 0.5 * 2, 'Q(0,0)'); // bootstraps on Q(2, .) = 0
    close(agent.Q[1][0], 2 + 0.5 * 4, 'Q(1,0)'); // the episode ended: no bootstrap
    close(agent.Q[2][0], 4, 'Q(2,0)');
  });

  for (const Cls of [Sarsa, QLearning, ExpectedSarsa]) {
    it(`${Cls.name} bootstraps unless terminated`, () => {
      for (const [terminated, expected] of [[true, 1], [false, 1 + 0.5 * 10]] as const) {
        const agent = new Cls(2, 2, { gamma: 0.5, alpha: 1, epsilon: 0 }, 0);
        agent.Q[1].fill(10);
        agent.beginEpisode(0);
        // `truncated` is the step limit, not the end of the world: keep bootstrapping.
        agent.observe({ state: 0, action: 0, reward: 1, next: 1, terminated, truncated: !terminated });
        close(agent.Q[0][0], expected, `terminated=${terminated}`);
      }
    });
  }

  it('SARSA takes the action it learned from', () => {
    const agent = new Sarsa(2, 4, { gamma: 0.9, alpha: 0.1, epsilon: 1 }, 0); // fully random
    agent.beginEpisode(0);
    for (let i = 0; i < 50; i++) {
      agent.observe({ state: 0, action: 0, reward: 0, next: 1, terminated: false, truncated: false });
      const planned = (agent as unknown as { nextAction: number }).nextAction;
      assert.equal(agent.act(1), planned);
    }
  });
});

describe('exact equivalences', () => {
  const Q = (algo: string, params = {}) =>
    (trained(algo, 'cliffwalking', 200, params).agent as TabularAgent).Q.map((r) => Array.from(r));

  it('1-step n-step SARSA is SARSA', () => {
    assert.deepEqual(Q('n_step_sarsa', { n: 1, alpha: 0.5 }), Q('sarsa'));
  });
  it('greedy Expected SARSA is Q-learning', () => {
    assert.deepEqual(Q('expected_sarsa', { epsilon: 0 }), Q('q_learning', { epsilon: 0 }));
  });
  it('Dyna-Q without planning is Q-learning', () => {
    assert.deepEqual(Q('dyna_q', { planningSteps: 0, gamma: 0.99, alpha: 0.5 }), Q('q_learning'));
  });
});

describe('results from the book', () => {
  it('CliffWalking: SARSA is safe, Q-learning is optimal (Example 6.6)', () => {
    const run = (algo: string) => {
      const { trainer } = trained(algo, 'cliffwalking', 500, { alpha: 0.5 });
      return { greedy: trainer.rollout().ret, online: trainer.returns.recent(100) };
    };
    const sarsa = run('sarsa');
    const q = run('q_learning');
    assert.equal(q.greedy, -13); // right along the edge
    assert.ok(sarsa.greedy < -13 && sarsa.greedy > -100, `SARSA greedy ${sarsa.greedy}`); // away from it
    assert.ok(sarsa.online > q.online, `online SARSA ${sarsa.online} vs Q ${q.online}`); // pays off while exploring
  });

  it('Dyna-Q: planning solves a maze in far fewer real steps (Figure 8.2)', () => {
    const maze = ['.......#G', '..#....#.', 'S.#....#.', '..#......', '.....#...', '.........'];
    const steps = (planningSteps: number) => {
      const env = new GridEnv({ layout: maze, rewards: { step: 0, goal: 1 }, maxSteps: 2000 }, 0);
      const trainer = new Trainer(env, makeAgent('dyna_q', env, { planningSteps }, 0), 0);
      trainer.runEpisodes(10);
      return trainer.lengths.points().slice(1).reduce((sum, { y }) => sum + y, 0);
    };
    const [without, withPlanning] = [steps(0), steps(20)];
    assert.ok(withPlanning < without / 3, `${withPlanning} vs ${without}`);
  });

  it('Policy Iteration needs a handful of iterations, Value Iteration hundreds of sweeps', () => {
    const count = (algo: string) => trained(algo, 'frozenlake8', 1000).trainer.iterations;
    assert.ok(count('policy_iteration') < 10);
    assert.ok(count('value_iteration') > 100);
  });

  it('the 10-armed testbed (Figures 2.2 and 2.4)', () => {
    const testbed = (make: (i: number) => BanditAgent, runs = 50, steps = 1000) => {
      let reward = 0;
      let optimal = 0;
      const n = (runs * steps) / 2;
      for (let i = 0; i < runs; i++) {
        const res = runTestbed(make(i), new BanditTestbed(10, 1000 + i), steps);
        for (let t = steps / 2; t < steps; t++) {
          reward += res.rewards[t] / n;
          optimal += res.optimal[t] / n;
        }
      }
      return { reward, optimal };
    };
    const greedy = testbed((i) => new EpsilonGreedy(10, { epsilon: 0 }, i));
    const eps = testbed((i) => new EpsilonGreedy(10, { epsilon: 0.1 }, i));
    const ucb = testbed((i) => new UCB(10, { c: 2 }, i));
    const grad = testbed((i) => new GradientBandit(10, { alpha: 0.1 }, i));
    const report = JSON.stringify({ greedy, eps, ucb, grad });
    assert.ok(eps.reward > greedy.reward + 0.2, report); // exploring finds better arms
    assert.ok(eps.optimal > 0.65 && greedy.optimal < 0.65, report);
    assert.ok(ucb.reward > eps.reward, report); // and UCB explores more cleverly
    assert.ok(grad.optimal > 0.75, report);
  });

  it('UCB tries every arm first', () => {
    const agent = new UCB(10, { c: 2 }, 0);
    const pulled = Array.from({ length: 10 }, () => {
      const a = agent.act();
      agent.update(a, 0);
      return a;
    });
    assert.deepEqual([...pulled].sort((a, b) => a - b), [...Array(10).keys()]);
  });
});
