/** Prediction on the random walk (S&B Example 6.2) and maximization bias (Example 6.7). */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { Params } from './agent';
import { runBias } from './algorithms/maximization';
import { Predictor, RandomWalk, averageError } from './algorithms/prediction';
import { DoubleQLearning } from './algorithms/td';

const close = (got: number, want: number) => assert.ok(Math.abs(got - want) < 1e-12, `got ${got}, want ${want}`);

describe('the random walk', () => {
  const episode = [
    { state: 2, reward: 0, next: 3 },
    { state: 3, reward: 0, next: 4 },
    { state: 4, reward: 1, next: null },
  ];

  it('TD(0) learns at every step: after one episode only the last state has moved', () => {
    const td = new Predictor('td', 5, 0.1);
    episode.forEach((s) => td.observe(s));
    assert.deepEqual(td.V.slice(0, 4), [0.5, 0.5, 0.5, 0.5]);
    close(td.V[4], 0.55);
  });

  it('Monte Carlo waits for the end, then moves every state it visited', () => {
    const mc = new Predictor('mc', 5, 0.1);
    mc.observe(episode[0]);
    mc.observe(episode[1]);
    assert.deepEqual(mc.V, [0.5, 0.5, 0.5, 0.5, 0.5]);
    mc.observe(episode[2]);
    for (const s of [2, 3, 4]) close(mc.V[s], 0.55);
  });

  it('the truth is the probability of leaving on the right', () => {
    assert.deepEqual(new RandomWalk(5).truth, [1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6]);
    const walk = new RandomWalk(5, 1);
    let right = 0;
    for (let e = 0; e < 4000; ) {
      const s = walk.step();
      if (s.next === null) [e, right] = [e + 1, right + s.reward];
    }
    assert.ok(Math.abs(right / 4000 - 0.5) < 0.03);
  });

  it('TD beats Monte Carlo over 100 episodes, as in the figure of the book', () => {
    const end = (method: 'td' | 'mc', alpha: number) => averageError(method, alpha, 5, 100, 100)[100];
    const best = (method: 'td' | 'mc', alphas: number[]) => Math.min(...alphas.map((a) => end(method, a)));
    assert.ok(best('td', [0.05, 0.1, 0.15]) < best('mc', [0.01, 0.02, 0.03, 0.04]));
  });
});

describe('maximization bias', () => {
  const params = { alpha: 0.1, epsilon: 0.1, arms: 10 };
  it('Q-learning goes left most of the time at first, Double Q-learning does not', () => {
    const [q, double] = [false, true].map((d) => runBias(d, params, 300, 1000).wentLeft);
    assert.ok(Math.max(...q) > 65 && q[299] > 8);
    assert.ok(double[50] < 25 && double[299] < 10);
  });

  it('with a single action there is no max to fool it', () => {
    const [q, double] = [false, true].map((d) => runBias(d, { ...params, arms: 1 }, 300, 1000).wentLeft[299]);
    assert.ok(Math.abs(q - double) < 6);
  });
});

describe('Double Q-learning', () => {
  it('one table picks the action, the other says what it is worth', () => {
    const agent = new DoubleQLearning(2, 2, { gamma: 1, alpha: 1, epsilon: 0 } as Params, 0);
    // The first table likes action 0 in state 1, the second knows better; and the other way round.
    agent.tables[0][1].set([10, 0]);
    agent.tables[1][1].set([1, 2]);
    agent.observe({ state: 0, action: 0, reward: 0, next: 1, terminated: false, truncated: false });
    const [a, b] = agent.tables.map((t) => t[0][0]);
    assert.ok((a === 1 && b === 0) || (a === 0 && b === 0), `${a} ${b}`);
    assert.equal(agent.Q[0][0], (a + b) / 2);
  });
});
