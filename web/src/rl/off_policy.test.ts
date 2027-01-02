import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { ImportanceSampler, PROBLEMS, samplingError } from './algorithms/off_policy';
import { ALL_LEGS, Triad, type Legs } from './algorithms/triad';
import { makeEnv } from './envs';
import { Rng } from './random';
import { makeAgent } from './registry';
import { Trainer } from './trainer';

const [loop, blackjack] = PROBLEMS;

describe('importance sampling (S&B 5.5)', () => {
  it('finds the value of the blackjack state of Example 5.4, both ways', () => {
    const s = new ImportanceSampler(blackjack, 0.5, new Rng(0));
    for (let i = 0; i < 400_000; i++) s.episode();
    assert.ok(Math.abs(s.ordinary - blackjack.truth) < 0.015, String(s.ordinary));
    assert.ok(Math.abs(s.weighted - blackjack.truth) < 0.015, String(s.weighted));
  });
  it('weighted is the steadier of the two at first', () => {
    const { ordinary, weighted } = samplingError(blackjack, 0.5, 20, 400);
    assert.ok(weighted[9] < ordinary[9]);
  });
  it('in the loop of Example 5.5 the weighted one is right as soon as an episode counts', () => {
    const s = new ImportanceSampler(loop, 0.5, new Rng(1));
    while (!s.episode().rho);
    assert.equal(s.weighted, 1);
  });
  it('there the ordinary one is far off, unless the behaviour is close to the target', () => {
    const off = (b: number) => samplingError(loop, b, 1000, 100).ordinary[999];
    assert.ok(off(0.5) > 0.3 && off(0.9) < 0.1, `${off(0.5)} ${off(0.9)}`);
  });
  it('the control method learns the shortest path from a behaviour that explores a lot', () => {
    for (const seed of [0, 1, 2]) {
      const env = makeEnv('gridworld', seed);
      const trainer = new Trainer(env, makeAgent('off_policy_mc', env, {}, seed), seed);
      trainer.runEpisodes(500);
      assert.equal(trainer.rollout().ret, 3);
    }
  });
});

describe("the deadly triad, in Baird's counterexample (S&B 11.2)", () => {
  const P = { alpha: 0.01, beta: 0.05, gamma: 0.99 };
  const peak = (legs: Partial<Legs>, steps: number, corrected = false, alpha = P.alpha) => {
    const t = new Triad({ ...ALL_LEGS, ...legs }, { ...P, alpha }, corrected, 0);
    let most = 0;
    for (let i = 0; i < steps; i++) {
      t.step();
      most = Math.max(most, t.size);
    }
    return most;
  };
  it('all three together explode', () => assert.ok(peak({}, 3000) > 1000));
  for (const leg of ['approximation', 'bootstrapping', 'offPolicy'] as const) {
    it(`without ${leg} nothing does`, () => assert.ok(peak({ [leg]: false }, 20_000) < 13));
  }
  it('TDC keeps all three and stays calm, with the step sizes of the book', () => assert.ok(peak({}, 20_000, true, 0.005) < 13));
  it('a table starts from the same values', () => {
    const [a, b] = [true, false].map((approximation) => new Triad({ ...ALL_LEGS, approximation }, P).values);
    assert.deepEqual(a, b);
  });
});
