import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { ALGORITHMS, controlParams, defaultParams, getAlgorithm } from '@/rl/registry';
import { worldFromPreset } from './engine';
import { runSeed } from './run-seed';
import { mean, sweepValues } from './study';

describe('studies over many seeds', () => {
  const job = { group: 0, algo: 'q_learning', params: defaultParams(getAlgorithm('q_learning')!), world: worldFromPreset('cliffwalking'), episodes: 250, seed: 1 };

  it('repeat exactly with the same seed, and differ with another', () => {
    assert.deepEqual(runSeed(job), runSeed(job));
    assert.notDeepEqual(runSeed(job).curve, runSeed({ ...job, seed: 2 }).curve);
    assert.equal(runSeed(job).curve.length, 100);
    assert.equal(runSeed({ ...job, episodes: 30 }).curve.length, 30);
  });

  it('show what the book shows on the cliff: SARSA earns more than Q-learning while learning', () => {
    const online = (algo: string) => mean([1, 2, 3, 4, 5].flatMap((seed) => runSeed({ ...job, algo, seed }).curve.slice(50)));
    assert.ok(online('sarsa') > online('q_learning') + 5);
  });

  it('run in the continuous worlds too, each agent with the actions it has', () => {
    for (const algo of ['semi_gradient_sarsa', 'sac']) {
      const job = { group: 0, algo, params: controlParams(getAlgorithm(algo)!, 'pendulum'), world: 'pendulum', episodes: 4, seed: 1 };
      const { curve } = runSeed(job);
      assert.equal(curve.length, 4);
      assert.ok(curve.every((r) => r < 0), algo);
      assert.deepEqual(runSeed(job).curve, curve);
    }
  });

  it('sweep inside the range of every slider', () => {
    for (const { params } of ALGORITHMS)
      for (const spec of params) {
        const values = sweepValues(spec);
        assert.ok(values.length >= 2, spec.key);
        assert.ok(values.every((v, i) => v >= spec.min && v <= spec.max && (i === 0 || v > values[i - 1])), `${spec.key}: ${values}`);
      }
  });
});
