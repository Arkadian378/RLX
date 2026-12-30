import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { controlParams, defaultParams, getAlgorithm } from '@/rl/registry';
import { decode, encode, paramsFor, type Shared } from './share';

const plain: Shared = { algo: 'q_learning', params: {}, versusParams: {}, worldId: 'cliffwalking', seed: 0, train: 0 };

describe('links to an experiment', () => {
  it('come back as they left, without the defaults', () => {
    const params = { ...defaultParams(getAlgorithm('q_learning')!), alpha: 0.35 };
    const hash = encode({ ...plain, params, versus: 'sarsa', versusParams: { epsilon: 0.3 }, seed: 7, train: 500, dim: '2d' });
    assert.equal(hash, 'a=q_learning&w=cliffwalking&alpha=0.35&vs=sarsa&vs.epsilon=0.3&seed=7&train=500&view=2d');
    const back = decode('#' + hash)!;
    assert.deepEqual(paramsFor(getAlgorithm('q_learning')!, back.params), { alpha: 0.35 });
    assert.deepEqual(back.versusParams, { epsilon: 0.3 });
    assert.deepEqual([back.algo, back.versus, back.worldId, back.seed, back.train, back.dim], ['q_learning', 'sarsa', 'cliffwalking', 7, 500, '2d']);
  });

  it('carry a world drawn by hand', () => {
    const world = { layout: ['S.#', 'HCG'], rewards: { step: -0.5, goal: 3, hole: -1, cliff: -20 }, slip: 0.25, maxSteps: 80 };
    assert.deepEqual(decode(encode({ ...plain, worldId: 'custom', world }))!.world, world);
  });

  it('carry a continuous world, with only what differs from its own defaults', () => {
    const info = getAlgorithm('ppo')!;
    const hash = encode({ ...plain, algo: 'ppo', worldId: undefined, controlId: 'rocket', params: { ...controlParams(info, 'rocket'), gamma: 0.9 }, train: 50 });
    assert.equal(hash, 'a=ppo&w=rocket&gamma=0.9&train=50');
    const back = decode(hash)!;
    assert.deepEqual([back.controlId, back.worldId, back.algo], ['rocket', undefined, 'ppo']);
  });

  it('ignore nonsense', () => {
    assert.equal(decode(''), null);
    const s = decode('#a=nope&w=mars&map=XX_YY&seed=-4&train=1e99&alpha=banana&vs=bandits')!;
    assert.deepEqual([s.algo, s.versus, s.worldId, s.world, s.seed], [undefined, undefined, undefined, undefined, 0]);
    assert.ok(s.train <= 20_000);
    assert.deepEqual(paramsFor(getAlgorithm('q_learning')!, { alpha: 50, nope: 1 }), { alpha: 1 });
  });
});
