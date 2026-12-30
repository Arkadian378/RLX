/** What a sum can represent, what a monotonic mix can, and what neither can (Rashid et al. 2018). */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { QMIX } from './algorithms/qmix';
import { VDN } from './algorithms/vdn';
import { MATRIX_PRESETS, MatrixGame, MatrixTeam, matrixParams } from './matrix';

const learn = (Cls: typeof VDN, id: string, seed: number, games = 1500) => {
  const { tables, choose } = MATRIX_PRESETS.find((p) => p.id === id)!;
  const game = new MatrixGame(tables, choose);
  const team = new MatrixTeam(game, new Cls(game, matrixParams({ gamma: 1, lr: 1e-3, epsilon: 1 }), seed));
  for (let i = 0; i < games; i++) team.play();
  return team;
};

test('the two-step game: QMIX finds the 8, VDN settles for the safe 7', () => {
  for (const seed of [0, 1, 2]) {
    assert.equal(learn(VDN, 'two_step', seed).outcome(), 7);
    assert.equal(learn(QMIX, 'two_step', seed).outcome(), 8);
  }
});

test('VDN draws the best sum it can: table B becomes -1.5, 2.5, 2.5, 6.5', () => {
  const [[a, b], [c, d]] = learn(VDN, 'two_step', 0).table(2);
  for (const [x, y] of [[a, -1.5], [b, 2.5], [c, 2.5], [d, 6.5]]) assert.ok(Math.abs(x - y) < 0.6, `${x} should be near ${y}`);
});

test('QMIX draws table B as it is', () => {
  const learnt = learn(QMIX, 'two_step', 1).table(2).flat();
  [0, 1, 1, 8].forEach((x, i) => assert.ok(Math.abs(learnt[i] - x) < 0.4, `${learnt[i]} should be near ${x}`));
});

test('a plain sum is enough for a plain sum, and neither can draw a table that is not monotonic', () => {
  assert.equal(learn(VDN, 'additive', 0).outcome(), 8);
  const { tables } = MATRIX_PRESETS.find((p) => p.id === 'climb')!;
  for (const Cls of [VDN, QMIX]) {
    const learnt = learn(Cls, 'climb', 0).table(0).flat();
    assert.ok(tables[0].flat().some((x, i) => Math.abs(x - learnt[i]) > 3));
  }
});
