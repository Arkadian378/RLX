import assert from 'node:assert/strict';
import { it } from 'node:test';
import { linkOf, paramsIn } from './link-values';

it('the numbers of a link are kept in range, and nonsense is dropped', () => {
  const q = new URLSearchParams('alpha=7&c=2&epsilon=banana&seed=&other=1');
  assert.deepEqual(paramsIn(q, { alpha: [0, 1], c: [0, 5], epsilon: [0, 1], seed: [0, 9] }), { alpha: 1, c: 2 });
});

it('a link has only what differs from the defaults', () => {
  assert.equal(linkOf({ alpha: 0.1, c: 3, w: 'two_step' }, { alpha: 0.1, c: 2 }), 'c=3&w=two_step');
});
