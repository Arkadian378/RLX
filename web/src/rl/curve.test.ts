import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Curve, MAX_BUCKETS } from './curve';

describe('learning curves', () => {
  it('are exact while they are short', () => {
    const c = Curve.of([3, 1, 4, 1, 5]);
    assert.deepEqual(c.points(), [3, 1, 4, 1, 5].map((y, x) => ({ x, y })));
    assert.equal(c.recent(2), 3);
    assert.equal(c.last, 5);
  });

  it('stay small, and keep the mean, however many episodes there are', () => {
    const n = 1_000_003;
    const c = new Curve();
    for (let i = 0; i < n; i++) c.push(i);
    const points = c.points();
    assert.ok(points.length <= MAX_BUCKETS);
    assert.equal(c.length, n);
    assert.equal(c.recent(), n - 1 - 99 / 2);
    // Of the line y = x every bucket mean lies on the line.
    for (const { x, y } of points) assert.ok(Math.abs(x - y) < 1e-6);
  });
});
