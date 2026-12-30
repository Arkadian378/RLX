import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Film, type Frame } from './film';

describe('the film of a training', () => {
  const film = new Film<Frame>();
  for (let n = 0; n <= 1_000_000; n++) film.record(n, () => ({ stills: [], trails: [], weights: [] }));

  it('has every one of the first episodes, and few frames in all', () => {
    assert.deepEqual(film.frames.slice(0, 60).map((f) => f.count), Array.from({ length: 60 }, (_, i) => i));
    assert.ok(film.frames.length < 220, `${film.frames.length} frames`);
  });

  it('finds the last frame at or before an episode', () => {
    for (const n of [0, 1, 59, 61, 777, 123_456, 1e9]) {
      const got = film.at(n).count;
      assert.equal(got, Math.max(...film.frames.map((f) => f.count).filter((c) => c <= n)));
    }
  });
});
