import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { LESSONS } from '@/rl/registry';
import { RESTS, courseDone, nextCard, nextLesson } from './progress';

const DAY = 24 * 60 * 60 * 1000;
const ids = LESSONS.map((l) => l.id);
const done = { mission: 1, quiz: 1 };

describe('the review', () => {
  it('asks again after longer and longer pauses, and at once after a mistake', () => {
    let card = nextCard(undefined, true, 0);
    assert.deepEqual(card, { box: 1, due: RESTS[1] * DAY });
    card = nextCard(card, true, 0);
    assert.deepEqual(card, { box: 2, due: RESTS[2] * DAY });
    assert.deepEqual(nextCard(card, false, 5), { box: 0, due: 5 });
    for (let i = 0; i < 20; i++) card = nextCard(card, true, 0);
    assert.equal(card.box, RESTS.length - 1);
  });
});

describe('the course', () => {
  it('counts half a lesson as half', () => {
    assert.equal(courseDone({}), 0);
    assert.equal(courseDone({ [ids[0]]: { mission: 1 } }), 0.5 / ids.length);
    assert.equal(courseDone(Object.fromEntries(ids.map((id) => [id, done]))), 1);
  });
  it('goes on from the last lesson, then to what was skipped', () => {
    assert.equal(nextLesson({}, null), ids[0]);
    assert.equal(nextLesson({}, ids[3]), ids[3]);
    assert.equal(nextLesson({ [ids[3]]: done }, ids[3]), ids[4]);
    const last = ids[ids.length - 1];
    assert.equal(nextLesson({ [last]: done }, last), ids[0]);
    assert.equal(nextLesson(Object.fromEntries(ids.map((id) => [id, done])), last), null);
  });
});
