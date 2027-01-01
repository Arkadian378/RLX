import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import katex from 'katex';
import { CONTROL_PRESETS } from '@/rl/control';
import { getPreset } from '@/rl/envs';
import { MATRIX_PRESETS } from '@/rl/matrix';
import { LESSONS, getAlgorithm } from '@/rl/registry';
import { isRight, parseQuiz, readNumber } from './quiz';

const FOLDER = path.join(process.cwd(), 'content', 'quizzes');
const load = (id: string) => parseQuiz(id, readFileSync(path.join(FOLDER, `${id}.md`), 'utf8'));

describe('reading a quiz', () => {
  const source = `<!-- a note -->
## What is $1 + 1$?

- [ ] One
- [x] Two

> Because. It goes on
> here.

Try: [look](#alpha=1&train=5)

## And a half?

= 0.5 ± 0.1
`;
  const [a, b] = parseQuiz('x', source);

  it('has the question, the answers, the reason and the experiment', () => {
    assert.equal(a.text, 'What is $1 + 1$?');
    assert.deepEqual(a.options?.map((o) => o.right), [false, true]);
    assert.equal(a.why, 'Because. It goes on here.');
    assert.deepEqual(a.link, { label: 'look', hash: 'alpha=1&train=5' });
    assert.ok(isRight(a, 1) && !isRight(a, 0));
    assert.ok(isRight(b, 0.59) && !isRight(b, 0.61));
  });

  it('keeps the name of a question that moves, not of one that changes', () => {
    const swapped = parseQuiz('x', source.replace('## What', '## First one?\n\n= 1\n\n## What'));
    assert.equal(swapped[1].id, a.id);
    assert.notEqual(parseQuiz('x', source.replace('1 + 1', '1 + 2'))[0].id, a.id);
  });

  it('says what is wrong in the file', () => {
    assert.throws(() => parseQuiz('x', '## Two right?\n- [x] a\n- [x] b'), /exactly one/);
    assert.throws(() => parseQuiz('x', '## Nothing?'), /a list of answers or a number/);
    assert.throws(() => parseQuiz('x', '## Typo?\n- [x] a\n- [] b'), /cannot read/);
  });

  it('reads numbers as people write them', () => {
    const cases: [string, number | null][] = [['0.5', 0.5], ['0,5', 0.5], [' -1 / 2 ', -0.5], ['.5', 0.5], ['−3', -3], ['', null], ['two', null], ['1/0', null], ['-', null]];
    for (const [typed, want] of cases) assert.equal(readNumber(typed), want, typed);
  });
});

describe('the quizzes of the course', () => {
  it('there is one for every lesson, and no file without a lesson', () => {
    assert.deepEqual(readdirSync(FOLDER).sort(), LESSONS.map((l) => `${l.id}.md`).sort());
    for (const { id } of LESSONS) assert.ok(load(id).length >= 3, id);
    assert.ok(existsSync(FOLDER));
  });

  it('no question is asked twice, no answer is there twice, and the maths can be read', () => {
    const all = LESSONS.flatMap((l) => load(l.id));
    assert.equal(new Set(all.map((q) => q.id)).size, all.length);
    for (const q of all) {
      const texts = [q.text, ...(q.options ?? []).map((o) => o.text), q.why ?? ''];
      assert.equal(new Set(texts).size, texts.length, q.text);
      for (const t of texts) {
        assert.equal((t.match(/\$/g) ?? []).length % 2, 0, t);
        for (const [, math] of t.matchAll(/\$([^$]+)\$/g)) katex.renderToString(math, { throwOnError: true });
      }
    }
  });

  it('every experiment uses sliders and worlds that are there', () => {
    /** What the labs with no sliders in the registry can read. */
    const own: Record<string, string[]> = { bandits: ['epsilon', 'initial', 'c', 'alpha'], mdp: ['gamma', 'slip', 'step', 'cell', 'sweeps'], td_prediction: ['alpha', 'mc', 'states'], double_q_learning: ['arms'] };
    for (const { id } of LESSONS) {
      for (const { link } of load(id)) {
        if (!link) continue;
        const info = getAlgorithm(id)!;
        for (const [key, value] of new URLSearchParams(link.hash)) {
          const where = `${id}: ${key}=${value}`;
          if (key === 'w') assert.ok(getPreset(value) ?? CONTROL_PRESETS.find((p) => p.id === value) ?? MATRIX_PRESETS.find((p) => p.id === value), where);
          else if (key === 'vs') assert.ok(getAlgorithm(value), where);
          else if (['train', 'seed', 'show', 'view', 'average'].includes(key) || own[id]?.includes(key)) continue;
          else {
            const params = key.startsWith('vs.') ? getAlgorithm(new URLSearchParams(link.hash).get('vs')!)!.params : info.params;
            const spec = params.find((p) => p.key === key.replace('vs.', ''));
            assert.ok(spec && Number(value) >= spec.min && Number(value) <= spec.max, where);
          }
        }
      }
    }
  });
});
