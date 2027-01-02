import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { renderToStaticMarkup } from 'react-dom/server';
import Markdown from '@/components/site/Markdown';
import { LESSONS } from '@/rl/registry';
import { SECTIONS, checkExplanation, checkLive, parseLive } from './explanation';

const LIVE = '```lab\nw=cliffwalking&vs=sarsa&train=200\nsliders: epsilon, alpha\nchart: yes\ncaption: Who walks along the edge?\n```';
const errors = (text: string, lesson = 'q_learning') => checkExplanation(lesson, text, (f) => f === 'here.png').filter((p) => p.level === 'error').map((p) => p.text);

describe('explanations', () => {
  it('a live experiment is read line by line', () => {
    assert.deepEqual(parseLive('#alpha=1&train=5\nsliders: alpha'), { hash: 'alpha=1&train=5', sliders: ['alpha'], chart: false });
    assert.throws(() => parseLive('alpha=1\nslider: alpha'), /cannot read/);
  });

  it('tables, boxes, figures, footnotes, maths and experiments become what they should', () => {
    const source = `## The idea\n\n| a | b |\n|---|---|\n| $x^2$ | 2 |\n\n> [!MISTAKE]\n> Not *this*.\n\n> a quote\n\n![A caption](/figures/here.png)\n\nA word[^1].\n\n${LIVE}\n\n[^1]: The note.`;
    const html = renderToStaticMarkup(<Markdown source={source} live={(l) => <b>{`${l.hash}/${l.sliders}/${l.chart}/${l.caption}`}</b>} />);
    assert.match(html, /<td><span class="katex">/);
    assert.match(html, /<aside data-callout="mistake"><p class="name">Common mistake<\/p>\s*<p>Not <em>this<\/em>/);
    assert.match(html, /<blockquote>/);
    assert.match(html, /<figure><img[^>]*here\.png[^>]*\/><figcaption>A caption<\/figcaption><\/figure>/);
    assert.match(html, /w=cliffwalking&amp;vs=sarsa&amp;train=200\/epsilon,alpha\/true\/Who walks/);
    assert.match(html, /The note\./);
    assert.doesNotMatch(html, /\[!|\[\^/);
  });

  it('a complete one has nothing to say about it', () => {
    const text = SECTIONS.map((s) => `## ${s.title}\n\nWords, $\\alpha$.`).join('\n\n') + `\n\n${LIVE}`;
    assert.deepEqual(checkExplanation('q_learning', text), []);
  });

  it('mistakes are found', () => {
    assert.deepEqual(errors('Fine: $a$, `$`, \\$5 and [a link](#alpha=1&train=20) and [another](/learn/sarsa#alpha=1).'), []);
    assert.match(errors('$\\fracc{1}$')[0], /cannot be read/);
    assert.match(errors('It costs $5.')[0], /no other \$/);
    assert.match(errors('# Title')[0], /##/);
    assert.match(errors('> [!WARN]\n> no')[0], /no box/);
    assert.match(errors('![x](/figures/gone.png)')[0], /not in web/);
    assert.match(errors('![x](here.png)')[0], /in \/figures/);
    assert.match(errors('[x](#alpha=7)')[0], /alpha goes from/);
    assert.match(errors('[x](/learn/nothing)')[0], /no lesson/);
    assert.match(errors('```lab\nw=nowhere&train=1\n```')[0], /no world/);
    assert.match(errors('```lab\ntrain=1\nsliders: lambda\n```')[0], /no slider/);
  });

  it('an experiment in the text needs agents that can live in its world', () => {
    const wrong = (lesson: string, hash: string) => checkLive(lesson, { hash, sliders: [], chart: false });
    assert.deepEqual(wrong('q_learning', 'train=5'), []);
    assert.deepEqual(wrong('ppo', 'w=rocket&train=5'), []);
    assert.deepEqual(wrong('self_play', 'vs=independent_learners&train=5'), []);
    assert.deepEqual(wrong('bandits', 'a=sarsa&train=5'), []);
    assert.match(wrong('bandits', 'train=5')[0], /lab of its own/);
    assert.match(wrong('q_learning', 'w=rocket&train=5')[0], /cannot live/);
    assert.match(wrong('qmix', 'w=courtyard&train=5')[0], /cannot live/);
  });

  it('every lesson has its file, and no file has mistakes', () => {
    const folder = path.join(process.cwd(), 'content', 'algorithms');
    assert.deepEqual(readdirSync(folder).sort(), LESSONS.map((l) => `${l.id}.md`).sort());
    const here = (f: string) => existsSync(path.join(process.cwd(), 'public', 'figures', f));
    for (const { id } of LESSONS) assert.deepEqual(checkExplanation(id, readFileSync(path.join(folder, `${id}.md`), 'utf8'), here).filter((p) => p.level === 'error'), [], id);
  });
});
