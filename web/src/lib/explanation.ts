/**
 * What an explanation can contain besides plain Markdown, and how to tell that it is well
 * written: the same checks for the tests, the build and the author's desk. The format is
 * described in content/README.md.
 */
import katex from 'katex';
import { CONTROL_PRESETS } from '@/rl/control';
import { getPreset } from '@/rl/envs';
import { MATRIX_PRESETS } from '@/rl/matrix';
import { LESSONS, fitsChase, getAlgorithm } from '@/rl/registry';

/** The parts of an explanation, in order. The same in every lesson, so a reader knows where to look. */
export const SECTIONS: { title: string; asks: string; required: boolean }[] = [
  { title: 'The idea', asks: 'The intuition, in a few lines and without formulas. What problem does it solve that the previous lesson could not?', required: true },
  { title: 'How it works', asks: 'What the agent does, step by step.', required: true },
  { title: 'The formula, piece by piece', asks: 'Every symbol of the update rule: what it is and why it is there.', required: true },
  { title: 'Watch it happen', asks: 'A live experiment and what to look at in it.', required: true },
  { title: 'Where it goes wrong', asks: 'Its limits, and the mistakes people make.', required: false },
  { title: 'In short', asks: 'Two or three lines to remember.', required: false },
];

/** Boxes that stand out from the text: `> [!IDEA]` on the first line of a quote. */
export const CALLOUTS = { idea: 'Intuition', mistake: 'Common mistake', book: 'In the book', note: 'Note' } as const;
export type Callout = keyof typeof CALLOUTS;
export const isCallout = (kind: string): kind is Callout => kind in CALLOUTS;

// ------------------------------------------------------------ live experiments
/**
 * A small lab inside the text:
 *
 *     ```lab
 *     w=cliffwalking&vs=sarsa&train=200
 *     sliders: epsilon, alpha
 *     chart: yes
 *     caption: Who walks along the edge?
 *     ```
 *
 * The first line is the same as in a link to an experiment.
 */
export interface Live {
  hash: string;
  sliders: string[];
  chart: boolean;
  caption?: string;
}

export function parseLive(source: string): Live {
  const [first = '', ...rest] = source.trim().split('\n').map((l) => l.trim());
  const live: Live = { hash: first.replace(/^#/, ''), sliders: [], chart: false };
  for (const line of rest.filter(Boolean)) {
    const [, key, value] = /^(sliders|chart|caption): *(.+)$/i.exec(line) ?? [];
    if (!key) throw new Error(`I cannot read the line "${line}" of a live experiment`);
    if (key.toLowerCase() === 'sliders') live.sliders = value.split(',').map((s) => s.trim()).filter(Boolean);
    else if (key.toLowerCase() === 'chart') live.chart = /^(yes|true|on)$/i.test(value);
    else live.caption = value;
  }
  return live;
}

/** The algorithm of a live experiment: the one it names, or the one of the lesson. */
export const actorOf = (lesson: string, hash: string): string => new URLSearchParams(hash).get('a') ?? lesson;

// ------------------------------------------------------------ checks
/** What the labs with no sliders in the registry can read. */
const OWN: Record<string, string[]> = {
  bandits: ['epsilon', 'initial', 'c', 'alpha', 'average'],
  mdp: ['gamma', 'slip', 'step', 'cell', 'sweeps'],
  td_prediction: ['alpha', 'mc', 'states'],
  double_q_learning: ['arms'],
  off_policy_mc: ['b', 'blackjack'],
  deadly_triad: ['table', 'returns', 'onpolicy', 'tdc'],
};
const ALWAYS = ['a', 'train', 'seed', 'show', 'view', 'map', 'r', 'slip', 'limit', 'chase'];

/** What is wrong in an experiment (what follows the # of a link), for a lesson. Empty when it is fine. */
export function checkExperiment(lesson: string, hash: string): string[] {
  const q = new URLSearchParams(hash);
  const wrong: string[] = [];
  if (!hash.includes('=')) return [`"${hash}" is not an experiment`];
  const info = getAlgorithm(q.get('a') ?? lesson);
  if (!info) return [`there is no algorithm "${q.get('a') ?? lesson}"`];
  for (const [key, value] of q) {
    if (key === 'w') {
      if (!(getPreset(value) ?? CONTROL_PRESETS.find((p) => p.id === value) ?? MATRIX_PRESETS.find((p) => p.id === value))) wrong.push(`there is no world "${value}"`);
    } else if (key === 'vs') {
      if (!getAlgorithm(value)) wrong.push(`there is no algorithm "${value}"`);
    } else if (!ALWAYS.includes(key) && !OWN[lesson]?.includes(key)) {
      const rival = key.startsWith('vs.');
      const name = key.replace('vs.', '');
      const spec = (rival ? getAlgorithm(q.get('vs') ?? '') : info)?.params.find((p) => p.key === name);
      if (!spec) wrong.push(`there is no slider "${key}"`);
      else if (value === '' || !(Number(value) >= spec.min && Number(value) <= spec.max)) wrong.push(`${key} goes from ${spec.min} to ${spec.max}, not ${value}`);
    }
  }
  return wrong;
}

/** The same for an experiment that runs inside the text, where there is less room. */
export function checkLive(lesson: string, live: Live): string[] {
  const wrong = checkExperiment(lesson, live.hash);
  if (wrong.length) return wrong;
  const q = new URLSearchParams(live.hash);
  const info = getAlgorithm(actorOf(lesson, live.hash))!;
  const versus = q.get('vs') ? getAlgorithm(q.get('vs')!) : undefined;
  const world = q.get('w') ?? undefined;
  const control = CONTROL_PRESETS.some((p) => p.id === world) || (!world && !q.has('map') && !info.make && !info.makeTeam && !!info.control);
  const fits = (who: typeof info) => {
    if (control) return !!who.control;
    if (who.makeTeam) return fitsChase(who, q.has('map') ? q.get('chase') === '1' : getPreset(world ?? info.defaultEnv)?.config.chase);
    return !!who.make;
  };
  if (!info.make && !info.makeTeam && !info.control) return [`${info.name} has a lab of its own: it cannot run inside the text. Link to it, or name another algorithm with a=`];
  for (const who of versus ? [info, versus] : [info]) if (!fits(who)) wrong.push(`${who.name} cannot live in this world`);
  if (versus && !!versus.makeTeam !== !!info.makeTeam) wrong.push(`${versus.name} and ${info.name} cannot be compared`);
  for (const key of live.sliders) if (!info.params.some((p) => p.key === key)) wrong.push(`${info.name} has no slider "${key}"`);
  return wrong;
}

export interface Problem {
  /** `error`: the page would be broken. `hint`: the explanation is not complete yet. */
  level: 'error' | 'hint';
  text: string;
}

/** On the first line of a file: a short text that holds the place until the author writes his own. */
export const DRAFT = '<!-- draft -->';
export const isDraft = (raw: string): boolean => raw.trimStart().startsWith(DRAFT);

/** Notes for the author are not part of the text. */
export const withoutNotes = (raw: string): string => raw.replace(/<!--[\s\S]*?-->/g, '').trim();

/** Everything that can be checked without reading it. `hasFigure` says whether a file of public/figures is there. */
export function checkExplanation(lesson: string, raw: string, hasFigure: (name: string) => boolean = () => true): Problem[] {
  const text = withoutNotes(raw);
  const problems: Problem[] = [];
  const error = (t: string) => problems.push({ level: 'error', text: t });
  if (!text) return [{ level: 'hint', text: 'Nothing written yet.' }];

  // Blocks first: what is inside them is not Markdown.
  if ((text.match(/^```/gm) ?? []).length % 2) error('A block opened with ``` is never closed.');
  /** Experiments, inside the text or one click away. */
  let lives = 0;
  const prose = text
    .replace(/^```(\w*)[^\n]*\n([\s\S]*?)^```/gm, (_, kind: string, body: string) => {
      if (kind !== 'lab') return '';
      lives++;
      try {
        for (const w of checkLive(lesson, parseLive(body))) error(`Live experiment: ${w}.`);
      } catch (e) {
        error(`${(e as Error).message}.`);
      }
      return '';
    })
    .replace(/`[^`\n]+`/g, '');

  const maths = (tex: string, displayMode: boolean) => {
    try {
      katex.renderToString(tex, { throwOnError: true, strict: 'ignore', displayMode });
    } catch (e) {
      error(`This formula cannot be read: ${tex.trim()} (${(e as Error).message.replace(/^KaTeX parse error: /, '')})`);
    }
  };
  const inline = prose.replace(/\$\$([\s\S]*?)\$\$/g, (_, tex: string) => (maths(tex, true), ''));
  const rest = inline.replace(/(?<!\\)\$([^$\n]+)(?<!\\)\$/g, (_, tex: string) => (maths(tex, false), ''));
  if (/(?<!\\)\$/.test(rest)) error('A $ has no other $ to close it. Write \\$ for a dollar.');

  if (/^# /m.test(rest)) error('Headings start from ##: the page already has its title.');
  for (const [, kind] of rest.matchAll(/^> *\[!(\w+)\]/gm)) if (!isCallout(kind.toLowerCase())) error(`There is no box "${kind}": use ${Object.keys(CALLOUTS).map((k) => k.toUpperCase()).join(', ')}.`);
  for (const [, alt, src] of rest.matchAll(/!\[([^\]]*)\]\(([^)\s]+)[^)]*\)/g)) {
    const name = /^\/figures\/([\w.-]+)$/.exec(src)?.[1];
    if (!name) error(`The figure ${src} has to be in /figures/.`);
    else if (!hasFigure(name)) error(`The figure ${name} is not in web/public/figures.`);
    if (!alt.trim()) problems.push({ level: 'hint', text: `The figure ${src} has no caption.` });
  }
  for (const [, href] of rest.matchAll(/(?<!!)\[[^\]]+\]\(([^)\s]+)\)/g)) {
    const [page, hash] = href.split('#');
    const id = /^\/learn\/(\w+)$/.exec(page)?.[1];
    if (page.startsWith('/learn/') && !LESSONS.some((l) => l.id === id)) error(`There is no lesson ${page}.`);
    else if (hash?.includes('=') && !page) lives++;
    if (hash && (!page || id || page === '/lab')) for (const w of checkExperiment(id ?? lesson, hash)) error(`Link ${href}: ${w}.`);
  }

  const titles = [...rest.matchAll(/^## +(.+)$/gm)].map((m) => m[1].trim());
  for (const s of SECTIONS) if (s.required && !titles.includes(s.title)) problems.push({ level: 'hint', text: `The section “${s.title}” is missing.` });
  if (!lives) problems.push({ level: 'hint', text: 'No experiment in the text.' });
  return problems;
}
