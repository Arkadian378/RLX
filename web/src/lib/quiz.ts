/**
 * The questions of a lesson, from `content/quizzes/<id>.md`. The format is made to be
 * written by hand (content/README.md):
 *
 *     ## The question, with $maths$
 *
 *     - [ ] a wrong answer
 *     - [x] the right one
 *
 *     > Why, in the words of the author. Optional.
 *
 *     Try: [what to look at](#alpha=1&train=200)
 *
 * or, in place of the list, `= 0.5` or `= 0.5 ± 0.01` for a number to work out.
 */
export interface Question {
  /** The lesson and a fingerprint of the text: moving a question keeps its place in the review, rewording it makes it a new one. */
  id: string;
  lesson: string;
  text: string;
  options?: { text: string; right: boolean }[];
  answer?: { value: number; within: number };
  why?: string;
  /** An experiment that shows the answer. */
  link?: { label: string; hash: string };
}

/** Half a unit on the third decimal: enough for who rounds to two. */
const WITHIN = 0.005;

export function parseQuiz(lesson: string, source: string): Question[] {
  const text = source.replace(/<!--[\s\S]*?-->/g, '');
  return text
    .split(/^## /m)
    .slice(1)
    .map((block) => parseQuestion(lesson, block));
}

function parseQuestion(lesson: string, block: string): Question {
  const lines = block.split('\n').map((l) => l.trim());
  const question: Question = { id: '', lesson, text: '' };
  const why: string[] = [];
  const title: string[] = [];
  const fail = (what: string): never => {
    throw new Error(`content/quizzes/${lesson}.md, "${lines[0]}": ${what}`);
  };
  for (const line of lines) {
    const option = /^[-*] \[([ xX])\] (.+)$/.exec(line);
    const number = /^= *(-?[\d.]+)(?: *(?:±|\+-) *([\d.]+))?$/.exec(line);
    const link = /^Try: *\[([^\]]+)\]\(#([^)]+)\)$/i.exec(line);
    if (option) (question.options ??= []).push({ text: option[2], right: option[1] !== ' ' });
    else if (number) question.answer = { value: Number(number[1]), within: number[2] ? Number(number[2]) : WITHIN };
    else if (link) question.link = { label: link[1], hash: link[2] };
    else if (line.startsWith('>')) why.push(line.slice(1).trim());
    else if (!line) continue;
    else if (question.options || question.answer || why.length || question.link) fail(`I cannot read the line "${line}"`);
    else title.push(line);
  }
  question.text = title.join(' ');
  if (why.length) question.why = why.join(' ').trim();
  question.id = `${lesson}/${fingerprint(question.text)}`;

  if (!question.options === !question.answer) fail('it needs either a list of answers or a number');
  if (question.options && question.options.filter((o) => o.right).length !== 1) fail('exactly one answer must be marked [x]');
  if (question.answer && !Number.isFinite(question.answer.value)) fail('the answer is not a number');
  return question;
}

function fingerprint(text: string): string {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return (h >>> 0).toString(36);
}

/** A number as people write it: 0.5, 0,5, -1/2, .5. Null if it is not one. */
export function readNumber(typed: string): number | null {
  const m = /^([+-]?\d*\.?\d+|[+-]?\d+\.)(?:\/(\d*\.?\d+))?$/.exec(typed.replace(/\s/g, '').replace(/,/g, '.').replace(/−/g, '-'));
  if (!m) return null;
  const v = Number(m[1]) / (m[2] === undefined ? 1 : Number(m[2]));
  return Number.isFinite(v) ? v : null;
}

/** Whether an answer is right: the index of an option, or a number. */
export function isRight(q: Question, given: number): boolean {
  return q.options ? !!q.options[given]?.right : Math.abs(given - q.answer!.value) <= q.answer!.within + 1e-9;
}
