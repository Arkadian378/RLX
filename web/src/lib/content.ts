import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { LESSONS } from '@/rl/registry';
import { checkExplanation, isDraft, withoutNotes } from './explanation';
import { LISTED, listingOf, type Listing } from './listing';
import { parseQuiz, type Question } from './quiz';

/**
 * The explanation of an algorithm, from `content/algorithms/<id>.md`.
 * Read at build time (this runs only on the server). HTML comments are
 * notes for the author and are dropped; an empty file means "not written yet".
 * A mistake stops the build and says what it is.
 */
export async function explanation(id: string): Promise<{ text: string; draft: boolean } | null> {
  const raw = await readFile(path.join(process.cwd(), 'content', 'algorithms', `${id}.md`), 'utf8').catch(() => '');
  const text = withoutNotes(raw);
  const errors = checkExplanation(id, text, hasFigure).filter((p) => p.level === 'error');
  if (errors.length) throw new Error(`content/algorithms/${id}.md: ${errors.map((e) => e.text).join(' ')}`);
  return text ? { text, draft: isDraft(raw) } : null;
}

export const hasFigure = (name: string): boolean => existsSync(path.join(process.cwd(), 'public', 'figures', name));

/** The questions of a lesson. A mistake in the file stops the build and says where it is; no file means no quiz. */
export async function quizOf(id: string): Promise<Question[]> {
  const source = await readFile(path.join(process.cwd(), 'content', 'quizzes', `${id}.md`), 'utf8').catch(() => '');
  return parseQuiz(id, source);
}

/** The code of some algorithms, as the lab shows it: of all those that have it, unless told which. */
export async function listings(ids: readonly string[] = LISTED): Promise<Record<string, Listing>> {
  const read = (file: string) => readFile(path.join(process.cwd(), 'src', 'rl', file), 'utf8');
  const all = await Promise.all(ids.map(async (id) => [id, await listingOf(id, read)] as const));
  return Object.fromEntries(all.filter((e): e is readonly [string, Listing] => e[1] !== null));
}

/** Every question of the course, in its order. */
export const allQuestions = async (): Promise<Question[]> => (await Promise.all(LESSONS.map((l) => quizOf(l.id)))).flat();
