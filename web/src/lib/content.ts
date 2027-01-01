import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { LESSONS } from '@/rl/registry';
import { parseQuiz, type Question } from './quiz';

/**
 * The explanation of an algorithm, from `content/algorithms/<id>.md`.
 * Read at build time (this runs only on the server). HTML comments are
 * notes for the author and are dropped; an empty file means "not written yet".
 */
export async function explanation(id: string): Promise<string | null> {
  try {
    const raw = await readFile(path.join(process.cwd(), 'content', 'algorithms', `${id}.md`), 'utf8');
    const text = raw.replace(/<!--[\s\S]*?-->/g, '').trim();
    return text || null;
  } catch {
    return null;
  }
}

/** The questions of a lesson. A mistake in the file stops the build and says where it is; no file means no quiz. */
export async function quizOf(id: string): Promise<Question[]> {
  const source = await readFile(path.join(process.cwd(), 'content', 'quizzes', `${id}.md`), 'utf8').catch(() => '');
  return parseQuiz(id, source);
}

/** Every question of the course, in its order. */
export const allQuestions = async (): Promise<Question[]> => (await Promise.all(LESSONS.map((l) => quizOf(l.id)))).flat();
