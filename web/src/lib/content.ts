import { readFile } from 'node:fs/promises';
import path from 'node:path';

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
