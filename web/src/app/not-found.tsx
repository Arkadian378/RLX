import type { Metadata } from 'next';
import Link from 'next/link';

export const metadata: Metadata = { title: 'Page not found' };

/** A dead end, drawn as one: a small maze with no way to the goal. */
const MAZE = ['S..#...', '.#.#.#.', '.#.###.', '.#...#G', '...#.##'];

export default function NotFound() {
  return (
    <div className="mx-auto grid max-w-5xl items-center gap-12 px-5 py-24 md:grid-cols-[minmax(0,1fr)_320px]">
      <div>
        <h1 className="font-display text-4xl font-semibold tracking-[-0.02em] text-frost md:text-5xl">This state does not exist.</h1>
        <p className="mt-5 max-w-[46ch] text-lg text-steel">The page you asked for is not here. The address may be wrong, or the page may have moved.</p>
        <div className="mt-8 flex flex-wrap gap-3">
          <Link href="/learn" className="rounded-md bg-crimson px-5 py-2.5 font-semibold text-frost transition hover:bg-flare">
            Back to the course
          </Link>
          <Link href="/lab" className="rounded-md border border-line bg-panel px-5 py-2.5 font-semibold text-frost transition hover:border-steel">
            Open the lab
          </Link>
        </div>
      </div>
      <div className="grid grid-cols-7 gap-1.5" aria-hidden>
        {[...MAZE.join('')].map((t, i) => (
          <span
            key={i}
            className={`grid aspect-square place-items-center rounded ${t === '#' ? '' : t === 'G' ? 'border border-gold/70' : t === 'S' ? 'border border-frost/70' : 'bg-raised'}`}
          >
            {t === 'S' && <span className="h-2.5 w-2.5 rounded-full bg-flare" />}
            {t === 'G' && <span className="h-2.5 w-2.5 rotate-45 bg-gold" />}
          </span>
        ))}
      </div>
    </div>
  );
}
