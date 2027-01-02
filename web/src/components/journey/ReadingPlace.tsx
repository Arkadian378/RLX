'use client';

/**
 * A link to an experiment takes the reader down to the lab: this remembers where they
 * were and takes them back. It also keeps the links of the footnotes, which are places
 * on the page, out of the address: what follows the # there is only for experiments.
 */
import { useEffect, useState } from 'react';
import { CornerLeftUp } from 'lucide-react';

/** Closer than this to the old place, there is nothing to go back to. */
const NEAR = 300;

export default function ReadingPlace() {
  const [place, setPlace] = useState<number | null>(null);

  useEffect(() => {
    const onClick = (e: MouseEvent) => {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      const href = (e.target as Element).closest?.('a')?.getAttribute('href');
      if (!href?.startsWith('#')) return;
      if (!href.includes('=')) {
        const there = document.getElementById(decodeURIComponent(href.slice(1)));
        if (!there) return;
        e.preventDefault();
        there.scrollIntoView({ behavior: 'smooth', block: 'center' });
        return;
      }
      setPlace(window.scrollY);
      // The address does not change when the same link is followed twice: tell the lab all the same.
      if (window.location.hash === href) window.dispatchEvent(new Event('hashchange'));
    };
    document.addEventListener('click', onClick);
    return () => document.removeEventListener('click', onClick);
  }, []);

  useEffect(() => {
    if (place === null) return;
    // Only once it has gone away: the trip to the lab starts from here.
    let left = false;
    const onScroll = () => {
      const near = Math.abs(window.scrollY - place) < NEAR;
      if (!near) left = true;
      else if (left) setPlace(null);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, [place]);

  if (place === null) return null;
  return (
    <button
      type="button"
      onClick={() => window.scrollTo({ top: place, behavior: 'smooth' })}
      className="fixed bottom-5 left-1/2 z-40 flex -translate-x-1/2 items-center gap-2 rounded-full border border-line bg-raised px-5 py-2.5 text-sm font-medium text-frost shadow-lg shadow-ink/60 hover:border-flare/60 hover:text-blush"
    >
      <CornerLeftUp size={15} aria-hidden /> Back to where you were
    </button>
  );
}
