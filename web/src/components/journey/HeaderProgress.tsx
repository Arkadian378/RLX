'use client';

/** In the header of every page: how much of the course is done, and the questions waiting. */
import Link from 'next/link';
import { courseDone, dueCards, useNow, useProgress } from '@/lib/progress';
import { Ring } from './marks';

export function HeaderProgress() {
  const done = useProgress((s) => courseDone(s.lessons));
  const percent = Math.round(100 * done);
  return (
    <Link href="/learn" className="ml-auto flex items-center gap-2 text-sm text-steel transition-colors hover:text-blush" aria-label={`Your progress: ${percent}% of the course`} title="Your progress in the course">
      <Ring value={done} />
      <span className="font-mono text-xs">{percent}%</span>
    </Link>
  );
}

export function ReviewLink() {
  const now = useNow();
  const due = useProgress((s) => dueCards(s.cards, now).length);
  return (
    <Link href="/review" className="flex items-center gap-1.5 text-sm font-medium text-steel transition-colors hover:text-blush">
      Review
      {due > 0 && <span className="rounded-full bg-crimson px-1.5 font-mono text-[11px] leading-[18px] text-frost">{due}</span>}
    </Link>
  );
}
