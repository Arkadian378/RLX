'use client';

/** The questions that are due, from all the lessons whose quiz was opened. */
import { useState } from 'react';
import Link from 'next/link';
import { dueCards, useNow, useProgress } from '@/lib/progress';
import type { Question } from '@/lib/quiz';
import Quiz from './Quiz';

/** Enough for a few minutes: the others are still there afterwards. */
const AT_ONCE = 12;
const DAY = 24 * 60 * 60 * 1000;

export default function Review({ questions }: { questions: Question[] }) {
  const now = useNow();
  const cards = useProgress((s) => s.cards);
  /** The questions of this round: fixed when it starts, since every answer changes what is due. */
  const [round, setRound] = useState<Question[] | null>(null);
  const [over, setOver] = useState(false);

  // The HTML does not know the visitor: nothing to say until the page is alive.
  if (!now) return <div className="panel h-40" />;
  const known = questions.filter((q) => cards[q.id]);
  const ids = new Set(dueCards(cards, now));
  const due = known.filter((q) => ids.has(q.id)).sort((a, b) => cards[a.id].due - cards[b.id].due);

  if (round && !over) return <Quiz key={round[0].id} review questions={round} onDone={() => setOver(true)} />;

  if (due.length)
    return (
      <div className="panel p-6 sm:p-7">
        <p className="text-lg text-frost">
          {over && 'Round done. '}
          <span className="font-mono text-blush">{due.length}</span> question{due.length === 1 ? '' : 's'} {over ? 'left' : 'to review'}.
        </p>
        <button
          type="button"
          className="mt-4 rounded-md bg-crimson px-5 py-2.5 font-semibold text-frost transition hover:bg-flare"
          onClick={() => {
            setRound(due.slice(0, AT_ONCE));
            setOver(false);
          }}
        >
          {over ? 'Go on' : 'Start'}
        </button>
      </div>
    );

  const soonest = Math.min(...known.map((q) => cards[q.id].due));
  const days = Math.max(1, Math.round((soonest - now) / DAY));
  return (
    <div className="panel p-6 sm:p-7">
      <p className="text-lg text-frost">{known.length ? 'Nothing to review now.' : 'There is nothing to review yet.'}</p>
      <p className="mt-2 text-steel">
        {known.length ? `The next question comes back ${days === 1 ? 'in about a day' : `in ${days} days`}. ` : 'Questions come here once you have answered them in a lesson. '}
        <Link href="/learn" className="text-blush underline underline-offset-4 hover:text-frost">
          Go on with the lessons
        </Link>
      </p>
    </div>
  );
}
