'use client';

/** The course as the visitor sees it: how far they are, what to do next, and the state of each chapter and lesson. */
import { useState } from 'react';
import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import { courseDone, dueCards, isComplete, nextLesson, useNow, useProgress } from '@/lib/progress';
import { FAMILIES, LESSONS, getAlgorithm } from '@/rl/registry';
import { Bar, Done, Ring } from './marks';

const lessonsOf = (family: string) => LESSONS.filter((l) => l.family === family).map((l) => l.id);

/** The button that takes you on. */
export function GoOn({ big }: { big?: boolean }) {
  const lessons = useProgress((s) => s.lessons);
  const last = useProgress((s) => s.last);
  const next = nextLesson(lessons, last);
  const started = last !== null || Object.keys(lessons).length > 0;
  return (
    <Link
      href={next ? `/learn/${next}` : '/review'}
      className={`inline-flex items-center gap-2 rounded-md bg-crimson font-semibold text-frost transition hover:bg-flare ${big ? 'px-6 py-3' : 'px-5 py-2.5'}`}
    >
      {!next ? 'Review what you know' : started ? `Continue: ${getAlgorithm(next)?.name}` : 'Start from the first lesson'} <ArrowRight size={16} aria-hidden />
    </Link>
  );
}

export function JourneyPanel() {
  const { lessons, cards, reset } = useProgress();
  const now = useNow();
  const [sure, setSure] = useState(false);
  const done = courseDone(lessons);
  const complete = LESSONS.filter((l) => isComplete(lessons, l.id)).length;
  const due = dueCards(cards, now).length;
  const any = Object.keys(lessons).length > 0;

  return (
    <section aria-label="Your progress" className="panel p-5 sm:p-7">
      <div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-5">
        <div>
          <p className="font-sans text-4xl font-semibold text-frost">
            {Math.round(100 * done)}
            <span className="text-2xl text-steel">%</span>
          </p>
          <p className="mt-1 text-sm text-steel">
            {complete} of {LESSONS.length} lessons complete. A lesson is complete with its mission and its quiz.
          </p>
        </div>
        <GoOn />
      </div>
      <div className="mt-6">
        <Bar value={done} label="Part of the course done" />
      </div>
      <div className="mt-5 flex flex-wrap items-center gap-x-6 gap-y-2 text-sm text-steel">
        {due > 0 && (
          <Link href="/review" className="text-blush underline underline-offset-4 hover:text-frost">
            {due} question{due === 1 ? '' : 's'} to review
          </Link>
        )}
        <span>Your progress stays in this browser. No account needed.</span>
        {any &&
          (sure ? (
            <span className="flex items-center gap-3">
              Erase everything?
              <button
                type="button"
                className="text-blush underline underline-offset-4 hover:text-frost"
                onClick={() => {
                  reset();
                  setSure(false);
                }}
              >
                Yes, start over
              </button>
              <button type="button" className="underline underline-offset-4 hover:text-frost" onClick={() => setSure(false)}>
                No
              </button>
            </span>
          ) : (
            <button type="button" className="underline underline-offset-4 hover:text-frost" onClick={() => setSure(true)}>
              Start over
            </button>
          ))}
      </div>
    </section>
  );
}

/** The number of a chapter, inside the ring of what is done in it. */
export function ChapterMark({ family }: { family: string }) {
  const done = useProgress((s) => courseDone(s.lessons, lessonsOf(family)));
  const order = FAMILIES.findIndex((f) => f.id === family) + 1;
  return (
    <span className="relative grid h-11 w-11 place-items-center rounded-full bg-ink">
      <span className="absolute inset-0">
        <Ring value={done} size={44} stroke={3} />
      </span>
      <span className={`grid h-8 w-8 place-items-center rounded-full text-sm font-semibold ${done >= 1 ? 'bg-gold text-ink' : 'bg-crimson text-frost'}`}>{order}</span>
    </span>
  );
}

export function LessonMarks({ lesson }: { lesson: string }) {
  const mine = useProgress((s) => s.lessons[lesson]);
  return (
    <span className="flex gap-4 text-xs">
      <Done done={!!mine?.mission}>Mission</Done>
      <Done done={!!mine?.quiz}>Quiz</Done>
    </span>
  );
}
