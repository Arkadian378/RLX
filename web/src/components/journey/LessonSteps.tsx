'use client';

/** Under the header of a lesson: where it is in the course, and its three steps. */
import { useEffect } from 'react';
import { useProgress } from '@/lib/progress';
import { LESSONS } from '@/rl/registry';
import { Done } from './marks';

/** Scrolls without touching what follows the # in the address: that is for experiments. */
export const goTo = (step: string) => document.getElementById(step)?.scrollIntoView({ behavior: 'smooth' });

export default function LessonSteps({ lesson, quiz }: { lesson: string; quiz: boolean }) {
  const progress = useProgress((s) => s.lessons[lesson]);
  const visit = useProgress((s) => s.visit);
  useEffect(() => visit(lesson), [visit, lesson]);
  const i = LESSONS.findIndex((l) => l.id === lesson);
  const step = 'rounded px-1 py-2 text-sm hover:text-blush';

  return (
    <div className="sticky top-16 z-30 border-b border-line/60 bg-ink/90 backdrop-blur-md">
      <nav aria-label="Steps of the lesson" className="mx-auto flex h-11 max-w-7xl items-center gap-4 px-5 sm:gap-6">
        <span className="text-sm text-steel">
          <span className="hidden sm:inline">Lesson </span>
          <span className="font-mono text-frost">{i + 1}</span> of <span className="font-mono">{LESSONS.length}</span>
        </span>
        <span className="ml-auto flex items-center gap-3 sm:gap-5">
          <button type="button" onClick={() => goTo('read')} className={`${step} text-steel`}>
            Read
          </button>
          <button type="button" onClick={() => goTo('train')} className={step}>
            <Done done={!!progress?.mission}>Mission</Done>
          </button>
          {quiz && (
            <button type="button" onClick={() => goTo('quiz')} className={step}>
              <Done done={!!progress?.quiz}>Quiz</Done>
            </button>
          )}
        </span>
      </nav>
      <div aria-hidden className="absolute inset-x-0 -bottom-px h-px">
        <div className="h-full bg-crimson" style={{ width: `${(100 * (i + 1)) / LESSONS.length}%` }} />
      </div>
    </div>
  );
}
