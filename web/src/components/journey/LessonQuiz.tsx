'use client';

/** The quiz at the end of a lesson, and what comes after it. */
import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import { isComplete, nextLesson, useProgress } from '@/lib/progress';
import type { Question } from '@/lib/quiz';
import { getAlgorithm } from '@/rl/registry';
import { goTo } from './LessonSteps';
import Quiz from './Quiz';

export default function LessonQuiz({ lesson, questions }: { lesson: string; questions: Question[] }) {
  const finish = useProgress((s) => s.finishQuiz);
  const mine = useProgress((s) => s.lessons[lesson]);
  return (
    <>
      {mine?.quiz && mine.best !== undefined && (
        <p className="mb-4 text-sm text-steel">
          Your best: <span className="font-mono text-gold">{Math.min(mine.best, questions.length)}</span> of {questions.length} at the first try.
        </p>
      )}
      <Quiz questions={questions} onDone={(firstTry) => finish(lesson, firstTry)}>
        {() => <WhatNow lesson={lesson} />}
      </Quiz>
    </>
  );
}

function WhatNow({ lesson }: { lesson: string }) {
  const lessons = useProgress((s) => s.lessons);
  if (!isComplete(lessons, lesson))
    return (
      <p className="mt-2 text-steel">
        These questions will come back in the review. The mission of this lesson is still open:{' '}
        <button type="button" onClick={() => goTo('train')} className="text-blush underline underline-offset-4 hover:text-frost">
          go to the lab
        </button>
        .
      </p>
    );
  const next = nextLesson(lessons, lesson);
  return (
    <div className="mt-2">
      <p className="text-gold">{next ? 'Lesson complete.' : 'That was the last one. You have finished the whole course.'}</p>
      <Link href={next ? `/learn/${next}` : '/learn'} className="mt-4 inline-flex items-center gap-2 rounded-md bg-crimson px-5 py-2.5 font-semibold text-frost transition hover:bg-flare">
        {next ? `On to ${getAlgorithm(next)?.name}` : 'Look back at the journey'} <ArrowRight size={16} aria-hidden />
      </Link>
    </div>
  );
}
