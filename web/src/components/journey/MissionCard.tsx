'use client';

import { useEffect, useState } from 'react';
import { Check, Target } from 'lucide-react';
import { useProgress } from '@/lib/progress';

interface Props {
  lesson: string;
  text: string;
  hint?: string;
  /** It has just been reached, in this visit. */
  reached: boolean;
  /** How it is going, in numbers. */
  children?: React.ReactNode;
}

/** The mission of a lesson. Gold once done, and it stays done. */
export default function MissionCard({ lesson, text, hint, reached, children }: Props) {
  const done = useProgress((s) => !!s.lessons[lesson]?.mission);
  const finish = useProgress((s) => s.finishMission);
  const [helped, setHelped] = useState(false);
  useEffect(() => {
    if (reached) finish(lesson);
  }, [reached, finish, lesson]);

  return (
    <div className={`panel flex items-start gap-4 p-4 transition-colors ${done ? 'border-gold/50' : ''}`}>
      <span className={`mt-0.5 grid h-8 w-8 shrink-0 place-items-center rounded-full ${done ? 'bg-gold text-ink' : 'bg-crimson text-frost'}`}>{done ? <Check size={17} /> : <Target size={17} />}</span>
      <div className="min-w-0 flex-1">
        <h3 className={`text-sm font-semibold ${done ? 'text-gold' : 'text-frost'}`} aria-live="polite">
          {done ? 'Mission done' : 'Your mission'}
        </h3>
        <p className="mt-1 max-w-[78ch] text-[15px] leading-relaxed text-frost/85">{text}</p>
        <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-steel">
          {children}
          {hint &&
            !done &&
            (helped ? (
              <span className="text-frost/80">{hint}</span>
            ) : (
              <button type="button" onClick={() => setHelped(true)} className="text-blush underline underline-offset-4 hover:text-frost">
                Give me a hint
              </button>
            ))}
        </div>
      </div>
    </div>
  );
}
