'use client';

/**
 * Questions one at a time, with the answer at once. A wrong one comes back at the end,
 * until all of them have been answered right. Only the first try counts for the score
 * and for the review.
 */
import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Check, FlaskConical, RotateCcw, X } from 'lucide-react';
import { Btn } from '@/components/lab/ui';
import { useProgress } from '@/lib/progress';
import { isRight, readNumber, type Question } from '@/lib/quiz';
import { getAlgorithm } from '@/rl/registry';
import Inline from './Inline';

interface Props {
  questions: Question[];
  /** On the page of the lesson the experiments open in the lab above; elsewhere they lead there. */
  review?: boolean;
  onDone: (firstTry: number) => void;
  /** What to show when it is over. */
  children?: (firstTry: number) => React.ReactNode;
}

export default function Quiz({ questions, review, onDone, children }: Props) {
  /** What is left to ask; the first is on screen. */
  const [queue, setQueue] = useState(questions);
  const [missed, setMissed] = useState<string[]>([]);
  const [given, setGiven] = useState<number | null>(null);
  const [typed, setTyped] = useState('');
  const answer = useProgress((s) => s.answer);
  const heading = useRef<HTMLParagraphElement>(null);
  const moved = useRef(false);

  const q = queue[0];
  const firstTry = questions.length - missed.length;
  // Who uses a keyboard or a screen reader is taken to the next question, not left on a button that is gone.
  useEffect(() => {
    if (moved.current) heading.current?.focus({ preventScroll: true });
  }, [queue]);

  if (!q)
    return (
      <div className="panel p-6">
        <p ref={heading} tabIndex={-1} className="text-lg font-semibold text-frost outline-none">
          {missed.length ? `${firstTry} of ${questions.length} right at the first try.` : questions.length === 1 ? 'Right at the first try.' : `All ${questions.length} right at the first try.`}
        </p>
        {children?.(firstTry)}
        {!review && (
          <Btn
            className="mt-4"
            icon={<RotateCcw size={14} />}
            onClick={() => {
              setMissed([]);
              setQueue(questions);
            }}
          >
            Take it again
          </Btn>
        )}
      </div>
    );

  const right = given !== null && isRight(q, given);
  const again = missed.includes(q.id);
  const give = (value: number) => {
    if (given !== null) return;
    setGiven(value);
    const ok = isRight(q, value);
    if (!again) answer(q.id, ok);
    if (!ok && !again) setMissed([...missed, q.id]);
  };
  const go = () => {
    moved.current = true;
    const rest = right ? queue.slice(1) : [...queue.slice(1), q];
    setGiven(null);
    setTyped('');
    setQueue(rest);
    if (!rest.length) onDone(firstTry);
  };
  const number = readNumber(typed);
  const left = queue.length;

  return (
    <div className="panel p-5 sm:p-7">
      <div className="flex gap-1" role="img" aria-label={`${questions.length - left} of ${questions.length} answered`}>
        {questions.map((other, i) => (
          <span key={other.id} className={`h-1 flex-1 rounded-full transition-colors ${i < questions.length - left ? 'bg-crimson' : 'bg-line'}`} />
        ))}
      </div>
      {review && <p className="mt-5 text-sm text-steel">{getAlgorithm(q.lesson)?.name}</p>}
      <p ref={heading} tabIndex={-1} className={`${review ? 'mt-1' : 'mt-6'} max-w-[62ch] text-lg leading-relaxed text-frost outline-none`}>
        <Inline text={q.text} />
      </p>
      {again && given === null && <p className="mt-2 text-sm text-steel">This one again, from before.</p>}

      {q.options ? (
        <ul className="mt-5 grid gap-2">
          {q.options.map((o, i) => {
            const shown = given !== null && (o.right ? 'right' : i === given ? 'wrong' : 'other');
            return (
              <li key={o.text}>
                <button
                  type="button"
                  disabled={given !== null}
                  onClick={() => give(i)}
                  className={`flex w-full items-start gap-3 rounded-md border px-4 py-3 text-left leading-relaxed transition ${
                    shown === 'right'
                      ? 'border-gold/70 bg-gold/10 text-frost'
                      : shown === 'wrong'
                        ? 'border-ice/60 bg-ice/10 text-frost'
                        : shown
                          ? 'border-line text-steel'
                          : 'border-line bg-raised text-frost hover:border-flare/60'
                  }`}
                >
                  <span className="mt-1 grid h-5 w-5 shrink-0 place-items-center rounded-full border border-current text-steel">
                    {shown === 'right' ? <Check size={13} className="text-gold" /> : shown === 'wrong' ? <X size={13} className="text-ice" /> : null}
                  </span>
                  <span className="min-w-0">
                    <Inline text={o.text} />
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      ) : (
        <form
          className="mt-5 flex flex-wrap items-center gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            if (number !== null) give(number);
          }}
        >
          <input
            value={typed}
            onChange={(e) => setTyped(e.target.value)}
            readOnly={given !== null}
            inputMode="text"
            autoComplete="off"
            aria-label="Your answer, a number"
            placeholder="a number"
            className={`w-36 rounded-md border bg-raised px-3 py-2 font-mono text-frost ${given === null ? 'border-line' : right ? 'border-gold/70' : 'border-ice/60'}`}
          />
          {given === null && (
            <button type="submit" disabled={number === null} className="rounded-md border border-line bg-raised px-4 py-2 text-sm font-medium text-frost transition hover:border-flare/60 hover:text-blush disabled:opacity-40">
              Check
            </button>
          )}
        </form>
      )}

      <div aria-live="polite">
        {given !== null && (
          <div className="mt-5 border-t border-line pt-5">
            <p className={`font-semibold ${right ? 'text-gold' : 'text-ice'}`}>
              {right ? 'Right.' : q.answer ? <>Not quite: it is <span className="font-mono">{q.answer.value}</span>.</> : 'Not quite: the right one is marked above.'}
            </p>
            {q.why && (
              <p className="mt-2 max-w-[68ch] leading-relaxed text-frost/85">
                <Inline text={q.why} />
              </p>
            )}
            <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-3">
              <Btn primary onClick={go}>
                {left > 1 || !right ? 'Next question' : 'Finish'} <ArrowRight size={15} />
              </Btn>
              {q.link && (
                // A plain link: the router would change the address without telling the lab.
                <a href={`${review ? `/learn/${q.lesson}` : ''}#${q.link.hash}`} className="flex items-center gap-2 text-sm text-blush underline underline-offset-4 hover:text-frost">
                  <FlaskConical size={14} aria-hidden /> See it happen: {q.link.label}
                </a>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
