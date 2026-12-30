'use client';

/**
 * The visitor's hands on the world, over the view: arrow keys or WASD, the pad
 * on the screen, or a swipe. In a challenge it also keeps the score, and says
 * who won.
 */
import { useEffect, useRef } from 'react';
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, X } from 'lucide-react';
import { C, css, fmt, type RGB } from './colors';
import type { LabEngine } from './engine';
import { Btn } from './ui';

const KEYS: Record<string, number> = { ArrowUp: 0, w: 0, ArrowRight: 1, d: 1, ArrowDown: 2, s: 2, ArrowLeft: 3, a: 3 };
const PAD = [
  { a: 0, name: 'up', Icon: ArrowUp, at: 'col-start-2 row-start-1' },
  { a: 3, name: 'left', Icon: ArrowLeft, at: 'col-start-1 row-start-2' },
  { a: 2, name: 'down', Icon: ArrowDown, at: 'col-start-2 row-start-2' },
  { a: 1, name: 'right', Icon: ArrowRight, at: 'col-start-3 row-start-2' },
];
/** Pixels before a drag counts as a swipe. */
const SWIPE = 24;

export default function PlayPad({ engine, name, accent }: { engine: LabEngine; name: string; accent: RGB }) {
  const from = useRef<{ x: number; y: number } | null>(null);
  const play = engine.play;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || (e.target as HTMLElement).closest('input, select, textarea')) return;
      const { play } = engine;
      if (e.key === 'Escape') engine.stopPlay();
      else if (e.key === 'Enter' && play?.done && (play.verdict || !play.rival)) engine.startPlay(!!play.rival);
      else if (e.key in KEYS) engine.playMove(KEYS[e.key]);
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [engine]);

  if (!play) return null;
  const { rival, verdict } = play;
  const over = play.done && (!rival || verdict);
  const title = !rival ? 'Episode over' : verdict === 'you' ? 'You win' : verdict === 'agent' ? `${name} wins` : 'A draw';

  return (
    <div
      className="absolute inset-0 z-10 touch-none select-none"
      onPointerDown={(e) => (from.current = { x: e.clientX, y: e.clientY })}
      onPointerUp={(e) => {
        if (!from.current) return;
        const [dx, dy] = [e.clientX - from.current.x, e.clientY - from.current.y];
        from.current = null;
        if (Math.max(Math.abs(dx), Math.abs(dy)) < SWIPE) return;
        engine.playMove(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 1 : 3) : dy > 0 ? 2 : 0);
      }}
    >
      <div className="absolute top-5 left-5 space-y-1.5 font-mono text-xs">
        <Score label="You" color={C.frost} ret={play.ret} moves={play.trail.length - 1} done={play.done} />
        {rival && <Score label={name} color={accent} ret={rival.ret} moves={rival.trail.length - 1} done={rival.done} />}
        {rival && (
          <p className="pt-1 text-steel">
            won {engine.tally.you} · lost {engine.tally.agent} · drawn {engine.tally.draw}
          </p>
        )}
      </div>
      <button type="button" onClick={() => engine.stopPlay()} aria-label="Stop playing" className="absolute top-5 right-5 rounded-md border border-line bg-panel/80 p-1.5 text-steel hover:text-blush">
        <X size={14} />
      </button>

      {over ? (
        <div className="verdict absolute inset-0 grid place-items-end justify-center pb-6">
          <div className="panel px-8 py-5 text-center shadow-2xl shadow-ink">
            <p className="font-display text-3xl font-semibold" style={{ color: css(verdict === 'you' ? C.gold : verdict === 'agent' ? accent : C.frost) }}>
              {title}
            </p>
            <p className="mt-2 font-mono text-sm text-steel">
              return <span className="text-frost">{fmt(play.ret)}</span>
              {rival && (
                <>
                  {' '}
                  against <span className="text-frost">{fmt(rival.ret)}</span>
                </>
              )}
            </p>
            <div className="mt-4 flex justify-center gap-2">
              <Btn primary onClick={() => engine.startPlay(!!rival)}>
                Again
              </Btn>
              <Btn onClick={() => engine.stopPlay()}>Back to the lab</Btn>
            </div>
          </div>
        </div>
      ) : (
        <div className="absolute right-5 bottom-5 grid grid-cols-3 gap-1.5">
          {PAD.map(({ a, name, Icon, at }) => (
            <button
              key={a}
              type="button"
              aria-label={`Move ${name}`}
              disabled={play.done}
              onPointerDown={(e) => {
                e.stopPropagation();
                engine.playMove(a);
              }}
              onClick={(e) => e.detail === 0 && engine.playMove(a)}
              className={`grid h-12 w-12 place-items-center rounded-lg border border-line bg-panel/80 text-frost backdrop-blur-sm transition hover:border-flare/60 active:scale-90 active:border-crimson active:bg-crimson disabled:opacity-40 ${at}`}
            >
              <Icon size={18} />
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function Score({ label, color, ret, moves, done }: { label: string; color: RGB; ret: number; moves: number; done: boolean }) {
  return (
    <p className="flex items-center gap-2 text-steel">
      <span className="h-2.5 w-2.5 rounded-full" style={{ background: css(color) }} />
      <span className="text-frost">{label}</span> return <span className="text-blush">{fmt(ret)}</span> · {moves} {moves === 1 ? 'move' : 'moves'}{done && ' · done'}
    </p>
  );
}
