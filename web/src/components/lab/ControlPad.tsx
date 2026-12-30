'use client';

/** The visitor's hands in a continuous world: keys, or the buttons on the screen, held down. */
import { useEffect } from 'react';
import { ArrowLeft, ArrowRight, Flame, X } from 'lucide-react';
import type { Keys } from '@/rl/control';
import { C, css, fmt, type RGB } from './colors';
import type { ControlEngine } from './control-engine';
import { Btn } from './ui';

const KEYS: Record<string, keyof Keys> = { ArrowLeft: 'left', a: 'left', ArrowRight: 'right', d: 'right', ArrowUp: 'up', w: 'up', ' ': 'up' };

export default function ControlPad({ engine }: { engine: ControlEngine }) {
  const { play } = engine;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || (e.target as HTMLElement).closest('input, select, textarea')) return;
      const down = e.type === 'keydown';
      const { play } = engine;
      if (e.key in KEYS) engine.hold(KEYS[e.key], down);
      else if (down && e.key === 'Escape') engine.stopPlay();
      else if (down && e.key === 'Enter' && play?.you.over && (play.verdict || !play.rival)) engine.startPlay(!!play.rival);
      else return;
      e.preventDefault();
    };
    const release = () => engine.letGo();
    window.addEventListener('keydown', onKey);
    window.addEventListener('keyup', onKey);
    window.addEventListener('blur', release);
    return () => {
      release();
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('keyup', onKey);
      window.removeEventListener('blur', release);
    };
  }, [engine]);

  if (!play) return null;
  const { you, rival, verdict } = play;
  const { name } = engine.main.info;
  const over = you.over && (!rival || verdict);
  const title = !rival ? (you.over === 'badly' ? 'Lost' : you.over === 'well' ? 'You made it' : 'Time is up') : verdict === 'you' ? 'You win' : verdict === 'agent' ? `${name} wins` : 'A draw';
  const color = verdict === 'agent' ? engine.colorOf(engine.panes.length - 1) : verdict === 'you' || you.over === 'well' ? C.gold : C.frost;
  const buttons: [keyof Keys, string, typeof Flame][] = [['left', 'left', ArrowLeft], ...(engine.worldId === 'rocket' ? ([['up', 'main engine', Flame]] as [keyof Keys, string, typeof Flame][]) : []), ['right', 'right', ArrowRight]];

  return (
    <div className="pointer-events-none absolute inset-0 z-10 touch-none select-none">
      <div className="absolute top-5 left-5 space-y-1.5 font-mono text-xs">
        <Score label="You" color={C.frost} ret={you.ret} steps={you.env.t} done={!!you.over} />
        {rival && <Score label={name} color={rival.color} ret={rival.ret} steps={rival.env.t} done={!!rival.over} />}
        {rival && (
          <p className="pt-1 text-steel">
            won {engine.tally.you} · lost {engine.tally.agent} · drawn {engine.tally.draw}
          </p>
        )}
      </div>
      <button type="button" onClick={() => engine.stopPlay()} aria-label="Stop playing" className="pointer-events-auto absolute top-5 right-5 rounded-md border border-line bg-panel/80 p-1.5 text-steel hover:text-blush">
        <X size={14} />
      </button>
      {over ? (
        <div className="verdict absolute inset-0 grid place-items-end justify-center pb-6">
          <div className="panel pointer-events-auto px-8 py-5 text-center shadow-2xl shadow-ink">
            <p className="font-display text-3xl font-semibold" style={{ color: css(color) }}>
              {title}
            </p>
            <p className="mt-2 font-mono text-sm text-steel">
              return <span className="text-frost">{fmt(you.ret)}</span>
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
        <div className="absolute inset-x-5 bottom-5 flex justify-between">
          {buttons.map(([key, label, Icon]) => (
            <button
              key={key}
              type="button"
              aria-label={label}
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId);
                engine.hold(key, true);
              }}
              onPointerUp={() => engine.hold(key, false)}
              onPointerCancel={() => engine.hold(key, false)}
              onContextMenu={(e) => e.preventDefault()}
              className={`pointer-events-auto grid h-14 w-20 place-items-center rounded-lg border text-frost backdrop-blur-sm transition ${engine.keys[key] ? 'border-crimson bg-crimson' : 'border-line bg-panel/80 hover:border-flare/60'}`}
            >
              <Icon size={20} />
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function Score({ label, color, ret, steps, done }: { label: string; color: RGB; ret: number; steps: number; done: boolean }) {
  return (
    <p className="flex items-center gap-2 text-steel">
      <span className="h-2.5 w-2.5 rounded-full" style={{ background: css(color) }} />
      <span className="text-frost">{label}</span> return <span className="text-blush">{fmt(ret)}</span> · {steps} steps{done && ' · done'}
    </p>
  );
}
