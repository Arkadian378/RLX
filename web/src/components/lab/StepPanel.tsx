'use client';

/**
 * The last step, in numbers: the update rule with the value of every piece under it,
 * and the code that computed it, line by line. Pointing at a piece shows what it speaks
 * of: a cell on the board, or a slider.
 */
import { useEffect, useState, useSyncExternalStore } from 'react';
import Tex from '@/components/site/Tex';
import { FORMULAS, aside, waiting, type Piece } from '@/lib/formulas';
import type { Listing } from '@/lib/listing';
import type { Update } from '@/rl/agent';
import { ACTIONS } from '@/rl/grid';
import { fmt } from './colors';
import type { LabEngine } from './engine';

/** Time on each line when the code is followed after a step. */
const LINE_MS = 260;
/** Rewards written one by one before the dots. */
const WRITTEN = 5;

const number = (v: number) => (v !== 0 && Math.abs(v) < 0.01 ? v.toExponential(1) : fmt(v));

interface Props {
  engine: LabEngine;
  index: number;
  listing?: Listing | null;
  /** The parameter pointed at, here or on a slider. */
  param: string | null;
  onParam: (key: string | null) => void;
  /** The cell under the pointer on the board, for the planners. */
  cell: number | null;
}

export const explains = (id: string): boolean => id in FORMULAS || ['policy_evaluation', 'policy_iteration', 'value_iteration'].includes(id);

export default function StepPanel({ engine, index, listing, param, onParam, cell }: Props) {
  const pane = engine.panes[index];
  const update = engine.update(index);
  const planner = engine.planner(index);
  const line = useLine(update ?? (planner && pane.trainer.count ? planner.V : null), listing?.run.length ?? 0, engine.running);

  return (
    <div className="space-y-5">
      {planner ? <Sweep engine={engine} index={index} cell={cell} /> : <Formula engine={engine} id={pane.info.id} update={update} params={pane.params} param={param} onParam={onParam} />}
      {listing && <Code listing={listing} update={update} at={line} />}
    </div>
  );
}

const quiet = '(prefers-reduced-motion: reduce)';
const watchMotion = (tell: () => void) => {
  const m = window.matchMedia(quiet);
  m.addEventListener('change', tell);
  return () => m.removeEventListener('change', tell);
};

/** Which line of the code is lit: it walks through them after a single step, and stays on all of them while the training runs. Null for all. */
function useLine(step: unknown, lines: number, running: boolean): number | null {
  const still = useSyncExternalStore(watchMotion, () => window.matchMedia(quiet).matches, () => true);
  const [walk, setWalk] = useState<{ step: unknown; at: number }>({ step: null, at: 0 });
  const walking = !!step && !running && !still && !(walk.step === step && walk.at >= lines);
  useEffect(() => {
    if (!walking) return;
    const at = walk.step === step ? walk.at : 0;
    const t = setTimeout(() => setWalk({ step, at: at + 1 }), at === 0 && walk.step !== step ? 0 : LINE_MS);
    return () => clearTimeout(t);
  }, [walking, walk, step]);
  if (!walking) return null;
  return walk.step === step ? walk.at - 1 : 0;
}

// ------------------------------------------------------------ learners
function Formula({ engine, id, update, params, param, onParam }: { engine: LabEngine; id: string; update: Update | null; params: Record<string, number>; param: string | null; onParam: (key: string | null) => void }) {
  const lines = FORMULAS[id];
  const { env } = engine.main;
  const where = (s: number) => `(${env.toCell(s).join(', ')})`;
  const note = update && aside(id, update.n, params);
  return (
    <div>
      <div className="space-y-4 overflow-x-auto pb-1">
        {lines.map((line, i) => (
          <div key={i} className="flex flex-wrap items-start gap-x-1.5 gap-y-2 text-[17px] text-frost sm:w-max sm:flex-nowrap">
            {line.map((piece, k) => (
              <Term key={k} piece={piece} update={update} params={params} lit={!!piece.param && piece.param === param} first={k === 0} onParam={onParam} onCell={(s) => engine.point(s)} />
            ))}
          </div>
        ))}
      </div>
      <p className="mt-3 min-h-5 text-[13px] leading-relaxed text-steel" aria-live={engine.running ? 'off' : 'polite'}>
        {update ? (
          <>
            From cell <span className="font-mono text-frost">{where(update.state)}</span>, going <span className="text-frost">{ACTIONS[update.action]}</span>
            {update.next === null ? ', to the end of the episode: nothing comes after.' : <>, to <span className="font-mono text-frost">{where(update.next)}</span>.</>} {note}
          </>
        ) : engine.rewind !== null ? (
          'Come back to the present to see the next update.'
        ) : engine.main.trainer.totalSteps === 0 ? (
          'Press Step: every piece of the rule gets its number.'
        ) : engine.running ? (
          'Too fast to follow. Slow the training down, or pause it and press Step.'
        ) : (
          waiting(id)
        )}
      </p>
    </div>
  );
}

function Term({ piece, update, params, lit, first, onParam, onCell }: { piece: Piece; update: Update | null; params: Record<string, number>; lit: boolean; first: boolean; onParam: (key: string | null) => void; onCell: (s: number | null) => void }) {
  if (piece.sum) return <Rewards update={update} />;
  if (!piece.value) return <span className="px-0.5 pt-1 text-steel"><Tex math={piece.tex} /></span>;
  const v = update ? update.n[piece.value] : piece.param ? params[piece.param] : undefined;
  const cell = piece.cell && update ? update[piece.cell] : null;
  const on = () => {
    if (piece.param) onParam(piece.param);
    if (cell !== null) onCell(cell);
  };
  const off = () => {
    if (piece.param) onParam(null);
    if (piece.cell) onCell(null);
  };
  const live = !!piece.param || cell !== null;
  return (
    <span
      tabIndex={live ? 0 : undefined}
      onPointerEnter={on}
      onPointerLeave={off}
      onFocus={on}
      onBlur={off}
      className={`flex flex-col items-center rounded-md border px-1.5 pt-1 pb-1.5 transition-colors ${lit ? 'border-flare/70 bg-crimson/20' : live ? 'border-transparent hover:border-flare/50 hover:bg-raised' : 'border-transparent'}`}
    >
      <Tex math={piece.tex} />
      <span className={`mt-1 font-mono text-[13px] ${first ? 'text-gold' : 'text-blush'}`}>{v === undefined ? '·' : number(v)}</span>
    </span>
  );
}

/** r1 + gamma r2 + ..., as long as it can be read. */
function Rewards({ update }: { update: Update | null }) {
  const r = update?.rewards ?? [];
  if (!update || !r.length) return <span className="px-1 pt-1 text-steel">…</span>;
  const { gamma, future = 0 } = update.n;
  const power = (k: number) => (k === 0 ? '' : k === 1 ? `${number(gamma)}·` : `${number(gamma)}${SUPER(k)}·`);
  return (
    <span className="pt-1.5 font-mono text-[13px] text-blush">
      {r.slice(0, WRITTEN).map((v, k) => `${k ? ' + ' : ''}${power(k)}${v < 0 && k ? `(${number(v)})` : number(v)}`)}
      {r.length > WRITTEN && ` + … (${r.length} rewards)`}
      {update.next !== null && <span className="text-frost">{` + ${power(r.length)}${future < 0 ? `(${number(future)})` : number(future)}`}</span>}
    </span>
  );
}
const SUPER = (k: number) => [...String(k)].map((d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)]).join('');

// ------------------------------------------------------------ planners
/** What the last sweep did to one state: the value of each action, and what came out of them. */
function Sweep({ engine, index, cell }: { engine: LabEngine; index: number; cell: number | null }) {
  const planner = engine.planner(index)!;
  const { env, info, trainer } = engine.panes[index];
  const open = (s: number) => !env.isTerminal(s) && env.tile(s) !== '#';
  const s = cell !== null && cell < env.nStates && open(cell) ? cell : env.starts[0];
  const average = info.id === 'policy_evaluation';
  const improving = info.id === 'policy_iteration';
  const q = planner.qFromV(improving ? planner.V : planner.before)[s];
  const best = Math.max(...q);
  const at = `V(${env.toCell(s).join(',')})`;
  if (!trainer.count) return <p className="text-[13px] text-steel">Press Step for one {info.unit}, then point at a cell: here is what it did there.</p>;
  return (
    <div>
      <p className="text-[13px] text-steel">
        Cell <span className="font-mono text-frost">({env.toCell(s).join(', ')})</span>. Point at another one on the board to see its numbers.
      </p>
      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
        {ACTIONS.map((a, i) => {
          const chosen = average || q[i] >= best - 1e-9;
          return (
            <div key={a} className={`rounded-md border px-3 py-2 ${chosen ? 'border-flare/60 bg-crimson/10' : 'border-line'}`}>
              <p className="text-xs text-steel">{a}</p>
              <p className="font-mono text-sm text-blush">{number(q[i])}</p>
              <p className="mt-1 font-mono text-[11px] leading-relaxed text-steel">
                {env.P[s][i].map((o, k) => (
                  <span key={k} className="block whitespace-nowrap">
                    {o.p < 1 && `${o.p.toFixed(2)}·`}[{number(o.reward)}
                    {!o.done && ` + ${number(planner.gamma)}·${number((improving ? planner.V : planner.before)[o.next])}`}]
                  </span>
                ))}
              </p>
            </div>
          );
        })}
      </div>
      <p className="mt-3 font-mono text-[13px] text-steel">
        {improving ? (
          <>
            new policy = <span className="text-gold">{ACTIONS.filter((_, i) => q[i] >= best - 1e-9).join(' or ')}</span>, the best of the four
          </>
        ) : (
          <>
            {at} = {average ? 'mean' : 'max'} of the four = <span className="text-gold">{number(planner.V[s])}</span>, it was {number(planner.before[s])}
          </>
        )}
      </p>
    </div>
  );
}

// ------------------------------------------------------------ code
function Code({ listing, update, at }: { listing: Listing; update: Update | null; at: number | null }) {
  const lit = new Map(listing.run.map((r, i) => [r.line, { ...r, i }]));
  return (
    <figure className="overflow-hidden rounded-lg border border-line bg-ink/60">
      <figcaption className="border-b border-line px-4 py-2 text-xs text-steel">
        The code that runs on this page, <span className="font-mono">{listing.file.split('/').pop()}</span>
      </figcaption>
      <pre className="overflow-x-auto py-2 font-mono text-[12.5px] leading-[1.7]">
        {listing.lines.map((text, k) => {
          const run = lit.get(k);
          const on = run && (at === null ? !!update : run.i === at);
          const passed = run && (at === null || run.i <= at);
          const value = passed && run.shows && update ? update.n[run.shows] : undefined;
          return (
            <span key={k} className={`flex w-max min-w-full border-l-2 px-4 transition-colors duration-150 ${on ? 'border-flare bg-crimson/15' : 'border-transparent'}`}>
              <span className={run ? 'text-frost' : /^\s*(\/\/|\/?\*)/.test(text) ? 'text-steel/80' : 'text-frost/65'}>{text || ' '}</span>
              {value !== undefined && <span className="pl-6 text-blush">{number(value)}</span>}
            </span>
          );
        })}
      </pre>
    </figure>
  );
}
