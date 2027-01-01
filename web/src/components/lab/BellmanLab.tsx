'use client';

/**
 * The Bellman equation by hand. Pick a square and the lab writes its backup with
 * the numbers on the board: every action, every place it can lead to, and the best.
 * Or hide the result and work it out yourself.
 */
import { useState } from 'react';
import { Check, ChevronsRight, Grid3x3, Pencil, RotateCcw, StepForward } from 'lucide-react';
import { ACTIONS, GridEnv, MOVES, type Tile } from '@/rl/grid';
import { C, css, fmt, inkOn, valueScale, type RGB } from './colors';
import { linkOf } from './link-values';
import ParamSlider from './ParamSlider';
import ShareButton from './ShareButton';
import { Btn, Section, Segmented } from './ui';
import { useLink } from './useLink';

const LAYOUT = ['...G', '.#.H', 'S...'];
/** How close is right, for an answer worked out by hand. */
const CLOSE = 0.011;
const DEFAULTS = { gamma: 0.9, slip: 0, step: -0.1 };
type Policy = 'best' | 'random';

const SPECS = {
  gamma: { key: 'gamma', label: 'discount', symbol: '\\gamma', min: 0, max: 1, step: 0.05, default: 0.9, hint: 'How much a reward one step later is worth.' },
  slip: { key: 'slip', label: 'slip', symbol: 'p', min: 0, max: 0.6, step: 0.1, default: 0, hint: 'Probability of sliding to one of the two sides instead of going straight.' },
  step: { key: 'step', label: 'reward per step', symbol: 'r', min: -0.5, max: 0.1, step: 0.05, default: -0.1, hint: 'What every move pays, on top of +1 at the goal and -1 in the hole.' },
};

const makeWorld = (slip: number, step: number) => new GridEnv({ layout: LAYOUT, rewards: { step, goal: 1, hole: -1 }, slip });

/** What each action is worth from a cell, given the values of the others. */
function lookAhead(env: GridEnv, V: readonly number[], s: number, gamma: number) {
  return env.P[s].map((outcomes) => ({
    outcomes,
    q: outcomes.reduce((sum, o) => sum + o.p * (o.reward + (o.done ? 0 : gamma * V[o.next])), 0),
  }));
}
function backup(env: GridEnv, V: readonly number[], s: number, gamma: number, policy: Policy): number {
  const q = lookAhead(env, V, s, gamma).map((a) => a.q);
  return policy === 'best' ? Math.max(...q) : q.reduce((a, b) => a + b, 0) / q.length;
}

export default function BellmanLab({ onRight }: { onRight?: (count: number) => void }) {
  const [{ gamma, slip, step }, setRules] = useState(DEFAULTS);
  const [V, setV] = useState<number[]>(() => new Array(12).fill(0));
  const [at, setAt] = useState(2);
  const [policy, setPolicy] = useState<Policy>('best');
  const [hidden, setHidden] = useState(false);
  const [guess, setGuess] = useState('');
  const [verdict, setVerdict] = useState<{ right: boolean; value: number } | null>(null);
  const [rights, setRights] = useState(0);
  const [sweeps, setSweeps] = useState(0);

  const env = makeWorld(slip, step);
  const open = (s: number) => env.tile(s) !== '#' && !env.isTerminal(s);
  const swept = (from: number[], g = gamma, e = env) => from.map((v, s) => (e.tile(s) !== '#' && !e.isTerminal(s) ? backup(e, from, s, g, policy) : 0));
  const settle = (from: number[], g = gamma, e = env) => {
    let now = from;
    let n = 0;
    for (; n < 500; n++) {
      const next = swept(now, g, e);
      const change = Math.max(...next.map((v, s) => Math.abs(v - now[s])));
      now = next;
      if (change < 1e-4) break;
    }
    return { now, n: n + 1 };
  };
  const fresh = () => {
    setVerdict(null);
    setGuess('');
  };
  const reset = () => {
    setV(new Array(12).fill(0));
    setSweeps(0);
    fresh();
  };

  const root = useLink<HTMLDivElement>({ gamma: [0, 1], slip: [0, 0.6], step: [-0.5, 0.1], cell: [0, 11], sweeps: [0, 500] }, (link) => {
    const rules = { gamma: link.gamma ?? DEFAULTS.gamma, slip: link.slip ?? DEFAULTS.slip, step: link.step ?? DEFAULTS.step };
    const world = makeWorld(rules.slip, rules.step);
    let now = new Array<number>(12).fill(0);
    for (let i = 0; i < (link.sweeps ?? 0); i++) now = swept(now, rules.gamma, world);
    setRules(rules);
    setV(now);
    setSweeps(link.sweeps ?? 0);
    if (link.cell !== undefined && open(Math.round(link.cell))) setAt(Math.round(link.cell));
    fresh();
  });

  const actions = lookAhead(env, V, at, gamma);
  const value = backup(env, V, at, gamma, policy);
  const top = Math.max(...actions.map((a) => a.q));
  const secret = hidden && !verdict;

  const write = () => {
    setV(V.map((v, s) => (s === at ? value : v)));
    fresh();
  };
  const answer = () => {
    const n = Number(guess.replace(',', '.').replace('−', '-'));
    if (guess.trim() === '' || !Number.isFinite(n)) return;
    const right = Math.abs(n - value) <= CLOSE;
    setVerdict({ right, value });
    if (!right) return;
    setRights(rights + 1);
    onRight?.(rights + 1);
  };

  return (
    <div ref={root} className="grid scroll-mt-20 gap-5 lg:grid-cols-[300px_minmax(0,1fr)]">
      <aside className="order-last space-y-4 lg:order-none">
        <Section title="The rules of this world">
          {Object.values(SPECS).map((spec) => (
            <ParamSlider
              key={spec.key}
              spec={spec}
              value={{ gamma, slip, step }[spec.key as keyof typeof DEFAULTS]}
              onChange={(v) => {
                setRules({ ...{ gamma, slip, step }, [spec.key]: v });
                fresh();
              }}
            />
          ))}
        </Section>
        <Section title="Who is moving">
          <Segmented
            value={policy}
            options={[
              ['best', 'always the best action'],
              ['random', 'at random'],
            ]}
            onChange={(p) => {
              setPolicy(p);
              fresh();
            }}
          />
          <p className="text-xs leading-relaxed text-steel">{policy === 'best' ? 'The value of a square is that of its best action.' : 'The value of a square is the average over its four actions.'}</p>
        </Section>
      </aside>

      <section className="min-w-0 space-y-4">
        <div className="panel flex flex-wrap items-center gap-1.5 p-3">
          <Btn primary onClick={write} disabled={secret} icon={<StepForward size={14} />} title="Write the result on the board">
            Update this square
          </Btn>
          <Btn
            onClick={() => {
              setV(swept(V));
              setSweeps(sweeps + 1);
              fresh();
            }}
            icon={<Grid3x3 size={14} />}
          >
            Update all of them
          </Btn>
          <Btn
            onClick={() => {
              const { now, n } = settle(V);
              setV(now);
              setSweeps(sweeps + n);
              fresh();
            }}
            icon={<ChevronsRight size={14} />}
          >
            Until nothing changes
          </Btn>
          <Btn onClick={reset} icon={<RotateCcw size={14} />}>
            Reset
          </Btn>
          <span className="ml-auto flex items-center gap-3 font-mono text-xs text-steel">
            <span>
              <span className="text-frost">{sweeps}</span> sweeps
            </span>
            <ShareButton link={() => linkOf({ gamma, slip, step, cell: at, sweeps }, DEFAULTS)} />
          </span>
        </div>

        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <div className="panel p-4">
            <Board
              env={env}
              V={V}
              at={at}
              leads={new Set(actions.flatMap((a) => a.outcomes.map((o) => o.next)))}
              arrows={sweeps > 0 && !secret && policy === 'best'}
              gamma={gamma}
              onPick={(s) => {
                if (!open(s)) return;
                setAt(s);
                fresh();
              }}
            />
            <p className="mt-3 text-xs text-steel">Click a square. Gold is the goal, +1. Ice is the hole, -1. Both end the episode.</p>
          </div>

          <div className="panel flex flex-col p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-base font-semibold text-frost">The backup of this square</h3>
              <Btn
                active={hidden}
                onClick={() => {
                  setHidden(!hidden);
                  fresh();
                }}
                icon={<Pencil size={13} />}
                className="!py-1.5 text-xs"
              >
                {hidden ? 'Show the results' : 'Work it out yourself'}
              </Btn>
            </div>
            <ul className="mt-4 space-y-2 font-mono text-[13px]">
              {actions.map(({ outcomes, q }, a) => {
                const best = policy === 'best' && Math.abs(q - top) < 1e-9;
                return (
                  <li key={a} className={`rounded-md border px-3 py-2 ${best && !secret ? 'border-gold/60' : 'border-line'}`}>
                    <div className="flex items-baseline justify-between gap-3">
                      <span className="text-frost">{ACTIONS[a]}</span>
                      <span className={best && !secret ? 'text-gold' : 'text-blush'}>{secret ? '?' : fmt(q)}</span>
                    </div>
                    <p className="mt-1 leading-relaxed text-steel">
                      {outcomes.map((o, i) => (
                        <span key={i} className="mr-1 inline-block">
                          {i > 0 && '+ '}
                          {outcomes.length > 1 && `${Number(o.p.toFixed(2))} × `}({num(o.reward)}
                          {o.done ? '' : ` + ${Number(gamma.toFixed(2))} × ${num(V[o.next])}`})
                        </span>
                      ))}
                    </p>
                  </li>
                );
              })}
            </ul>
            <div className="mt-auto pt-4">
              {hidden ? (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    answer();
                  }}
                  className="flex flex-wrap items-center gap-2"
                >
                  <label className="text-sm text-frost">
                    The new value is{' '}
                    <input
                      inputMode="decimal"
                      value={guess}
                      onChange={(e) => setGuess(e.target.value)}
                      disabled={!!verdict}
                      className="w-24 rounded-md border border-line bg-raised px-2 py-1.5 font-mono text-frost"
                      placeholder="0.00"
                    />
                  </label>
                  {verdict ? <Btn onClick={write}>Write it and go on</Btn> : <Btn onClick={answer}>Check</Btn>}
                  <p aria-live="polite" className={`flex w-full items-center gap-2 text-sm ${verdict?.right ? 'text-gold' : 'text-ice'}`}>
                    {verdict && (verdict.right ? <><Check size={15} /> Right: {fmt(verdict.value)}</> : `It is ${fmt(verdict.value)}. The rows above now show every action.`)}
                  </p>
                </form>
              ) : (
                <p className="font-mono text-sm text-steel">
                  new value = {policy === 'best' ? 'the largest' : 'their mean'} = <span className="text-lg text-frost">{fmt(value)}</span>
                  <span className="ml-3">it was {fmt(V[at])}</span>
                </p>
              )}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}

const num = (v: number) => (v < 0 ? `−${Math.abs(Number(v.toFixed(2)))}` : String(Number(v.toFixed(2))));

const SIZE = 100;
function Board({ env, V, at, leads, arrows, gamma, onPick }: { env: GridEnv; V: number[]; at: number; leads: Set<number>; arrows: boolean; gamma: number; onPick: (s: number) => void }) {
  const scale = valueScale([...V, -1, 1], () => true);
  return (
    <svg viewBox={`0 0 ${env.cols * SIZE} ${env.rows * SIZE}`} className="h-auto w-full" role="group" aria-label="The world: pick a square">
      {V.map((v, s) => {
        const tile: Tile = env.tile(s);
        if (tile === '#') return null;
        const [r, c] = env.toCell(s);
        const end = env.isTerminal(s);
        const face: RGB = end ? C.tile : scale.color(v);
        const ring = s === at ? C.frost : tile === 'G' ? C.gold : tile === 'H' ? C.ice : leads.has(s) ? C.steel : null;
        const q = arrows && !end ? lookAhead(env, V, s, gamma).map((a) => a.q) : [];
        const best = q.length ? q.indexOf(Math.max(...q)) : -1;
        const [dr, dc] = best >= 0 ? MOVES[best] : [0, 0];
        return (
          <g
            key={s}
            role={end ? undefined : 'button'}
            tabIndex={end ? undefined : 0}
            aria-label={end ? undefined : `row ${r + 1}, column ${c + 1}, value ${fmt(v)}`}
            aria-pressed={end ? undefined : s === at}
            className={end ? '' : 'cursor-pointer outline-none [&:focus-visible>rect]:stroke-blush'}
            onClick={() => onPick(s)}
            onKeyDown={(e) => {
              if (e.key !== 'Enter' && e.key !== ' ') return;
              e.preventDefault();
              onPick(s);
            }}
          >
            <rect x={c * SIZE + 4} y={r * SIZE + 4} width={SIZE - 8} height={SIZE - 8} rx={9} fill={css(face)} stroke={css(ring ?? C.slate)} strokeWidth={s === at ? 4 : 2} strokeDasharray={s !== at && leads.has(s) && !end ? '5 5' : undefined} style={{ transition: 'fill 0.3s' }} />
            <text x={(c + 0.5) * SIZE} y={(r + 0.5) * SIZE + (best >= 0 ? 0 : 8)} textAnchor="middle" fontSize={23} fill={css(end ? ring! : inkOn(face))} className="font-mono">
              {end ? (tile === 'G' ? '+1' : '−1') : num(v)}
            </text>
            {best >= 0 && (
              <path
                d={`M${(c + 0.5) * SIZE - dc * 11 - dr * 7},${r * SIZE + 72 - dr * 11 - dc * 7} L${(c + 0.5) * SIZE + dc * 9},${r * SIZE + 72 + dr * 9} L${(c + 0.5) * SIZE - dc * 11 + dr * 7},${r * SIZE + 72 - dr * 11 + dc * 7}`}
                fill="none"
                stroke={css(inkOn(face), 0.8)}
                strokeWidth={3.5}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            )}
          </g>
        );
      })}
    </svg>
  );
}
