'use client';

/**
 * TD(0) and Monte Carlo watching the same random walk (S&B Example 6.2). Both guess
 * the value of every state; the gold line is the truth, which they cannot see.
 */
import { useDeferredValue, useMemo, useState } from 'react';
import { Dices, FastForward, Pause, Play, RotateCcw, SkipForward, StepForward } from 'lucide-react';
import { Predictor, RandomWalk, averageError, rmsError, type Method, type WalkStep } from '@/rl/algorithms/prediction';
import type { ParamSpec } from '@/rl/registry';
import Chart from './Chart';
import { C, css, fmt, type RGB } from './colors';
import { linkOf } from './link-values';
import ParamSlider from './ParamSlider';
import ShareButton from './ShareButton';
import { Btn, Section, Segmented } from './ui';
import { useLink } from './useLink';
import { useTicker } from './useTicker';

const EPISODES = 100;
const WALKS = 100;
const SIZES = ['5', '9', '19'] as const;
type Size = (typeof SIZES)[number];

const LEARNERS: { method: Method; name: string; color: RGB; spec: ParamSpec }[] = [
  { method: 'td', name: 'TD(0)', color: C.flare, spec: { key: 'alpha', label: 'step size of TD(0)', symbol: '\\alpha', min: 0.01, max: 0.5, step: 0.01, default: 0.1, hint: 'Moves V after every step, toward the reward plus the next guess.' } },
  { method: 'mc', name: 'Monte Carlo', color: C.frost, spec: { key: 'mc', label: 'step size of Monte Carlo', symbol: '\\alpha', min: 0.01, max: 0.5, step: 0.01, default: 0.02, hint: 'Moves V when the episode ends, toward the return that followed.' } },
];
const DEFAULTS = { alpha: 0.1, mc: 0.02 };

interface Run {
  walk: RandomWalk;
  learners: Predictor[];
  last: WalkStep | null;
}
const start = (n: number, seed: number, alphas: typeof DEFAULTS): Run => ({
  walk: new RandomWalk(n, seed),
  learners: LEARNERS.map((l) => new Predictor(l.method, n, l.method === 'td' ? alphas.alpha : alphas.mc)),
  last: null,
});
/** One step of the walk, seen by both. True when the episode ended. */
function move(run: Run): boolean {
  const step = run.walk.step();
  for (const l of run.learners) l.observe(step);
  run.last = step;
  return step.next === null;
}
const play = (run: Run, episodes: number) => {
  for (let e = 0; e < episodes; ) if (move(run)) e++;
};

export default function PredictionLab({ onError }: { onError?: (td: number) => void }) {
  const [size, setSize] = useState<Size>('5');
  const [alphas, setAlphas] = useState(DEFAULTS);
  const [seed, setSeed] = useState(0);
  const [running, setRunning] = useState(false);
  const [speed, setSpeed] = useState<'slow' | 'fast'>('slow');
  const [run, setRun] = useState(() => start(5, 0, DEFAULTS));
  const [, setTick] = useState(0);
  const draw = () => setTick((t) => t + 1);
  const n = Number(size);

  useTicker(running, speed === 'slow' ? 3 : 240, () => move(run), draw);

  const again = (s = seed, count = n, a = alphas) => {
    setRun(start(count, s, a));
    setSeed(s);
  };
  const act = (what: () => void) => () => {
    setRunning(false);
    what();
    draw();
  };

  const root = useLink<HTMLDivElement>({ alpha: [0.01, 0.5], mc: [0.01, 0.5], states: [5, 19], seed: [0, 1e9], train: [0, 5000] }, (link) => {
    const next = { alpha: link.alpha ?? DEFAULTS.alpha, mc: link.mc ?? DEFAULTS.mc };
    const count = SIZES.find((s) => Number(s) === link.states) ?? '5';
    const fresh = start(Number(count), link.seed ?? 0, next);
    play(fresh, Math.round(link.train ?? 0));
    setRunning(false);
    setAlphas(next);
    setSize(count);
    setSeed(link.seed ?? 0);
    setRun(fresh);
  });

  // The average takes a few milliseconds: let the slider move first.
  const shown = useDeferredValue(alphas);
  const errors = useMemo(() => LEARNERS.map((l) => averageError(l.method, l.method === 'td' ? shown.alpha : shown.mc, n, EPISODES, WALKS)), [shown, n]);

  const { truth } = run.walk;
  const [td] = run.learners;

  return (
    <div ref={root} className="grid scroll-mt-32 gap-5 lg:grid-cols-[300px_minmax(0,1fr)]">
      <aside className="order-last space-y-4 lg:order-none">
        <Section title="The walk">
          <div className="flex items-center gap-2 text-[13px] text-steel">
            states
            <Segmented
              value={size}
              options={SIZES.map((s) => [s, s] as const)}
              onChange={(s) => {
                setSize(s);
                setRunning(false);
                again(seed, Number(s));
              }}
            />
          </div>
          <p className="text-xs leading-relaxed text-steel">Start in the middle, go left or right by chance. Leaving on the right pays 1, on the left 0. There is nothing to choose: only values to learn.</p>
        </Section>
        <Section title="Learners">
          {LEARNERS.map((l, i) => (
            <div key={l.method} className={i ? 'border-t border-line pt-4' : ''}>
              <p className="mb-3 flex items-center gap-2 font-semibold text-frost">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: css(l.color) }} /> {l.name}
              </p>
              <ParamSlider
                spec={l.spec}
                value={alphas[l.spec.key as keyof typeof DEFAULTS]}
                onChange={(v) => {
                  const next = { ...alphas, [l.spec.key]: v };
                  setAlphas(next);
                  run.learners[i].alpha = v;
                  if (l.method === 'td') onError?.(averageError('td', v, n, EPISODES, WALKS)[EPISODES]);
                }}
              />
            </div>
          ))}
        </Section>
      </aside>

      <section className="min-w-0 space-y-4">
        <div className="panel overflow-hidden">
          <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-line px-4 py-3">
            <div className="flex flex-wrap gap-x-5 gap-y-1 text-sm">
              <Key color={C.gold}>the truth</Key>
              {LEARNERS.map((l) => (
                <Key key={l.method} color={l.color}>
                  {l.name}
                </Key>
              ))}
            </div>
            <span className="font-mono text-xs text-steel">
              <span className="text-frost">{td.episodes.toLocaleString('en')}</span> episodes
            </span>
          </div>
          <Walk truth={truth} learners={run.learners} at={run.walk.state} />
          <div className="grid gap-x-6 gap-y-1 border-t border-line px-4 py-3 font-mono text-xs text-steel md:grid-cols-2">
            {run.learners.map((l, i) => (
              <p key={l.method} className="min-h-4">
                <span style={{ color: css(LEARNERS[i].color) }}>{LEARNERS[i].name}</span> {describe(l, run.last, n)}
              </p>
            ))}
          </div>
        </div>

        <div className="panel flex flex-wrap items-center gap-1.5 p-3">
          <Btn primary onClick={() => setRunning(!running)} icon={running ? <Pause size={14} /> : <Play size={14} />} className="min-w-28">
            {running ? 'Pause' : run.last ? 'Resume' : 'Walk'}
          </Btn>
          <Btn onClick={act(() => move(run))} icon={<StepForward size={14} />}>
            Step
          </Btn>
          <Btn onClick={act(() => play(run, 1))} icon={<SkipForward size={14} />} title="Finish the episode">
            Episode
          </Btn>
          <Btn onClick={act(() => play(run, 100))} icon={<FastForward size={14} />} title="100 more episodes">
            +100
          </Btn>
          <Btn onClick={act(() => again())} icon={<RotateCcw size={14} />}>
            Reset
          </Btn>
          <Btn onClick={act(() => again(seed + 1))} icon={<Dices size={14} />} title="Start again with other luck">
            Seed <span className="font-mono text-blush">{seed}</span>
          </Btn>
          <Segmented
            value={speed}
            options={[
              ['slow', 'step by step'],
              ['fast', 'fast'],
            ]}
            onChange={setSpeed}
          />
          <span className="ml-auto flex items-center gap-3 font-mono text-xs text-steel">
            <ShareButton link={() => linkOf({ ...alphas, states: n, seed, train: td.episodes }, { ...DEFAULTS, states: 5, seed: 0, train: 0 })} />
          </span>
        </div>

        <div className="panel p-4">
          <Chart title={`Error over ${EPISODES} episodes, mean of ${WALKS} walks (the lower the better)`} unit="episode" series={LEARNERS.map((l, i) => ({ label: l.name, color: l.color, values: errors[i].slice(1) }))} raw />
          <p className="mt-2 flex flex-wrap gap-x-6 font-mono text-xs text-steel">
            {LEARNERS.map((l, i) => (
              <span key={l.method}>
                {l.name}, at the end: <span className="text-frost">{errors[i][EPISODES].toFixed(3)}</span>, in this run: <span className="text-frost">{rmsError(run.learners[i].V, truth).toFixed(3)}</span>
              </span>
            ))}
          </p>
        </div>
      </section>
    </div>
  );
}

/** The states have letters when there are few of them, as in the book. */
const nameOf = (s: number, n: number) => (n <= 9 ? 'ABCDEFGHI'[s] : String(s + 1));

function describe(l: Predictor, last: WalkStep | null, n: number): string {
  if (!last) return 'has seen nothing yet';
  if (!l.lastUpdates.length) return 'waits for the end of the episode';
  const [u] = l.lastUpdates;
  const what = `V(${nameOf(u.state, n)}): ${fmt(u.from)} → ${fmt(u.to)}, toward ${fmt(u.target)}`;
  return l.lastUpdates.length > 1 ? `updates ${l.lastUpdates.length} steps at once. First ${what}` : what;
}

function Key({ color, children }: { color: RGB; children: React.ReactNode }) {
  return (
    <span className="flex items-center gap-2 text-frost">
      <span className="h-0.5 w-5 rounded" style={{ background: css(color) }} /> {children}
    </span>
  );
}

const W = 900;
const H = 330;
function Walk({ truth, learners, at }: { truth: number[]; learners: Predictor[]; at: number }) {
  const n = truth.length;
  const gap = W / (n + 2);
  const X = (s: number) => gap * (s + 1.5);
  const Y = (v: number) => 24 + 210 * (1 - v);
  const floor = 285;
  const line = (ys: readonly number[]) => ys.map((y, s) => `${s ? 'L' : 'M'}${X(s).toFixed(1)},${Y(y).toFixed(1)}`).join('');
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full bg-ink" role="img" aria-label="The value of each state: the truth and the two guesses">
      {[0, 0.5, 1].map((v) => (
        <g key={v}>
          <line x1={gap * 0.9} x2={W - gap * 0.9} y1={Y(v)} y2={Y(v)} stroke="var(--color-line)" />
          <text x={gap * 0.9 - 8} y={Y(v) + 4} textAnchor="end" fontSize={12} className="fill-steel font-mono">
            {v}
          </text>
        </g>
      ))}
      <path d={line(truth)} fill="none" stroke={css(C.gold)} strokeWidth={2} strokeDasharray="6 5" />
      {learners.map((l, i) => (
        <g key={l.method}>
          <path d={line(l.V)} fill="none" stroke={css(LEARNERS[i].color, 0.9)} strokeWidth={2.5} strokeLinejoin="round" />
          {l.V.map((v, s) => (
            <circle key={s} cx={X(s)} cy={Y(v)} r={n > 9 ? 3.5 : 5.5} fill={css(LEARNERS[i].color)} />
          ))}
        </g>
      ))}
      <line x1={X(-1)} x2={X(n)} y1={floor} y2={floor} stroke="var(--color-line)" strokeWidth={2} />
      {[-1, n].map((s) => (
        <g key={s}>
          <rect x={X(s) - 15} y={floor - 15} width={30} height={30} rx={6} fill="var(--color-ink)" stroke={css(s < 0 ? C.steel : C.gold)} strokeWidth={2} />
          <text x={X(s)} y={floor + 5} textAnchor="middle" fontSize={14} className="font-mono" fill={css(s < 0 ? C.steel : C.gold)}>
            {s < 0 ? 0 : 1}
          </text>
        </g>
      ))}
      {truth.map((_, s) => (
        <g key={s}>
          <circle cx={X(s)} cy={floor} r={n > 9 ? 11 : 15} fill={css(s === at ? C.crimson : C.tile)} stroke={css(s === at ? C.flare : C.slate)} strokeWidth={2} />
          <text x={X(s)} y={floor + 4.5} textAnchor="middle" fontSize={n > 9 ? 11 : 14} className="fill-frost">
            {nameOf(s, n)}
          </text>
        </g>
      ))}
    </svg>
  );
}
