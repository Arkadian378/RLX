'use client';

/**
 * Importance sampling: the value of a policy that never plays, from the episodes of
 * another one. The two ways to weigh them see the same episodes (S&B Examples 5.4, 5.5).
 */
import { useDeferredValue, useMemo, useState } from 'react';
import { Dices, FastForward, Pause, Play, RotateCcw, StepForward } from 'lucide-react';
import { ImportanceSampler, PROBLEMS, samplingError, type OffPolicyProblem } from '@/rl/algorithms/off_policy';
import { Rng } from '@/rl/random';
import type { ParamSpec } from '@/rl/registry';
import Chart from './Chart';
import { C, css, fmt, type RGB } from './colors';
import { linkOf } from './link-values';
import ParamSlider from './ParamSlider';
import ShareButton from './ShareButton';
import { Btn, Chip, Section, Segmented } from './ui';
import { useLink } from './useLink';
import { useTicker } from './useTicker';

const EPISODES = 1000;
const RUNS = 100;
/** Runs drawn together, and how far they go. */
const THREADS = 10;
const FAR = 100_000;
const WAYS: { key: 'ordinary' | 'weighted'; name: string; color: RGB; says: string }[] = [
  { key: 'weighted', name: 'weighted', color: C.flare, says: 'divides by the sum of the ratios' },
  { key: 'ordinary', name: 'ordinary', color: C.frost, says: 'divides by the number of episodes' },
];

interface Run {
  sampler: ImportanceSampler;
  curves: { ordinary: number[]; weighted: number[] };
}
const start = (problem: OffPolicyProblem, b: number, seed: number): Run => ({ sampler: new ImportanceSampler(problem, b, new Rng(seed)), curves: { ordinary: [], weighted: [] } });
const MOST = 20_000;
function play(run: Run, episodes: number) {
  for (let i = 0; i < episodes && run.sampler.n < MOST; i++) {
    run.sampler.episode();
    run.curves.ordinary.push(run.sampler.ordinary);
    run.curves.weighted.push(run.sampler.weighted);
  }
}

export default function SamplingLab({ onError }: { onError?: (ordinary: number) => void }) {
  const [problem, setProblem] = useState(PROBLEMS[0]);
  const [b, setB] = useState(problem.b);
  const [seed, setSeed] = useState(0);
  const [running, setRunning] = useState(false);
  const [speed, setSpeed] = useState<'slow' | 'fast'>('slow');
  const [run, setRun] = useState(() => start(PROBLEMS[0], PROBLEMS[0].b, 0));
  const [, setTick] = useState(0);
  const draw = () => setTick((t) => t + 1);
  const { sampler, curves } = run;

  useTicker(running, speed === 'slow' ? 2 : 600, () => play(run, 1), draw);

  const again = (p = problem, behaviour = b, s = seed) => {
    setRunning(false);
    setProblem(p);
    setB(behaviour);
    setSeed(s);
    setRun(start(p, behaviour, s));
  };
  const act = (what: () => void) => () => {
    setRunning(false);
    what();
    draw();
  };
  const judge = (p: OffPolicyProblem, behaviour: number) => p.id === 'loop' && onError?.(samplingError(p, behaviour, EPISODES, RUNS).ordinary[EPISODES - 1]);

  const root = useLink<HTMLDivElement>({ b: [0.05, 0.99], blackjack: [0, 1], seed: [0, 1e9], train: [0, MOST] }, (link) => {
    const p = PROBLEMS[link.blackjack ? 1 : 0];
    const behaviour = link.b ?? p.b;
    again(p, behaviour, link.seed ?? 0);
    const fresh = start(p, behaviour, link.seed ?? 0);
    play(fresh, Math.round(link.train ?? 0));
    setRun(fresh);
  });

  const spec: ParamSpec = { key: 'b', label: `behaviour: probability of ${problem.action}`, symbol: 'b', min: 0.05, max: 0.99, step: 0.01, default: problem.b, hint: 'The policy that plays. The one we want to know about never does.' };
  // A hundred runs take a moment: let the slider move first.
  const shown = useDeferredValue(b);
  const errors = useMemo(() => samplingError(problem, shown, EPISODES, RUNS), [problem, shown]);
  const threads = useMemo(() => bundle(problem, shown), [problem, shown]);
  const { last } = sampler;

  return (
    <div ref={root} className="grid scroll-mt-32 gap-5 lg:grid-cols-[300px_minmax(0,1fr)]">
      <aside className="order-last space-y-4 lg:order-none">
        <Section title="What to guess">
          <div className="flex flex-wrap gap-1.5">
            {PROBLEMS.map((p) => (
              <Chip key={p.id} active={p.id === problem.id} onClick={() => again(p, p.b)}>
                {p.label}
              </Chip>
            ))}
          </div>
          <p className="text-xs leading-relaxed text-steel">{problem.description}</p>
          <p className="font-mono text-xs text-steel">
            true value <span className="text-gold">{problem.truth}</span>
          </p>
        </Section>
        <Section title="Who plays">
          <ParamSlider
            spec={spec}
            value={b}
            onChange={(v) => {
              again(problem, v);
              judge(problem, v);
            }}
          />
        </Section>
      </aside>

      <section className="min-w-0 space-y-4">
        <div className="panel overflow-hidden">
          <div className="grid divide-line sm:grid-cols-2 sm:divide-x">
            {WAYS.map(({ key, name, color, says }) => (
              <div key={key} className="px-5 py-4">
                <p className="font-semibold" style={{ color: css(color) }}>
                  {name}
                </p>
                <p className="text-xs text-steel">{says}</p>
                <p className="mt-3 font-mono text-4xl text-frost">{sampler.n ? fmt(sampler[key]) : '–'}</p>
                <p className="mt-1 font-mono text-xs text-steel">{sampler.n ? `off by ${fmt(Math.abs(sampler[key] - problem.truth))}` : 'no episodes yet'}</p>
              </div>
            ))}
          </div>
          <p className="min-h-10 border-t border-line px-5 py-3 font-mono text-xs text-steel">
            {last ? (
              <>
                episode <span className="text-frost">{sampler.n.toLocaleString('en')}</span>: {last.steps} {last.steps === 1 ? 'step' : 'steps'}, return <span className="text-frost">{last.G}</span>,{' '}
                {last.rho ? (
                  <>
                    counts <span className="text-blush">×{last.rho >= 1000 ? last.rho.toExponential(1) : fmt(last.rho)}</span>
                  </>
                ) : (
                  'counts nothing: the target would never do this'
                )}
              </>
            ) : (
              'Play one episode to see how much it counts.'
            )}
          </p>
        </div>

        <div className="panel flex flex-wrap items-center gap-1.5 p-3">
          <Btn primary onClick={() => setRunning(!running)} icon={running ? <Pause size={14} /> : <Play size={14} />} className="min-w-28">
            {running ? 'Pause' : sampler.n ? 'Resume' : 'Play'}
          </Btn>
          <Btn onClick={act(() => play(run, 1))} icon={<StepForward size={14} />}>
            Episode
          </Btn>
          <Btn onClick={act(() => play(run, 1000))} icon={<FastForward size={14} />}>
            +1000
          </Btn>
          <Btn onClick={() => again()} icon={<RotateCcw size={14} />}>
            Reset
          </Btn>
          <Btn onClick={() => again(problem, b, seed + 1)} icon={<Dices size={14} />} title="Start again with other luck">
            Seed <span className="font-mono text-blush">{seed}</span>
          </Btn>
          <Segmented
            value={speed}
            options={[
              ['slow', 'one by one'],
              ['fast', 'fast'],
            ]}
            onChange={setSpeed}
          />
          <span className="ml-auto">
            <ShareButton link={() => linkOf({ b, blackjack: problem.id === 'blackjack' ? 1 : 0, seed, train: sampler.n }, { b: problem.b, blackjack: 0, seed: 0, train: 0 })} />
          </span>
        </div>

        {sampler.n > 1 && (
          <div className="panel p-4">
            <Chart raw title="This run: the two estimates, episode by episode" unit="episode" series={WAYS.map(({ key, name, color }) => ({ label: name, color, values: curves[key] }))} />
          </div>
        )}

        <div className="panel p-4">
          <Chart raw title={`How far off they are, mean of ${RUNS} runs (the lower the better)`} unit="episode" series={WAYS.map(({ key, name, color }) => ({ label: name, color, values: errors[key] }))} />
          <p className="mt-2 flex flex-wrap gap-x-6 font-mono text-xs text-steel">
            {WAYS.map(({ key, name }) => (
              <span key={key}>
                {name}, after {EPISODES}: <span className="text-frost">{errors[key][EPISODES - 1].toFixed(3)}</span>
              </span>
            ))}
          </p>
        </div>

        <div className="panel p-4">
          <Threads threads={threads} truth={problem.truth} />
        </div>
      </section>
    </div>
  );
}

/** Ten runs of the ordinary estimate, read at episodes further and further apart. */
function bundle(problem: OffPolicyProblem, b: number): { at: number[]; runs: number[][] } {
  const at: number[] = [];
  for (let n = 1; n <= FAR; n = Math.max(n + 1, Math.round(n * 1.08))) at.push(n);
  const runs = Array.from({ length: THREADS }, (_, seed) => {
    const s = new ImportanceSampler(problem, b, new Rng(5000 + seed));
    return at.map((n) => {
      while (s.n < n) s.episode();
      return s.ordinary;
    });
  });
  return { at, runs };
}

const W = 640;
const H = 240;
const PAD = { l: 52, r: 12, t: 12, b: 26 };
function Threads({ threads: { at, runs }, truth }: { threads: ReturnType<typeof bundle>; truth: number }) {
  // The early estimates jump: the scale is for what comes after the first few episodes, and the rest is cut.
  const late = runs.flatMap((r) => r.filter((_, i) => at[i] > 30));
  const lo = Math.min(truth - 0.2, ...late);
  const hi = Math.max(truth + 0.2, ...late);
  const X = (n: number) => PAD.l + ((W - PAD.l - PAD.r) * Math.log(n)) / Math.log(at[at.length - 1]);
  const Y = (v: number) => PAD.t + ((H - PAD.t - PAD.b) * (hi - v)) / (hi - lo);
  return (
    <figure>
      <figcaption className="eyebrow mb-2 text-steel">Ten runs of the ordinary estimate, {FAR.toLocaleString('en')} episodes each</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label="Ten runs of the ordinary estimate against the true value">
        <clipPath id="threads">
          <rect x={PAD.l} y={PAD.t} width={W - PAD.l - PAD.r} height={H - PAD.t - PAD.b} />
        </clipPath>
        {[1, 10, 100, 1000, 10_000, 100_000].map((n) => (
          <g key={n}>
            <line x1={X(Math.min(n, at[at.length - 1]))} x2={X(Math.min(n, at[at.length - 1]))} y1={PAD.t} y2={H - PAD.b} stroke="var(--color-line)" />
            <text x={X(Math.min(n, at[at.length - 1]))} y={H - 8} textAnchor={n === 100_000 ? 'end' : 'middle'} fontSize={10} className="fill-steel font-mono">
              {n.toLocaleString('en')}
            </text>
          </g>
        ))}
        {[lo, hi].map((v) => (
          <text key={v} x={PAD.l - 8} y={Y(v) + 4} textAnchor="end" fontSize={10} className="fill-steel font-mono">
            {fmt(v)}
          </text>
        ))}
        <g clipPath="url(#threads)">
          {runs.map((r, k) => (
            <path key={k} d={r.map((v, i) => `${i ? 'L' : 'M'}${X(at[i]).toFixed(1)},${Y(v).toFixed(1)}`).join('')} fill="none" stroke={css(C.frost, 0.55)} strokeWidth={1.4} />
          ))}
          <line x1={PAD.l} x2={W - PAD.r} y1={Y(truth)} y2={Y(truth)} stroke={css(C.gold)} strokeWidth={2} strokeDasharray="6 5" />
        </g>
      </svg>
    </figure>
  );
}
