'use client';

/**
 * The deadly triad: three switches, one for each ingredient. With all of them on, the
 * weights of Baird's counterexample go to infinity; take any away and they do not.
 */
import { useEffect, useEffectEvent, useState } from 'react';
import dynamic from 'next/dynamic';
import { Dices, FastForward, Pause, Play, RotateCcw, StepForward } from 'lucide-react';
import { ALL_LEGS, LAST, Triad, type Legs, type TriadParams } from '@/rl/algorithms/triad';
import { defaultParams, getAlgorithm } from '@/rl/registry';
import Chart from './Chart';
import { C, mix, type RGB } from './colors';
import { linkOf } from './link-values';
import ParamSlider from './ParamSlider';
import ShareButton from './ShareButton';
import { Btn, Section, Segmented } from './ui';
import { useLink } from './useLink';
import { useTicker } from './useTicker';

const TriadScene = dynamic(() => import('./TriadScene'), {
  ssr: false,
  loading: () => <div className="grid h-full place-items-center font-mono text-xs text-steel">Loading 3D…</div>,
});

const INFO = getAlgorithm('deadly_triad')!;
const DEFAULTS = defaultParams(INFO) as unknown as TriadParams;
/** A weight this large will not come back. */
export const EXPLODED = 1000;
/** Steps without an explosion that count as calm. */
const CALM = 2000;
/** Training stops here, or when the numbers are too large to mean anything. */
const MOST = 10_000;
const TOO_LARGE = 1e12;

const LEGS: { key: keyof Legs; name: string; on: string; off: string }[] = [
  { key: 'approximation', name: 'Function approximation', on: 'Seven states share eight weights.', off: 'Every state has a weight of its own: a table.' },
  { key: 'bootstrapping', name: 'Bootstrapping', on: 'The target is the next guess.', off: 'The target is the return that really follows: always 0.' },
  { key: 'offPolicy', name: 'Off-policy', on: 'Who plays goes to the seventh state 1 time in 7, the target always.', off: 'Who plays is the target: always to the seventh.' },
];

interface Run {
  triad: Triad;
  /** Every weight, every EVERY steps. */
  weights: number[][];
  /** The largest it has ever been. */
  peak: number;
}
const EVERY = 10;
const start = (legs: Legs, params: TriadParams, corrected: boolean, seed: number): Run => {
  const triad = new Triad(legs, { ...params }, corrected, seed);
  return { triad, weights: triad.w.map((w) => [w]), peak: triad.size };
};
const over = ({ triad }: Run) => triad.steps >= MOST || triad.size > TOO_LARGE;
function move(run: Run) {
  if (over(run)) return;
  const { triad } = run;
  triad.step();
  run.peak = Math.max(run.peak, triad.size);
  if (triad.steps % EVERY === 0) triad.w.forEach((w, i) => run.weights[i].push(w));
}

const big = (v: number) => (Math.abs(v) >= 10_000 ? v.toExponential(1) : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2));
const WEIGHT: RGB[] = [0, 1, 2, 3, 4, 5].map((i) => mix(C.crimson, C.blush, i / 5));

export default function TriadLab({ onOutcome }: { onOutcome?: (saw: { explosion: boolean; calm: boolean }) => void }) {
  const [legs, setLegs] = useState<Legs>(ALL_LEGS);
  const [corrected, setCorrected] = useState(false);
  const [params, setParams] = useState<TriadParams>(DEFAULTS);
  const [seed, setSeed] = useState(0);
  const [running, setRunning] = useState(false);
  const [speed, setSpeed] = useState<'slow' | 'fast'>('fast');
  const [run, setRun] = useState(() => start(ALL_LEGS, DEFAULTS, false, 0));
  const [, setTick] = useState(0);
  const { triad, weights, peak } = run;
  const whole = legs.approximation && legs.bootstrapping && legs.offPolicy;

  const tell = useEffectEvent(() => onOutcome?.({ explosion: whole && !corrected && peak > EXPLODED, calm: !whole && !corrected && triad.steps >= CALM && peak < EXPLODED }));
  const draw = () => {
    setTick((t) => t + 1);
    if (over(run)) setRunning(false);
  };
  useEffect(() => tell(), [triad.steps]);
  useTicker(running, speed === 'slow' ? 3 : 400, () => move(run), draw);

  const again = (l = legs, c = corrected, p = params, s = seed) => {
    setLegs(l);
    setCorrected(c);
    setParams(p);
    setSeed(s);
    setRun(start(l, p, c, s));
  };
  const act = (steps: number) => () => {
    setRunning(false);
    for (let i = 0; i < steps; i++) move(run);
    draw();
  };

  const root = useLink<HTMLDivElement>(
    { ...Object.fromEntries(INFO.params.map((p) => [p.key, [p.min, p.max] as const])), table: [0, 1], returns: [0, 1], onpolicy: [0, 1], tdc: [0, 1], seed: [0, 1e9], train: [0, MOST] },
    (link) => {
      const l = { approximation: !link.table, bootstrapping: !link.returns, offPolicy: !link.onpolicy };
      const p = { alpha: link.alpha ?? DEFAULTS.alpha, beta: link.beta ?? DEFAULTS.beta, gamma: link.gamma ?? DEFAULTS.gamma };
      setRunning(false);
      again(l, !!link.tdc, p, link.seed ?? 0);
      const fresh = start(l, p, !!link.tdc, link.seed ?? 0);
      for (let i = 0; i < (link.train ?? 0); i++) move(fresh);
      setRun(fresh);
    },
  );

  const { last, values } = { last: triad.last, values: triad.values };
  const names = legs.approximation ? triad.w.map((_, i) => `w${i + 1}`) : triad.w.map((_, i) => `v(${i + 1})`);

  return (
    <div ref={root} className="grid scroll-mt-32 gap-5 lg:grid-cols-[300px_minmax(0,1fr)]">
      <aside className="order-last space-y-4 lg:order-none">
        <Section title="The three ingredients">
          {LEGS.map(({ key, name, on, off }) => (
            <label key={key} className={`flex cursor-pointer items-start gap-3 rounded-md border p-3 transition-colors ${legs[key] ? 'border-crimson bg-crimson/10' : 'border-line'}`}>
              <input type="checkbox" className="mt-1 accent-crimson" checked={legs[key]} onChange={(e) => again({ ...legs, [key]: e.target.checked })} />
              <span>
                <span className={`block text-sm font-semibold ${legs[key] ? 'text-frost' : 'text-steel'}`}>{name}</span>
                <span className="mt-0.5 block text-xs leading-relaxed text-steel">{legs[key] ? on : off}</span>
              </span>
            </label>
          ))}
        </Section>
        <Section title="The update">
          <Segmented
            value={corrected ? 'tdc' : 'semi'}
            options={[
              ['semi', 'semi-gradient'],
              ['tdc', 'TDC'],
            ]}
            onChange={(v) => again(legs, v === 'tdc')}
          />
          <p className="text-xs leading-relaxed text-steel">{corrected ? 'Gradient TD with a correction: a second set of weights learns to predict the error (S&B 11.7).' : 'TD(0) as usual: it follows only part of the gradient.'}</p>
          {INFO.params
            .filter((p) => p.key !== 'beta' || corrected)
            .map((spec) => (
              <ParamSlider
                key={spec.key}
                spec={spec}
                value={params[spec.key as keyof TriadParams]}
                onChange={(v) => {
                  setParams({ ...params, [spec.key]: v });
                  Object.assign(triad.params, { [spec.key]: v });
                }}
              />
            ))}
        </Section>
      </aside>

      <section className="min-w-0 space-y-4">
        <div className="panel overflow-hidden">
          <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-line px-4 py-3">
            <p className="text-sm text-steel">
              Every reward is 0, so every value should be <span className="font-mono text-gold">0</span>. Each step up is ten times more.
            </p>
            <span className="font-mono text-xs text-steel">
              <span className="text-frost">{triad.steps.toLocaleString('en')}</span> steps · largest weight <span className={peak > EXPLODED ? 'text-gold' : 'text-frost'}>{big(triad.size)}</span>
            </span>
          </div>
          <div className="viewport h-[46vh] min-h-80 bg-ink" data-live={running}>
            <TriadScene values={values} last={last} offPolicy={legs.offPolicy} slow={!running || speed === 'slow'} />
          </div>
          <div className="grid grid-cols-4 gap-px border-t border-line bg-line text-center font-mono text-[11px] sm:grid-cols-7">
            {values.map((v, s) => (
              <span key={s} className="bg-panel py-2 text-steel">
                v({s + 1}) <span className="block text-[13px] text-blush">{big(v)}</span>
              </span>
            ))}
            <span className="bg-panel sm:hidden" />
          </div>
          <p className="min-h-10 border-t border-line px-4 py-3 font-mono text-xs text-steel">
            {last
              ? `${last.state + 1} → ${last.next + 1}, ${last.solid ? 'solid' : 'dashed'}: ρ = ${last.rho}, ${last.rho ? `δ = ${big(last.delta)}` : 'nothing to learn: the target would never do this'}`
              : `The target always goes to ${LAST + 1}. Press Train.`}
          </p>
        </div>

        <div className="panel flex flex-wrap items-center gap-1.5 p-3">
          <Btn primary onClick={() => setRunning(!running)} disabled={over(run)} icon={running ? <Pause size={14} /> : <Play size={14} />} className="min-w-28">
            {running ? 'Pause' : triad.steps ? 'Resume' : 'Train'}
          </Btn>
          <Btn onClick={act(1)} disabled={over(run)} icon={<StepForward size={14} />}>
            Step
          </Btn>
          <Btn onClick={act(1000)} disabled={over(run)} icon={<FastForward size={14} />}>
            +1000
          </Btn>
          <Btn onClick={() => again()} icon={<RotateCcw size={14} />}>
            Reset
          </Btn>
          <Btn onClick={() => again(legs, corrected, params, seed + 1)} icon={<Dices size={14} />} title="Start again with other luck">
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
          <span className="ml-auto">
            <ShareButton
              link={() =>
                linkOf(
                  { ...params, table: legs.approximation ? 0 : 1, returns: legs.bootstrapping ? 0 : 1, onpolicy: legs.offPolicy ? 0 : 1, tdc: corrected ? 1 : 0, seed, train: triad.steps },
                  { ...DEFAULTS, table: 0, returns: 0, onpolicy: 0, tdc: 0, seed: 0, train: 0 },
                )
              }
            />
          </span>
        </div>

        <div className="panel p-4">
          <Chart raw title={`The weights, every ${EVERY} steps`} unit="point" series={weights.map((values, i) => ({ label: names[i], color: i < 6 ? WEIGHT[i] : i === 6 ? C.gold : C.ice, values }))} />
        </div>
      </section>
    </div>
  );
}
