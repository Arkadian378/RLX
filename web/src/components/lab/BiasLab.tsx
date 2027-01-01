'use client';

/**
 * Maximization bias (S&B Example 6.7), averaged over many runs: Q-learning falls
 * for the noise, Double Q-learning mostly does not.
 */
import { useDeferredValue, useMemo, useState } from 'react';
import { Dices } from 'lucide-react';
import { MEAN, runBias } from '@/rl/algorithms/maximization';
import type { ParamSpec } from '@/rl/registry';
import Chart from './Chart';
import { C, css, fmt, type RGB } from './colors';
import { linkOf } from './link-values';
import ParamSlider from './ParamSlider';
import ShareButton from './ShareButton';
import { Btn, Section } from './ui';
import { useLink } from './useLink';

const EPISODES = 300;
const RUNS = 600;
const DEFAULTS = { alpha: 0.1, epsilon: 0.1, arms: 10 };
type Params = typeof DEFAULTS;

const SPECS: ParamSpec[] = [
  { key: 'arms', label: 'actions in B', symbol: 'k', min: 1, max: 60, step: 1, default: 10, hint: 'Every one pays -0.1 on average, with a lot of noise. The more there are, the luckier the luckiest looks.' },
  { key: 'alpha', label: 'step size', symbol: '\\alpha', min: 0.01, max: 1, step: 0.01, default: 0.1, hint: 'How far each update moves the estimate toward its target.' },
  { key: 'epsilon', label: 'exploration', symbol: '\\varepsilon', min: 0, max: 0.5, step: 0.01, default: 0.1, hint: 'Probability of a random action. Half of those go left, whatever the agent believes.' },
];
const LEARNERS: { name: string; double: boolean; color: RGB }[] = [
  { name: 'Q-learning', double: false, color: C.frost },
  { name: 'Double Q-learning', double: true, color: C.flare },
];

/** How often each of the two goes left in its last 50 episodes, in %. */
const atTheEnd = (wentLeft: number[]) => wentLeft.slice(-50).reduce((a, b) => a + b, 0) / 50;
const study = (params: Params, seed: number) => LEARNERS.map((l) => runBias(l.double, params, EPISODES, RUNS, seed));
/** The mission: Q-learning fooled at least this often, Double Q-learning at most this often. */
const FOOLED = 50;
const WISE = 15;

export default function BiasLab({ onFooled }: { onFooled?: () => void }) {
  const [params, setParams] = useState(DEFAULTS);
  const [seed, setSeed] = useState(0);
  const root = useLink<HTMLDivElement>({ alpha: [0.01, 1], epsilon: [0, 0.5], arms: [1, 60], seed: [0, 1e9] }, (link) => {
    setParams({ alpha: link.alpha ?? DEFAULTS.alpha, epsilon: link.epsilon ?? DEFAULTS.epsilon, arms: Math.round(link.arms ?? DEFAULTS.arms) });
    setSeed(link.seed ?? 0);
  });

  // Hundreds of thousands of episodes at every move of a slider: let the slider go first.
  const shown = useDeferredValue(params);
  const shownSeed = useDeferredValue(seed);
  const runs = useMemo(() => study(shown, shownSeed), [shown, shownSeed]);
  const ends = runs.map((r) => atTheEnd(r.wentLeft));
  const least = (100 * shown.epsilon) / 2;
  const flat = (v: number) => new Array<number>(EPISODES).fill(v);

  return (
    <div ref={root} className="grid scroll-mt-32 gap-5 lg:grid-cols-[300px_minmax(0,1fr)]">
      <aside className="order-last space-y-4 lg:order-none">
        <Section title="Both learners">
          {SPECS.map((spec) => (
            <ParamSlider
              key={spec.key}
              spec={spec}
              value={params[spec.key as keyof Params]}
              onChange={(v) => {
                const next = { ...params, [spec.key]: v };
                setParams(next);
                if (!onFooled) return;
                const [q, double] = study(next, seed).map((r) => atTheEnd(r.wentLeft));
                if (q >= FOOLED && double <= WISE) onFooled();
              }}
            />
          ))}
          <Btn onClick={() => setSeed(seed + 1)} icon={<Dices size={14} />} title="The same experiment with other luck">
            Seed <span className="font-mono text-blush">{seed}</span>
          </Btn>
        </Section>
      </aside>

      <section className="min-w-0 space-y-4">
        <div className="panel overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-4 py-2.5">
            <p className="text-sm text-steel">
              Going left is a mistake: it is worth <span className="text-ice">−0.1</span>, going right 0. But the rewards on the left are noisy.
            </p>
            <ShareButton link={() => linkOf({ ...params, seed }, { ...DEFAULTS, seed: 0 })} />
          </div>
          <World arms={params.arms} />
        </div>
        <div className="panel p-4">
          <Chart
            title={`Goes left, % of ${RUNS} runs`}
            unit="episode"
            raw
            series={[...LEARNERS.map((l, i) => ({ label: l.name, color: l.color, values: runs[i].wentLeft })), { label: 'the least, with this exploration', color: C.gold, values: flat(least) }]}
          />
          <p className="mt-2 flex flex-wrap gap-x-6 font-mono text-xs text-steel">
            {LEARNERS.map((l, i) => (
              <span key={l.name}>
                {l.name}, last 50 episodes: <span className="text-frost">{ends[i].toFixed(0)}%</span>
              </span>
            ))}
          </p>
        </div>
        <div className="panel p-4">
          <Chart
            title="What they believe going left is worth"
            unit="episode"
            raw
            series={[...LEARNERS.map((l, i) => ({ label: l.name, color: l.color, values: runs[i].belief })), { label: `the truth, ${fmt(MEAN)}`, color: C.gold, values: flat(MEAN) }]}
          />
        </div>
      </section>
    </div>
  );
}

function World({ arms }: { arms: number }) {
  const drawn = Math.min(arms, 24);
  const node = (x: number, label: string, color: RGB, end = false) => (
    <g>
      {end ? <rect x={x - 17} y={83} width={34} height={34} rx={7} fill="var(--color-ink)" stroke={css(color)} strokeWidth={2} /> : <circle cx={x} cy={100} r={23} fill={css(C.tile)} stroke={css(color)} strokeWidth={2} />}
      <text x={x} y={105.5} textAnchor="middle" fontSize={end ? 11 : 17} className={end ? 'fill-steel font-mono' : 'fill-frost'}>
        {label}
      </text>
    </g>
  );
  return (
    <svg viewBox="0 0 900 200" className="block h-auto w-full bg-ink" role="img" aria-label={`From A, right ends the episode and pays 0. Left leads to B, where ${arms} actions pay -0.1 on average.`}>
      {Array.from({ length: drawn }, (_, i) => {
        const y = drawn === 1 ? 100 : 18 + (164 * i) / (drawn - 1);
        return <path key={i} d={`M358,100 C280,100 250,${y} 175,${y}`} fill="none" stroke={css(C.ice, 0.55)} strokeWidth={1.3} />;
      })}
      <text x={28} y={95} fontSize={14} className="fill-ice font-mono">
        {arms} action{arms === 1 ? '' : 's'}
      </text>
      <text x={28} y={116} fontSize={12} className="fill-steel font-mono">
        −0.1 ± 1 each
      </text>
      <path d="M557,100 H410 m12,-7 l-12,7 l12,7" fill="none" stroke={css(C.steel)} strokeWidth={2} />
      <path d="M603,100 H773 m-12,-7 l12,7 l-12,7" fill="none" stroke={css(C.steel)} strokeWidth={2} />
      <text x={483} y={88} textAnchor="middle" fontSize={13} className="fill-steel font-mono">
        left, 0
      </text>
      <text x={688} y={88} textAnchor="middle" fontSize={13} className="fill-steel font-mono">
        right, 0
      </text>
      {node(382, 'B', C.ice)}
      {node(580, 'A', C.frost)}
      {node(792, 'end', C.gold, true)}
    </svg>
  );
}
