'use client';

/**
 * The 10-armed testbed (S&B 2.3), live. Three agents play the same ten slot
 * machines; for each arm you see its true value (the gold mark, hidden from
 * the agents), what each agent believes, how often it pulls it, and how
 * likely it is to pull it next.
 */
import { useEffect, useState } from 'react';
import { Pause, Play, RotateCcw, Shuffle, Sigma } from 'lucide-react';
import { BanditTestbed, EpsilonGreedy, GradientBandit, UCB, runTestbed, type BanditAgent } from '@/rl/algorithms/bandits';
import type { ParamSpec } from '@/rl/registry';
import Chart from './Chart';
import { C, css, fmt, type RGB } from './colors';
import { linkOf } from './link-values';
import ParamSlider from './ParamSlider';
import ShareButton from './ShareButton';
import { useLink } from './useLink';

interface Kind {
  id: string;
  name: string;
  color: RGB;
  params: ParamSpec[];
  make: (params: Record<string, number>, seed: number) => BanditAgent;
}

const KINDS: Kind[] = [
  {
    id: 'eps',
    name: 'ε-greedy',
    color: C.flare,
    params: [
      { key: 'epsilon', label: 'exploration', symbol: '\\varepsilon', min: 0, max: 0.5, step: 0.01, default: 0.1, hint: 'Probability of pulling a random arm.' },
      { key: 'initial', label: 'initial estimate', symbol: 'Q_1', min: 0, max: 5, step: 0.5, default: 0, hint: 'Starting belief for every arm. High values make it try everything (optimism).' },
    ],
    make: (p, seed) => new EpsilonGreedy(10, p, seed),
  },
  {
    id: 'ucb',
    name: 'UCB',
    color: C.frost,
    params: [{ key: 'c', label: 'confidence', symbol: 'c', min: 0, max: 5, step: 0.1, default: 2, hint: 'Weight of the bonus for arms pulled rarely.' }],
    make: (p, seed) => new UCB(10, p, seed),
  },
  {
    id: 'grad',
    name: 'Gradient bandit',
    color: C.ice,
    params: [{ key: 'alpha', label: 'step size', symbol: '\\alpha', min: 0.01, max: 1, step: 0.01, default: 0.1, hint: 'How fast preferences follow surprising rewards.' }],
    make: (p, seed) => new GradientBandit(10, p, seed),
  },
];

const defaults = () => Object.fromEntries(KINDS.map((k) => [k.id, Object.fromEntries(k.params.map((p) => [p.key, p.default]))]));
const PULLS_PER_SECOND = 40;
const PULLS = 1000;
/** Pulls that count as "by the end". */
const LATE = 100;
/** Every parameter has its own name, so a link needs no prefixes: epsilon, initial, c, alpha. */
const RANGES: Record<string, [number, number]> = { ...Object.fromEntries(KINDS.flatMap((k) => k.params.map((p) => [p.key, [p.min, p.max] as [number, number]]))), seed: [0, 1e9], train: [0, PULLS], average: [0, 1] };
const fill = (values: Record<string, number>) => Object.fromEntries(KINDS.map((k) => [k.id, Object.fromEntries(k.params.map((p) => [p.key, values[p.key] ?? p.default]))]));

interface Run {
  bandit: BanditTestbed;
  agents: BanditAgent[];
  /** Each agent plays its own copy of the same machines, so luck is not shared. */
  machines: BanditTestbed[];
  rewards: number[][];
  t: number;
}

function makeRun(seed: number, params: Record<string, Record<string, number>>): Run {
  return {
    bandit: new BanditTestbed(10, seed),
    machines: KINDS.map(() => new BanditTestbed(10, seed)),
    agents: KINDS.map((k, i) => k.make({ ...params[k.id] }, seed * 10 + i)),
    rewards: KINDS.map(() => []),
    t: 0,
  };
}

function applyParams(run: Run, params: Record<string, Record<string, number>>) {
  run.agents.forEach((a, i) => Object.assign(a.params, params[KINDS[i].id]));
}

/** One pull for every agent, each on its own copy of the machines. */
function pullAll(run: Run) {
  run.agents.forEach((agent, i) => {
    const arm = agent.act();
    const reward = run.machines[i].pull(arm);
    agent.update(arm, reward);
    run.rewards[i].push(reward);
  });
  run.t++;
}

export default function BanditLab({ onAverage }: { onAverage?: (best: number) => void }) {
  const [params, setParams] = useState<Record<string, Record<string, number>>>(defaults);
  const [seed, setSeed] = useState(1);
  const [running, setRunning] = useState(false);
  const [, setTick] = useState(0);
  const [average, setAverage] = useState<{ reward: number[][]; optimal: number[][] } | null>(null);
  // The run is changed in place by the animation loop (through pullAll) and replaced on reset.
  const [run, setRun] = useState(() => makeRun(1, defaults()));

  const averageOver = (params: Record<string, Record<string, number>>, runs = 200, steps = PULLS) => {
    const reward = KINDS.map(() => new Array(steps).fill(0));
    const optimal = KINDS.map(() => new Array(steps).fill(0));
    for (let i = 0; i < runs; i++) {
      KINDS.forEach((k, j) => {
        const res = runTestbed(k.make({ ...params[k.id] }, 7919 * i + j), new BanditTestbed(10, 100_000 + i), steps);
        for (let t = 0; t < steps; t++) {
          reward[j][t] += res.rewards[t] / runs;
          optimal[j][t] += (100 * res.optimal[t]) / runs;
        }
      });
    }
    setAverage({ reward, optimal });
    onAverage?.(Math.max(...optimal.map((o) => o.slice(-LATE).reduce((a, b) => a + b, 0) / LATE)));
  };

  const root = useLink<HTMLDivElement>(RANGES, (link) => {
    const next = fill(link);
    const fresh = makeRun(link.seed ?? 1, next);
    while (fresh.t < (link.train ?? 0)) pullAll(fresh);
    setRunning(false);
    setParams(next);
    setSeed(link.seed ?? 1);
    setRun(fresh);
    if (link.average) averageOver(next);
    else setAverage(null);
  });

  // Sliders act on the running agents at once: they read params on every pull.
  useEffect(() => applyParams(run, params), [params, run]);

  useEffect(() => {
    if (!running) return;
    let raf = 0;
    let last = performance.now();
    let carry = 0;
    const frame = (now: number) => {
      carry += ((now - last) / 1000) * PULLS_PER_SECOND;
      last = now;
      while (carry >= 1 && run.t < 1000) {
        carry -= 1;
        pullAll(run);
      }
      setTick((x) => x + 1);
      if (run.t >= 1000) setRunning(false);
      else raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [running, run]);

  const reset = (s = seed) => {
    setRunning(false);
    setRun(makeRun(s, params));
  };

  const r = run;
  const lo = Math.min(-2.5, ...r.bandit.qStar) - 0.3;
  const hi = Math.max(2.5, ...r.bandit.qStar) + 0.3;

  return (
    <div ref={root} className="scroll-mt-32 space-y-5">
      <div className="panel flex flex-wrap items-center gap-2 p-3">
        <button type="button" onClick={() => setRunning(!running)} disabled={r.t >= 1000} className="flex items-center gap-2 rounded-md border border-crimson bg-crimson px-3 py-2 text-sm font-medium text-frost transition hover:bg-flare disabled:opacity-40">
          {running ? <Pause size={14} /> : <Play size={14} />} {running ? 'Pause' : r.t ? 'Resume' : 'Pull 1000 times'}
        </button>
        <button type="button" onClick={() => reset()} className="flex items-center gap-2 rounded-md border border-line bg-panel px-3 py-2 text-sm text-frost hover:border-flare/60">
          <RotateCcw size={14} /> Reset
        </button>
        <button
          type="button"
          onClick={() => {
            setSeed(seed + 1);
            reset(seed + 1);
          }}
          className="flex items-center gap-2 rounded-md border border-line bg-panel px-3 py-2 text-sm text-frost hover:border-flare/60"
        >
          <Shuffle size={14} /> New machines
        </button>
        <span className="ml-auto font-mono text-xs text-steel">
          pull <span className="text-frost">{r.t}</span> / 1000
        </span>
        <ShareButton link={() => linkOf({ ...Object.assign({}, ...Object.values(params)), seed, train: r.t, average: average ? 1 : 0 }, { ...Object.assign({}, ...Object.values(defaults())), seed: 1, train: 0, average: 0 })} />
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        {KINDS.map((k, i) => {
          const agent = r.agents[i];
          const probs = agent.probs();
          const total = r.rewards[i].reduce((a, b) => a + b, 0);
          return (
            <div key={k.id} className="panel space-y-4 p-4">
              <div className="flex items-baseline justify-between">
                <span className="font-mono text-sm font-bold" style={{ color: css(k.color) }}>
                  {k.name}
                </span>
                <span className="font-mono text-xs text-steel">
                  mean reward <span className="text-frost">{r.t ? fmt(total / r.t) : '–'}</span>
                </span>
              </div>
              <Arms qStar={r.bandit.qStar} agent={agent} probs={probs} color={k.color} lo={lo} hi={hi} best={r.bandit.optimalArm} />
              {k.params.map((spec) => (
                <ParamSlider
                  key={spec.key}
                  spec={spec}
                  value={params[k.id][spec.key]}
                  onChange={(v) => {
                    setParams({ ...params, [k.id]: { ...params[k.id], [spec.key]: v } });
                    // The initial estimate only means something before the first pull.
                    if (spec.key === 'initial' && r.t === 0) agent.Q.fill(v);
                  }}
                />
              ))}
            </div>
          );
        })}
      </div>

      <div className="panel p-4">
        <Chart title="Reward per pull, this run" unit="pull" series={KINDS.map((k, i) => ({ label: k.name, color: k.color, values: r.rewards[i] }))} />
      </div>

      <div className="panel space-y-4 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <button type="button" onClick={() => averageOver(params)} className="flex items-center gap-2 rounded-md border border-flare/70 bg-crimson/10 px-3 py-2 text-sm text-blush hover:bg-crimson/20">
            <Sigma size={14} /> Average 200 runs of 1000 pulls
          </button>
          <p className="text-xs text-steel">One run is mostly luck. The book&apos;s figures average many testbeds; this does the same with the parameters above.</p>
        </div>
        {average && (
          <div className="grid gap-4 md:grid-cols-2">
            <Chart title="Average reward" unit="pull" series={KINDS.map((k, i) => ({ label: k.name, color: k.color, values: average.reward[i] }))} />
            <Chart title="% optimal arm" unit="pull" series={KINDS.map((k, i) => ({ label: k.name, color: k.color, values: average.optimal[i] }))} />
          </div>
        )}
      </div>
    </div>
  );
}

/** Ten arms: true value (gold tick), estimate (bar), pulls, and chance of being pulled next. */
function Arms({ qStar, agent, probs, color, lo, hi, best }: { qStar: Float64Array; agent: BanditAgent; probs: Float64Array; color: RGB; lo: number; hi: number; best: number }) {
  const W = 300;
  const H = 170;
  const Y = (v: number) => 8 + ((H - 40) * (hi - v)) / (hi - lo);
  const bw = W / 10;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label="Arms: true values, estimates and pulls">
      <line x1={0} x2={W} y1={Y(0)} y2={Y(0)} stroke="var(--color-line)" />
      {Array.from(qStar, (q, a) => {
        const x = a * bw;
        const est = agent.Q[a];
        return (
          <g key={a}>
            <rect x={x + bw * 0.2} width={bw * 0.6} y={Math.min(Y(est), Y(0))} height={Math.abs(Y(est) - Y(0))} fill={css(color, 0.75)} rx={2} />
            <line x1={x + bw * 0.1} x2={x + bw * 0.9} y1={Y(q)} y2={Y(q)} stroke={css(C.gold)} strokeWidth={2} />
            {a === best && <text x={x + bw / 2} y={Y(q) - 5} textAnchor="middle" fontSize={9} className="fill-gold font-mono">best</text>}
            <rect x={x + bw * 0.15} width={bw * 0.7} y={H - 22} height={4} fill="var(--color-line)" rx={2} />
            <rect x={x + bw * 0.15} width={bw * 0.7 * probs[a]} y={H - 22} height={4} fill={css(color)} rx={2} />
            <text x={x + bw / 2} y={H - 6} textAnchor="middle" fontSize={9} className="fill-steel font-mono">
              {agent.N[a]}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
