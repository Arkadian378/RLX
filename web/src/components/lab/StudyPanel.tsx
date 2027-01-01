'use client';

/**
 * Beyond the run on screen: the same experiment over many seeds, or over every
 * value of one parameter. The runs happen in the background, on the other cores
 * of the computer, and the chart grows as they finish.
 */
import { useEffect, useEffectEvent, useRef, useState } from 'react';
import { Layers, SlidersHorizontal, Square } from 'lucide-react';
import type { ParamSpec } from '@/rl/registry';
import { C, accentOf, css, fmt, type RGB } from './colors';
import type { ControlEngine } from './control-engine';
import type { LabEngine } from './engine';
import type { BasePane } from './player';
import type { Job } from './run-seed';
import { Study, deviation, mean, sweepValues } from './study';
import { Btn, Segmented } from './ui';

/** Runs to choose from, episodes to choose from, and runs for each value of a sweep. */
const GRID = { seeds: ['10', '30', '100'], episodes: ['100', '300', '1000'], sweep: 10 };
/** In the continuous worlds a run is thousands of steps of a network: seconds, not milliseconds. */
const CONTINUOUS = { seeds: ['5', '10', '30'], episodes: ['50', '150', '400'], sweep: 4 };

interface Group {
  label: string;
  color: RGB;
}

/** What a study was asked to do, kept with it: the controls may have moved since. */
interface Plan {
  run: Study;
  groups: Group[];
  episodes: number;
  unit: string;
  sweep: { spec: ParamSpec; values: number[] } | null;
}

/** Studies faster than this are done again by themselves when a slider moves. */
const LIVE_MS = 1500;
const SETTLE_MS = 90;

export default function StudyPanel({ engine, mode }: { engine: LabEngine | ControlEngine; mode: 'seeds' | 'sweep' }) {
  const [shown, setShown] = useState<Plan | null>(null);
  const [, setTick] = useState(0);
  const world = 'world' in engine ? engine.world : engine.worldId;
  const sizes = typeof world === 'string' ? CONTINUOUS : GRID;
  const [seeds, setSeeds] = useState(sizes.seeds[1]);
  const [episodes, setEpisodes] = useState(sizes.episodes[1]);
  const [key, setKey] = useState<string | null>(null);
  const running = useRef<Study | null>(null);

  const panes: readonly BasePane[] = engine.panes;
  const learners = panes.filter((p) => !p.trainer.planning);
  const main = learners[learners.length - 1];
  const params = main?.info.params ?? [];
  const spec = params.find((p) => p.key === key) ?? params.find((p) => p.key === 'alpha' || p.key === 'lr') ?? params[0];

  /** `quietly`: keep the old chart on screen until the new one is complete. */
  const start = (quietly = false) => {
    if (!main || (mode === 'sweep' && !spec)) return;
    running.current?.stop();
    const n = Number(episodes);
    const base = learners.map((p) => ({ algo: p.info.id, params: { ...p.params }, world, episodes: n }));
    let groups: Group[] = learners.map((p) => ({ label: p.info.name, color: accentOf(p.info.id, p !== main) }));
    let jobs: Job[];
    let sweep: Plan['sweep'] = null;
    if (mode === 'seeds') {
      jobs = Array.from({ length: Number(seeds) }, (_, seed) => base.map((b, group) => ({ ...b, group, seed }))).flat();
    } else {
      // Only the agents that have this parameter; group = agent * values + value.
      const values = sweepValues(spec);
      sweep = { spec, values };
      const having = learners.flatMap((p, i) => (p.info.params.some((s) => s.key === spec.key) ? [i] : []));
      groups = having.map((i) => groups[i]);
      jobs = Array.from({ length: sizes.sweep }, (_, seed) =>
        having.flatMap((i, g) => values.map((v, k) => ({ ...base[i], params: { ...base[i].params, [spec.key]: v }, group: g * values.length + k, seed }))),
      ).flat();
    }
    const run: Study = new Study(jobs, () => {
      if (quietly && run.done) setShown(plan);
      setTick((t) => t + 1);
    });
    const plan: Plan = { run, groups, episodes: n, unit: main.info.unit, sweep };
    running.current = run;
    if (!quietly) setShown(plan);
  };

  // Tables train in milliseconds: then the chart simply follows the sliders.
  const live = (shown?.run.took ?? Infinity) < LIVE_MS;
  const setup = JSON.stringify([seeds, episodes, mode === 'sweep' && spec?.key, world, learners.map((p) => p.params)]);
  const again = useEffectEvent(() => start(true));
  const [lastSetup, setLastSetup] = useState(setup);
  useEffect(() => {
    if (!live || setup === lastSetup) return;
    const t = setTimeout(() => {
      setLastSetup(setup);
      again();
    }, SETTLE_MS);
    return () => clearTimeout(t);
  }, [live, setup, lastSetup]);
  useEffect(() => () => running.current?.stop(), []);

  if (!main) return <p className="p-2 text-sm text-steel">A planner computes from the model: there is no luck to average, every run is the same.</p>;
  if (mode === 'sweep' && !spec) return <p className="p-2 text-sm text-steel">This agent has no parameters to sweep.</p>;

  const busy = shown && !shown.run.stopped;
  const progress = shown ? shown.run.results.length / shown.run.jobs.length : 0;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[13px] text-steel">
        {mode === 'seeds' ? (
          <div className="flex items-center gap-2">
            runs <Segmented value={seeds} options={sizes.seeds.map((s) => [s, s] as const)} onChange={setSeeds} />
          </div>
        ) : (
          <label className="flex items-center gap-2">
            sweep
            <select className="rounded-md border border-line bg-raised px-2 py-1.5 text-sm text-frost" value={spec.key} onChange={(e) => setKey(e.target.value)}>
              {main.info.params.map((p) => (
                <option key={p.key} value={p.key}>
                  {p.label}
                </option>
              ))}
            </select>
          </label>
        )}
        <div className="flex items-center gap-2">
          {main.info.unit}s <Segmented value={episodes} options={sizes.episodes.map((s) => [s, s] as const)} onChange={setEpisodes} />
        </div>
        {busy ? (
          <Btn
            onClick={() => {
              shown.run.stop();
              setTick((t) => t + 1);
            }}
            icon={<Square size={13} />}
          >
            Stop
          </Btn>
        ) : (
          <Btn
            primary
            onClick={() => {
              setLastSetup(setup);
              start();
            }} icon={mode === 'seeds' ? <Layers size={14} /> : <SlidersHorizontal size={14} />}>
            {mode === 'seeds' ? `Train ${seeds} agents` : 'Run the sweep'}
          </Btn>
        )}
        <span className="text-xs">
          {shown
            ? `${shown.run.results.length} of ${shown.run.jobs.length} runs${live ? `, in ${shown.run.took < 1000 ? `${Math.round(shown.run.took)} ms` : `${(shown.run.took / 1000).toFixed(1)} s`}. Move a slider: the chart follows` : ''}`
            : mode === 'seeds'
              ? 'Same world, same parameters, different luck. The band is one standard deviation.'
              : `${sizes.sweep} runs for each value of the slider; the others stay as they are.`}
        </span>
      </div>
      <div className="h-0.5 overflow-hidden rounded bg-line">
        <div className="h-full origin-left bg-flare transition-transform duration-200" style={{ transform: `scaleX(${progress})` }} />
      </div>
      {shown &&
        (shown.sweep ? (
          <SweepChart {...shown} {...shown.sweep} onUse={(v) => engine.setParam(panes.indexOf(main), shown.sweep!.spec.key, v)} />
        ) : (
          <SeedsChart {...shown} />
        ))}
    </div>
  );
}

const W = 900;
const H = 300;
const PAD = { l: 56, r: 16, t: 14, b: 30 };

/** Range of the y axis, and the lines and labels on it. */
function useAxis(all: number[]) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of all) [lo, hi] = [Math.min(lo, v), Math.max(hi, v)];
  if (!Number.isFinite(lo)) [lo, hi] = [0, 1];
  if (hi - lo < 1e-9) [lo, hi] = [lo - 1, hi + 1];
  const Y = (v: number) => PAD.t + ((H - PAD.t - PAD.b) * (hi - v)) / (hi - lo);
  const grid = [0, 0.25, 0.5, 0.75, 1].map((f) => {
    const v = lo + (hi - lo) * f;
    return (
      <g key={f}>
        <line x1={PAD.l} x2={W - PAD.r} y1={Y(v)} y2={Y(v)} stroke="var(--color-line)" />
        <text x={PAD.l - 8} y={Y(v) + 4} textAnchor="end" fontSize={11} className="fill-steel font-mono">
          {fmt(v)}
        </text>
      </g>
    );
  });
  return { Y, grid };
}

const line = (ys: readonly number[], X: (i: number) => number, Y: (v: number) => number) => ys.map((y, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(y).toFixed(1)}`).join('');

/** Every run as a thread, the mean on top, and a band as wide as the luck. */
function SeedsChart({ run, groups, episodes, unit }: { run: Study; groups: Group[]; episodes: number; unit: string }) {
  const data = groups.map((g, i) => {
    const curves = run.curves(i);
    const at = (curves[0] ?? []).map((_, k) => curves.map((c) => c[k]));
    const mid = at.map(mean);
    const dev = at.map(deviation);
    return { ...g, curves, mid, lo: mid.map((m, k) => m - dev[k]), hi: mid.map((m, k) => m + dev[k]) };
  });
  // The first episodes are often terrible: a few of them must not flatten everything that follows.
  const lows = data.flatMap((d) => d.lo).sort((a, b) => a - b);
  const floor = lows[Math.floor(lows.length * 0.05)] ?? 0;
  const { Y, grid } = useAxis(data.flatMap((d) => [...d.lo, ...d.hi]).filter((v) => v >= floor));
  const n = Math.max(2, ...data.map((d) => d.mid.length));
  const X = (i: number) => PAD.l + ((W - PAD.l - PAD.r) * i) / (n - 1);
  return (
    <figure>
      <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label="Mean return over many runs">
        <clipPath id="plot">
          <rect x={PAD.l} y={PAD.t} width={W - PAD.l - PAD.r} height={H - PAD.t - PAD.b} />
        </clipPath>
        {grid}
        <g clipPath="url(#plot)">
          {data.map((d) => d.curves.map((c, i) => <path key={`${d.label}${i}`} d={line(c, X, Y)} fill="none" stroke={css(d.color, 0.1)} className="thread" />))}
          {data.map((d) =>
            d.mid.length ? (
              <g key={d.label}>
                <path d={`${line(d.hi, X, Y)}${line([...d.lo].reverse(), (i) => X(d.lo.length - 1 - i), Y).replace('M', 'L')}Z`} fill={css(d.color, 0.16)} />
                <path d={line(d.mid, X, Y)} fill="none" stroke={css(d.color)} strokeWidth={2.5} strokeLinejoin="round" style={{ filter: `drop-shadow(0 0 6px ${css(d.color, 0.45)})` }} />
              </g>
            ) : null,
          )}
        </g>
        <text x={(W + PAD.l) / 2} y={H - 8} textAnchor="middle" fontSize={11} className="fill-steel font-mono">
          {episodes} {unit}s
        </text>
      </svg>
      <figcaption className="mt-2 flex flex-wrap gap-x-6 gap-y-1 font-mono text-xs text-steel">
        {data.map((d) => {
          const finals = d.curves.map((c) => mean(c.slice(-Math.ceil(c.length / 10))));
          return (
            <span key={d.label} className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-full" style={{ background: css(d.color) }} /> {d.label}, at the end{' '}
              <span className="text-frost">{finals.length ? `${fmt(mean(finals))} ± ${fmt(deviation(finals))}` : '…'}</span>
            </span>
          );
        })}
      </figcaption>
    </figure>
  );
}

/** Mean return over the whole training against the value of one parameter, as in S&B Figure 6.3. */
function SweepChart({
  run,
  groups,
  spec,
  values,
  episodes,
  unit,
  onUse,
}: {
  run: Study;
  groups: Group[];
  spec: ParamSpec;
  values: number[];
  episodes: number;
  unit: string;
  onUse: (v: number) => void;
}) {
  const data = groups.map((g, i) => ({
    ...g,
    points: values.flatMap((value, k) => {
      const scores = run.curves(i * values.length + k).map(mean);
      return scores.length ? [{ k, value, mid: mean(scores), err: deviation(scores) / Math.sqrt(scores.length) }] : [];
    }),
  }));
  const { Y, grid } = useAxis(data.flatMap((d) => d.points.flatMap((p) => [p.mid - p.err, p.mid + p.err])));
  const X = (k: number) => PAD.l + 16 + ((W - PAD.l - PAD.r - 32) * k) / Math.max(1, values.length - 1);
  const mine = data[data.length - 1].points;
  const best = mine.length ? mine.reduce((a, b) => (b.mid > a.mid ? b : a)) : null;
  return (
    <figure>
      <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label={`Mean return against ${spec.label}`}>
        {grid}
        {values.map((v, k) => (
          <text key={v} x={X(k)} y={H - 8} textAnchor="middle" fontSize={11} className={best?.k === k ? 'fill-gold font-mono' : 'fill-steel font-mono'}>
            {Number(v.toPrecision(2))}
          </text>
        ))}
        {data.map((d) => (
          <g key={d.label}>
            <path d={d.points.map((p, i) => `${i ? 'L' : 'M'}${X(p.k)},${Y(p.mid)}`).join('')} fill="none" stroke={css(d.color, 0.8)} strokeWidth={2} />
            {d.points.map((p) => (
              <g key={p.k}>
                <line x1={X(p.k)} x2={X(p.k)} y1={Y(p.mid - p.err)} y2={Y(p.mid + p.err)} stroke={css(d.color, 0.6)} strokeWidth={1.5} />
                <circle cx={X(p.k)} cy={Y(p.mid)} r={5} fill={css(p === best ? C.gold : d.color)} />
              </g>
            ))}
          </g>
        ))}
      </svg>
      <figcaption className="mt-2 flex flex-wrap items-center gap-x-6 gap-y-2 font-mono text-xs text-steel">
        <span>
          mean return over the first {episodes} {unit}s, by {spec.label}
        </span>
        {data.length > 1 &&
          data.map((d) => (
            <span key={d.label} className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-full" style={{ background: css(d.color) }} /> {d.label}
            </span>
          ))}
        {best && run.done && (
          <button type="button" onClick={() => onUse(best.value)} className="rounded border border-gold/50 px-2 py-1 text-gold transition hover:bg-gold/10">
            use the best: {Number(best.value.toPrecision(3))}
          </button>
        )}
      </figcaption>
    </figure>
  );
}
