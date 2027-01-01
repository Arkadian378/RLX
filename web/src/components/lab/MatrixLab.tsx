'use client';

/**
 * VDN and QMIX on the same tiny game, side by side with the truth. Every number
 * they believe is on screen, so you can see what a sum cannot say.
 */
import { useEffect, useEffectEvent, useState } from 'react';
import dynamic from 'next/dynamic';
import { Dices, Pause, Play, RotateCcw } from 'lucide-react';
import { QMIX } from '@/rl/algorithms/qmix';
import { VDN } from '@/rl/algorithms/vdn';
import { MATRIX_PRESETS, MatrixGame, MatrixTeam, matrixParams, type Payoff } from '@/rl/matrix';
import { defaultParams, getAlgorithm } from '@/rl/registry';
import type { Params } from '@/rl/agent';
import Chart from './Chart';
import { C, css, type RGB } from './colors';
import { linkOf } from './link-values';
import ParamSlider from './ParamSlider';
import ShareButton from './ShareButton';
import { Btn, Chip, Section } from './ui';
import { useLink } from './useLink';

const PayoffScene = dynamic(() => import('./PayoffScene'), {
  ssr: false,
  loading: () => <div className="grid h-full place-items-center font-mono text-xs text-steel">Loading 3D…</div>,
});

const INFO = getAlgorithm('vdn_vs_qmix')!;
const TEAMS: { name: string; says: string; color: RGB; Cls: typeof VDN }[] = [
  { name: 'VDN', says: 'can only add', color: C.frost, Cls: VDN },
  { name: 'QMIX', says: 'any mix that keeps the order', color: C.flare, Cls: QMIX },
];
/** Training time in one frame. */
const FRAME_MS = 9;
/** By now both have settled: stop there. */
const ENOUGH = 3000;

interface Run {
  game: MatrixGame;
  teams: MatrixTeam[];
  /** Read by both teams at every update, so a slider acts at once. */
  params: Params;
}

function start(tables: Payoff[], choose: boolean, values: Params, seed: number): Run {
  const game = new MatrixGame(tables, choose);
  const params = matrixParams(values);
  return { game, params, teams: TEAMS.map(({ Cls }) => new MatrixTeam(game, new Cls(game, params, seed))) };
}

function train({ teams }: Run) {
  const end = performance.now() + FRAME_MS;
  while (performance.now() < end) for (const team of teams) team.play();
}

const largest = (table: Payoff): [number, number] => {
  let best: [number, number] = [0, 0];
  table.forEach((row, a) => row.forEach((v, b) => v > table[best[0]][best[1]] && (best = [a, b])));
  return best;
};

const RANGES = { ...Object.fromEntries(INFO.params.map((p) => [p.key, [p.min, p.max] as const])), seed: [0, 1e9] as const, train: [0, ENOUGH] as const };

export default function MatrixLab({ onOutcome }: { onOutcome?: (got: number[], best: number) => void }) {
  const [preset, setPreset] = useState(MATRIX_PRESETS[0]);
  const [tables, setTables] = useState(preset.tables);
  const [params, setParams] = useState<Params>(() => defaultParams(INFO));
  const [seed, setSeed] = useState(0);
  const [running, setRunning] = useState(false);
  const [run, setRun] = useState(() => start(preset.tables, preset.choose, defaultParams(INFO), 0));
  const [, setTick] = useState(0);
  const tell = useEffectEvent(() => {
    if (run.teams[0].greedy.length >= ENOUGH / 3) onOutcome?.(run.teams.map((t) => t.outcome()), Math.max(...tables.flat(2)));
  });

  const root = useLink<HTMLDivElement>(RANGES, (link, query) => {
    const game = MATRIX_PRESETS.find((p) => p.id === query.get('w')) ?? MATRIX_PRESETS[0];
    const values = { ...defaultParams(INFO), ...Object.fromEntries(INFO.params.filter((p) => p.key in link).map((p) => [p.key, link[p.key]])) };
    const fresh = start(game.tables, game.choose, values, link.seed ?? 0);
    for (let i = 0; i < (link.train ?? 0); i++) for (const team of fresh.teams) team.play();
    setRunning(false);
    setPreset(game);
    setTables(game.tables);
    setParams(values);
    setSeed(link.seed ?? 0);
    setRun(fresh);
  });

  useEffect(() => {
    if (!running) return;
    let raf = 0;
    const goal = run.teams[0].greedy.length + ENOUGH;
    const frame = () => {
      train(run);
      setTick((t) => t + 1);
      tell();
      if (run.teams[0].greedy.length >= goal) setRunning(false);
      else raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [running, run]);

  const again = (next: Payoff[] = tables, choose = preset.choose, s = seed) => {
    setTables(next);
    setRun(start(next, choose, params, s));
  };
  const setPayoff = (t: number, a: number, b: number, v: number) => again(tables.map((table, i) => (i === t ? table.map((row, j) => (j === a ? row.map((x, k) => (k === b ? v : x)) : row)) : table)));

  const { game, teams } = run;
  const truth = game.truth(params.gamma);
  const top = Math.max(1, ...truth.flat(2).map(Math.abs));
  const best = Math.max(...tables.flat(2));
  const played = teams[0].greedy.length;

  return (
    <div ref={root} className="grid scroll-mt-20 gap-5 lg:grid-cols-[300px_minmax(0,1fr)]">
      <aside className="order-last space-y-4 lg:order-none">
        <Section title="Game">
          <div className="flex flex-wrap gap-1.5">
            {MATRIX_PRESETS.map((p) => (
              <Chip
                key={p.id}
                active={p.id === preset.id}
                onClick={() => {
                  setRunning(false);
                  setPreset(p);
                  again(p.tables, p.choose);
                }}
              >
                {p.label}
              </Chip>
            ))}
          </div>
          <p className="text-xs leading-relaxed text-steel">{preset.description}</p>
          {tables.map((table, t) => (
            <div key={`${preset.id}/${t}`} className="space-y-1">
              <p className="font-mono text-[11px] text-steel">{game.names[t + (preset.choose ? 1 : 0)]}: change what it pays</p>
              <div className="grid gap-1" style={{ gridTemplateColumns: `repeat(${table.length}, minmax(0, 1fr))` }}>
                {table.map((row, a) =>
                  row.map((v, b) => (
                    <input
                      key={`${a}/${b}`}
                      type="number"
                      aria-label={`${game.names[t + (preset.choose ? 1 : 0)]}, agent 1 plays ${a + 1}, agent 2 plays ${b + 1}`}
                      className="w-full rounded border border-line bg-raised px-2 py-1 text-center font-mono text-xs text-frost"
                      value={v}
                      min={-20}
                      max={20}
                      onChange={(e) => e.target.value !== '' && setPayoff(t, a, b, Math.max(-20, Math.min(20, Number(e.target.value))))}
                    />
                  )),
                )}
              </div>
            </div>
          ))}
        </Section>
        <Section title="Both teams">
          {INFO.params.map((spec) => (
            <ParamSlider
              key={spec.key}
              spec={spec}
              value={params[spec.key]}
              onChange={(v) => {
                setParams({ ...params, [spec.key]: v });
                Object.assign(run.params, { [spec.key]: v });
              }}
            />
          ))}
        </Section>
      </aside>

      <section className="min-w-0 space-y-4">
        <div className="panel flex flex-wrap items-center gap-1.5 p-3">
          <Btn primary onClick={() => setRunning(!running)} icon={running ? <Pause size={14} /> : <Play size={14} />} className="min-w-28">
            {running ? 'Pause' : played ? 'Resume' : 'Train'}
          </Btn>
          <Btn onClick={() => again()} icon={<RotateCcw size={14} />}>
            Reset
          </Btn>
          <Btn
            onClick={() => {
              setSeed(seed + 1);
              again(tables, preset.choose, seed + 1);
            }}
            icon={<Dices size={14} />}
            title="Start again with other luck"
          >
            Seed <span className="font-mono text-blush">{seed}</span>
          </Btn>
          <span className="ml-auto font-mono text-xs text-steel">
            <span className="text-frost">{played.toLocaleString('en')}</span> games
          </span>
          <ShareButton link={() => linkOf({ w: preset.id, ...params, seed, train: Math.min(ENOUGH, played) }, { ...defaultParams(INFO), seed: 0, train: 0 })} />
        </div>

        <Board title="What the game pays" color={C.gold} note={`the best is ${best}`} names={game.names} live={false}>
          <PayoffScene tables={truth} chosen={truth.map(largest)} top={top} />
        </Board>
        <div className="grid gap-4 xl:grid-cols-2">
          {TEAMS.map(({ name, says, color }, i) => {
            const got = teams[i].outcome();
            return (
              <Board key={name} title={name} color={color} note={says} names={game.names} live={running} got={played ? got : undefined} best={best}>
                <PayoffScene tables={game.names.map((_, s) => teams[i].table(s))} chosen={game.names.map((_, s) => teams[i].chosen(s))} top={top} />
              </Board>
            );
          })}
        </div>

        <div className="panel p-4">
          <Chart title="What the team gets when it stops exploring" unit="game" series={TEAMS.map(({ name, color }, i) => ({ label: name, color, values: teams[i].greedy }))} />
        </div>
      </section>
    </div>
  );
}

function Board({ title, note, color, names, live, got, best, children }: { title: string; note: string; color: RGB; names: string[]; live: boolean; got?: number; best?: number; children: React.ReactNode }) {
  return (
    <div className="panel overflow-hidden">
      <div className="flex flex-wrap items-baseline gap-x-3 border-b border-line px-4 py-3">
        <h3 className="text-base font-semibold" style={{ color: css(color) }}>
          {title}
        </h3>
        <span className="text-xs text-steel">{note}</span>
        {got !== undefined && (
          <span className="ml-auto font-mono text-xs text-steel">
            gets <span style={{ color: css(got === best ? C.gold : C.ice) }}>{got}</span>
          </span>
        )}
      </div>
      <div className="viewport h-64 bg-ink" data-live={live}>
        {children}
      </div>
      <div className="grid border-t border-line py-2 text-center font-mono text-[11px] text-steel" style={{ gridTemplateColumns: `repeat(${names.length}, minmax(0, 1fr))` }}>
        {names.map((n) => (
          <span key={n}>{n}</span>
        ))}
      </div>
    </div>
  );
}
