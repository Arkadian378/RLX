'use client';

/**
 * The lab: one world, one agent (or two side by side), every hyperparameter
 * on a slider, and the learning shown in 2D or 3D as it happens.
 *
 * Used on its own page (/lab, everything free) and inside each algorithm's
 * card (the algorithm is fixed, the comparison and the world are free).
 */
import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import dynamic from 'next/dynamic';
import { Box, Eye, Gamepad2, Pause, Play, RotateCcw, SkipForward, StepForward, Users, Pencil, FastForward } from 'lucide-react';
import { ENV_PRESETS, TEAM_PRESETS } from '@/rl/envs';
import { TILES, type Tile } from '@/rl/grid';
import { ALGORITHMS, RANDOM_BASELINE, getAlgorithm } from '@/rl/registry';
import { SIGHT } from '@/rl/team';
import Chart from './Chart';
import { C, TEAM, css, fmt, type RGB } from './colors';
import { LabEngine, SPEEDS } from './engine';
import GridView2D from './GridView2D';
import ParamSlider from './ParamSlider';
import { DEFAULT_VIEW, type ViewOptions } from './view';

const GridView3D = dynamic(() => import('./GridView3D'), {
  ssr: false,
  loading: () => <div className="grid aspect-[4/3] w-full place-items-center font-mono text-xs text-steel">Loading 3D…</div>,
});

const GRID_ALGOS = [RANDOM_BASELINE, ...ALGORITHMS.filter((a) => a.kind === 'online' || a.kind === 'planning')];
const TEAM_ALGOS = ALGORITHMS.filter((a) => a.kind === 'team');
const TILE_NAMES: Record<Tile, string> = { S: 'start', '.': 'floor', '#': 'wall', G: 'goal', H: 'hole', C: 'cliff' };

const accentOf = (algoId: string, rival: boolean): RGB => (algoId === 'random' ? C.steel : rival ? C.frost : C.flare);

interface LabProps {
  /** Fix the main algorithm (an algorithm's card). Free when omitted (/lab). */
  algorithm?: string;
  env?: string;
  /** Free lab only: several agents instead of one. */
  team?: boolean;
}

export default function Lab({ algorithm, env, team }: LabProps) {
  const first = algorithm ?? (team ? 'value_decomposition' : 'q_learning');
  const [engine] = useState(() => new LabEngine(env ?? getAlgorithm(first)?.defaultEnv ?? 'gridworld', [first]));
  const presets = engine.team ? TEAM_PRESETS : ENV_PRESETS;
  useSyncExternalStore(engine.subscribe, engine.getVersion, engine.getVersion);
  useEffect(() => () => engine.dispose(), [engine]);

  const [view, setView] = useState<ViewOptions>(DEFAULT_VIEW);
  const [brush, setBrush] = useState<Tile | null>(null);
  const [hover, setHover] = useState<{ pane: number; state: number } | null>(null);

  const comparing = engine.panes.length === 2;
  const main = engine.panes[engine.panes.length - 1];
  const editing = brush !== null;

  // Arrow keys / WASD move the agent in "play yourself".
  useEffect(() => {
    if (!engine.play) return;
    const keys: Record<string, number> = { ArrowUp: 0, w: 0, ArrowRight: 1, d: 1, ArrowDown: 2, s: 2, ArrowLeft: 3, a: 3 };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') return engine.stopPlay();
      if (e.key in keys) {
        e.preventDefault();
        engine.playMove(keys[e.key]);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [engine, engine.play]);

  const onHover = useCallback((pane: number) => (state: number | null) => setHover(state === null ? null : { pane, state }), []);
  const hoverHandlers = useMemo(() => [onHover(0), onHover(1)], [onHover]);

  const View = view.dim === '3d' ? GridView3D : GridView2D;

  return (
    <div className="grid gap-5 lg:grid-cols-[300px_minmax(0,1fr)]">
      {/* ---------------------------------------------------------------- controls */}
      <aside className="space-y-4">
        <Section title="World">
          <div className="flex flex-wrap gap-1.5">
            {presets.map((p) => (
              <Chip key={p.id} active={engine.worldId === p.id} onClick={() => engine.setWorld(p.id)} title={p.description}>
                {p.label}
              </Chip>
            ))}
            {engine.worldId === 'custom' && <Chip active>Your world</Chip>}
          </div>
          <p className="text-xs leading-relaxed text-steel">
            {presets.find((p) => p.id === engine.worldId)?.description ?? 'A world you built. Agents restart whenever it changes.'}
          </p>
          <Btn onClick={() => setBrush(editing ? null : '#')} active={editing} icon={<Pencil size={14} />}>
            {editing ? 'Done editing' : 'Edit the world'}
          </Btn>
          {editing && <WorldEditor engine={engine} brush={brush} setBrush={setBrush} />}
        </Section>

        <Section title={comparing ? 'Agents' : 'Agent'}>
          {engine.panes.map((pane, i) => {
            const isMain = i === engine.panes.length - 1;
            const fixed = isMain && algorithm;
            return (
              <div key={i} className={`space-y-3 ${i > 0 ? 'border-t border-line pt-4' : ''}`}>
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ background: `rgb(${accentOf(pane.info.id, !isMain).join(',')})` }} />
                  {fixed ? (
                    <span className="font-semibold text-frost">{pane.info.name}</span>
                  ) : (
                    <select
                      aria-label={isMain ? 'Algorithm' : 'Compared algorithm'}
                      className="w-full rounded-md border border-line bg-raised px-2 py-1.5 text-sm text-frost"
                      value={pane.info.id}
                      onChange={(e) => engine.setAlgorithm(i, e.target.value)}
                    >
                      {(engine.team ? TEAM_ALGOS : GRID_ALGOS).map((a) => (
                        <option key={a.id} value={a.id}>
                          {a.name}
                        </option>
                      ))}
                    </select>
                  )}
                </div>
                <p className="text-xs text-steel">
                  {pane.info.reference} ·{' '}
                  {pane.info.kind === 'planning'
                    ? 'plans with the model'
                    : pane.info.kind === 'team'
                      ? `${engine.nAgents} agents, each sees ${SIGHT} cells around`
                      : 'learns from experience'}
                </p>
                {pane.info.params.map((spec) => (
                  <ParamSlider key={spec.key} spec={spec} value={pane.params[spec.key]} onChange={(v) => engine.setParam(i, spec.key, v)} />
                ))}
              </div>
            );
          })}
          <label className="flex cursor-pointer items-center gap-2 border-t border-line pt-3 text-sm text-frost">
            <input type="checkbox" className="accent-crimson" checked={comparing} onChange={(e) => engine.setComparing(e.target.checked)} />
            Compare side by side
          </label>
        </Section>

        <Section title="Train">
          <div className="grid grid-cols-2 gap-1.5">
            <Btn primary onClick={() => engine.toggle()} disabled={engine.allDone} icon={engine.running ? <Pause size={14} /> : <Play size={14} />}>
              {engine.running ? 'Pause' : engine.trained ? 'Resume' : 'Train'}
            </Btn>
            <Btn onClick={() => engine.reset()} icon={<RotateCcw size={14} />}>
              Reset
            </Btn>
            <Btn onClick={() => engine.stepOnce()} disabled={engine.allDone} icon={<StepForward size={14} />} title="One move (one sweep for a planner)">
              Step
            </Btn>
            <Btn onClick={() => engine.episodeOnce()} disabled={engine.allDone} icon={<SkipForward size={14} />} title="Finish the episode in progress">
              {main.trainer.planning ? 'Sweep' : 'Episode'}
            </Btn>
            {!main.trainer.planning && (
              <Btn onClick={() => engine.trainEpisodes(100)} icon={<FastForward size={14} />} className="col-span-2">
                +100 episodes, fast
              </Btn>
            )}
          </div>
          <div className="space-y-1.5">
            <div className="flex justify-between font-mono text-xs">
              <span className="text-steel">speed</span>
              <span className="text-blush">{SPEEDS[engine.speed].label}</span>
            </div>
            <input
              type="range"
              aria-label="Training speed"
              className="slider"
              min={0}
              max={SPEEDS.length - 1}
              step={1}
              value={engine.speed}
              style={{ ['--fill' as string]: `${(100 * engine.speed) / (SPEEDS.length - 1)}%` }}
              onChange={(e) => engine.setSpeed(Number(e.target.value))}
            />
          </div>
        </Section>

        <Section title="Test what it learned">
          <div className="grid gap-1.5">
            <Btn onClick={() => engine.watch()} disabled={!!engine.notReady} icon={<Eye size={14} />} title={engine.notReady ?? 'One episode with exploration off'}>
              Watch the greedy policy
            </Btn>
            <Btn onClick={() => engine.crowd()} disabled={!!engine.notReady} icon={<Users size={14} />} title={engine.notReady ?? 'A hundred greedy episodes at once'}>
              {engine.team ? 'Send 100 teams' : 'Send 100 agents'}
            </Btn>
            {!engine.team && (
              <Btn onClick={() => (engine.play ? engine.stopPlay() : engine.startPlay())} active={!!engine.play} icon={<Gamepad2 size={14} />}>
                {engine.play ? 'Stop playing' : 'Play it yourself'}
              </Btn>
            )}
          </div>
          {engine.notReady && <p className="text-xs text-steel">{engine.notReady}</p>}
          {engine.play && (
            <p className="font-mono text-xs text-steel">
              Arrow keys or WASD · return <span className="text-blush">{fmt(engine.play.ret)}</span>
              {engine.play.done && <span className="text-gold"> · episode over</span>}
            </p>
          )}
        </Section>
      </aside>

      {/* ---------------------------------------------------------------- views */}
      <section className="min-w-0 space-y-4">
        <div className="panel flex flex-wrap items-center gap-2 px-3 py-2">
          <Segmented
            value={view.dim}
            options={[
              ['3d', '3D'],
              ['2d', '2D'],
            ]}
            onChange={(dim) => setView({ ...view, dim })}
            icon={<Box size={13} />}
          />
          <Segmented
            value={view.layer}
            options={[
              ['values', 'V(s)'],
              ...(view.dim === '2d' ? ([['q', 'Q(s,a)']] as const) : []),
              ['plain', 'tiles'],
            ]}
            onChange={(layer) => setView({ ...view, layer })}
          />
          <Toggle label="policy" checked={view.arrows} onChange={(arrows) => setView({ ...view, arrows })} />
          <Toggle label="last episode" checked={view.trail} onChange={(trail) => setView({ ...view, trail })} />
          {view.dim === '2d' && <Toggle label="numbers" checked={view.labels} onChange={(labels) => setView({ ...view, labels })} />}
          {engine.team && (
            <div className="flex items-center gap-2 text-[13px] text-steel">
              seen by
              <Segmented
                value={String(engine.eyes)}
                options={Array.from({ length: engine.nAgents }, (_, i) => [String(i), `agent ${i + 1}`] as const)}
                onChange={(i) => engine.setEyes(Number(i))}
                icon={<span className="block h-2 w-2 rounded-full" style={{ background: css(TEAM[engine.eyes % TEAM.length]) }} />}
              />
            </div>
          )}
          {view.dim === '3d' && <span className="ml-auto hidden font-mono text-[11px] text-steel sm:inline">drag to orbit · scroll to zoom</span>}
        </div>

        <div className={`grid gap-4 ${comparing ? 'md:grid-cols-2' : ''}`}>
          {engine.panes.map((pane, i) => (
            <div key={`${i}-${pane.info.id}-${engine.nAgents}-${engine.world.layout.length}x${engine.world.layout[0].length}`} className="panel overflow-hidden">
              <PaneHud engine={engine} index={i} />
              <div className="viewport bg-ink" data-live={engine.running || !!engine.playback}>
                <View
                  engine={engine}
                  index={i}
                  options={view.layer === 'q' && view.dim === '3d' ? { ...view, layer: 'values' } : view}
                  accent={accentOf(pane.info.id, i < engine.panes.length - 1)}
                  brush={brush}
                  onHover={hoverHandlers[i]}
                />
              </div>
              <Readout engine={engine} index={i} state={hover?.pane === i ? hover.state : null} />
            </div>
          ))}
        </div>

        <div className="panel p-4">
          <Chart
            title={main.trainer.planning ? 'Greedy-policy return per step (mean of 10 rollouts)' : engine.team ? 'Team return per episode' : 'Return per episode'}
            unit={main.info.unit}
            series={engine.panes.map((p, i) => ({
              label: p.info.name,
              color: accentOf(p.info.id, i < engine.panes.length - 1),
              values: p.trainer.returns,
            }))}
          />
        </div>
      </section>
    </div>
  );
}

// ------------------------------------------------------------------ pieces

function PaneHud({ engine, index }: { engine: LabEngine; index: number }) {
  const pane = engine.panes[index];
  const tr = pane.trainer;
  const accent = accentOf(pane.info.id, index < engine.panes.length - 1);
  const crowd = engine.playback?.kind === 'crowd';
  const score = crowd ? engine.score(index) : null;
  const last = tr.returns[tr.returns.length - 1];
  let status = tr.count === 0 ? 'untrained' : engine.running ? 'learning' : 'paused';
  if (tr.planning && tr.converged) status = 'converged';
  else if (tr.planning && tr.done) status = 'step limit';
  if (engine.playback?.kind === 'watch') status = 'greedy episode';
  if (engine.play && index === engine.panes.length - 1) status = 'you are playing';

  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 border-b border-line px-4 py-3">
      <div className="flex items-baseline gap-3">
        <span className="text-base font-semibold" style={{ color: `rgb(${accent.join(',')})` }}>
          {pane.info.name}
        </span>
        <span className="eyebrow text-steel">{status}</span>
      </div>
      {score ? (
        <div className="flex gap-3 font-mono text-xs">
          <span className="text-gold">
            {score.goal} {engine.team ? `of ${score.n} teams all home` : 'reached the goal'}
          </span>
          {engine.world.layout.join('').includes('H') && <span className="text-ice">{score.fell} fell in</span>}
          {score.finished === score.n && <span className="text-steel">{score.out} ran out of steps</span>}
          {score.meanReturn !== null && <span className="text-frost/80">mean return {fmt(score.meanReturn)}</span>}
        </div>
      ) : (
        <div className="flex gap-4 font-mono text-xs text-steel">
          <span>
            <span className="text-frost">{tr.count}</span> {pane.info.unit}
            {tr.count === 1 ? '' : 's'}
          </span>
          {tr.planning && tr.count > 0 && (
            <span>
              max |ΔV| <span className="text-frost">{tr.delta.toExponential(1)}</span>
            </span>
          )}
          {last !== undefined && (
            <span>
              {tr.planning ? 'greedy return' : 'last return'} <span className="text-frost">{fmt(last)}</span>
            </span>
          )}
        </div>
      )}
    </div>
  );
}

/** What the agent believes about the cell under the pointer. */
function Readout({ engine, index, state }: { engine: LabEngine; index: number; state: number | null }) {
  const pane = engine.panes[index];
  if (state === null || state >= pane.env.nStates) {
    return <p className="px-4 py-2.5 font-mono text-[11px] text-steel">Point at a cell to read its values.</p>;
  }
  const agent = engine.beliefs(index);
  const { actions } = engine;
  const [r, c] = pane.env.toCell(state);
  const tile = pane.env.tile(state);
  const q = agent.qValues()?.[state];
  const pi = agent.policy()[state];
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 px-4 py-2.5 font-mono text-[11px] text-steel">
      <span>
        cell ({r}, {c}) · <span className="text-frost">{TILE_NAMES[tile]}</span>
      </span>
      <span>
        V = <span className="text-blush">{fmt(agent.values()[state])}</span>
      </span>
      {q && (
        <span>
          Q = {actions.map((a, i) => (
            <span key={a} className="mr-1.5">
              {a[0]}:<span className="text-frost">{fmt(q[i])}</span>
            </span>
          ))}
        </span>
      )}
      <span>
        π = {actions.map((a, i) => (
          <span key={a} className="mr-1.5">
            {a[0]}:<span className="text-frost">{pi[i].toFixed(2)}</span>
          </span>
        ))}
      </span>
    </div>
  );
}

function WorldEditor({ engine, brush, setBrush }: { engine: LabEngine; brush: Tile | null; setBrush: (t: Tile) => void }) {
  const { world } = engine;
  const rows = world.layout.length;
  const cols = world.layout[0].length;
  return (
    <div className="space-y-3 rounded-lg border border-line bg-ink/60 p-3">
      <p className="text-[11px] text-steel">Pick a tile, then click or drag on the grid (2D or 3D).</p>
      <div className="flex flex-wrap gap-1.5">
        {TILES.filter((t) => !engine.team || '.#'.includes(t)).map((t) => (
          <Chip key={t} active={brush === t} onClick={() => setBrush(t)}>
            {TILE_NAMES[t]}
          </Chip>
        ))}
      </div>
      <div className="grid grid-cols-2 gap-2 font-mono text-xs">
        {!engine.team && (
          <>
            <NumberField label="rows" value={rows} min={2} max={16} onChange={(v) => engine.resize(v, cols)} />
            <NumberField label="cols" value={cols} min={2} max={16} onChange={(v) => engine.resize(rows, v)} />
          </>
        )}
        <NumberField label="step reward" value={world.rewards.step} step={0.1} onChange={(v) => engine.editWorld({ rewards: { ...world.rewards, step: v } })} />
        <NumberField label="goal reward" value={world.rewards.goal} step={0.5} onChange={(v) => engine.editWorld({ rewards: { ...world.rewards, goal: v } })} />
        {!engine.team && (
          <>
            <NumberField label="hole reward" value={world.rewards.hole} step={0.5} onChange={(v) => engine.editWorld({ rewards: { ...world.rewards, hole: v } })} />
            <NumberField label="cliff reward" value={world.rewards.cliff} step={1} onChange={(v) => engine.editWorld({ rewards: { ...world.rewards, cliff: v } })} />
            <NumberField label="slip" value={Number(world.slip.toFixed(3))} min={0} max={1} step={0.05} onChange={(v) => engine.editWorld({ slip: v })} />
          </>
        )}
        <NumberField label="step limit" value={world.maxSteps} min={1} max={5000} step={10} onChange={(v) => engine.editWorld({ maxSteps: v })} />
      </div>
    </div>
  );
}

function NumberField({ label, value, onChange, min, max, step = 1 }: { label: string; value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number }) {
  return (
    <label className="space-y-1">
      <span className="block text-steel">{label}</span>
      <input
        type="number"
        className="w-full rounded border border-line bg-raised px-2 py-1 text-frost"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => {
          const v = Number(e.target.value);
          if (Number.isFinite(v) && e.target.value !== '') onChange(Math.min(max ?? Infinity, Math.max(min ?? -Infinity, v)));
        }}
      />
    </label>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="panel space-y-3 p-4">
      <h3 className="eyebrow text-frost">{title}</h3>
      {children}
    </div>
  );
}

function Btn({
  children,
  onClick,
  disabled,
  primary,
  active,
  icon,
  title,
  className = '',
}: {
  children: React.ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  primary?: boolean;
  active?: boolean;
  icon?: React.ReactNode;
  title?: string;
  className?: string;
}) {
  const look = primary
    ? 'border-crimson bg-crimson text-frost hover:border-flare hover:bg-flare'
    : active
      ? 'border-flare/70 bg-crimson/10 text-blush'
      : 'border-line bg-raised text-frost hover:border-flare/60 hover:text-blush';
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      title={title}
      className={`flex items-center justify-center gap-2 rounded-md border px-3 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${look} ${className}`}
    >
      {icon}
      {children}
    </button>
  );
}

function Chip({ children, active, onClick, title }: { children: React.ReactNode; active?: boolean; onClick?: () => void; title?: string }) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={title}
      aria-pressed={active}
      className={`rounded-md border px-2.5 py-1 text-xs transition ${
        active ? 'border-crimson bg-crimson/20 text-blush' : 'border-line text-steel hover:border-flare/50 hover:text-frost'
      }`}
    >
      {children}
    </button>
  );
}

export function Segmented<T extends string>({ value, options, onChange, icon }: { value: T; options: readonly (readonly [T, string])[]; onChange: (v: T) => void; icon?: React.ReactNode }) {
  return (
    <div className="flex items-center rounded-md border border-line bg-ink/60 p-0.5" role="group">
      {icon && <span className="px-1.5 text-steel">{icon}</span>}
      {options.map(([v, label]) => (
        <button
          key={v}
          type="button"
          aria-pressed={value === v}
          onClick={() => onChange(v)}
          className={`rounded px-2.5 py-1 text-xs transition ${value === v ? 'bg-crimson/25 text-blush' : 'text-steel hover:text-frost'}`}
        >
          {label}
        </button>
      ))}
    </div>
  );
}

function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-center gap-1.5 px-1 text-[13px] text-steel">
      <input type="checkbox" className="accent-crimson" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}
