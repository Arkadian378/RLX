'use client';

/**
 * The lab: one world, one agent (or two side by side), every hyperparameter
 * on a slider, and the learning shown in 2D or 3D as it happens.
 *
 * Used on its own page (/lab, everything free) and inside each algorithm's
 * card (the algorithm is fixed, the comparison and the world are free).
 */
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import dynamic from 'next/dynamic';
import { Box, Pencil, Shuffle } from 'lucide-react';
import EngineMission from '@/components/journey/EngineMission';
import { useWebGL } from '@/components/scene/webgl';
import type { Listing } from '@/lib/listing';
import type { LabMission } from '@/lib/missions';
import { CHASE_PRESETS, ENV_PRESETS, TEAM_PRESETS } from '@/rl/envs';
import { TILES, type Tile } from '@/rl/grid';
import { ALGORITHMS, RANDOM_BASELINE, fitsChase, getAlgorithm } from '@/rl/registry';
import { SIGHT } from '@/rl/team';
import Chart from './Chart';
import { TEAM, accentOf, css, fmt } from './colors';
import { LabEngine } from './engine';
import GridView2D from './GridView2D';
import ParamSlider from './ParamSlider';
import PlayPad from './PlayPad';
import { decode, encode, snapshot } from './share';
import ShareButton from './ShareButton';
import StepPanel, { explains } from './StepPanel';
import StudyPanel from './StudyPanel';
import TournamentPanel, { playerOf } from './TournamentPanel';
import Transport from './Transport';
import { Btn, Chip, NumberField, Section, Segmented, Toggle } from './ui';
import VideoButton from './VideoButton';
import { DEFAULT_VIEW, type ViewOptions } from './view';

const GridView3D = dynamic(() => import('./GridView3D'), {
  ssr: false,
  loading: () => <div className="grid aspect-[4/3] w-full place-items-center font-mono text-xs text-steel">Loading 3D…</div>,
});

const GRID_ALGOS = [RANDOM_BASELINE, ...ALGORITHMS.filter((a) => a.kind === 'online' || a.kind === 'planning')];
const TEAM_ALGOS = ALGORITHMS.filter((a) => a.kind === 'team');
const NetworkView = dynamic(() => import('./NetworkView'), {
  ssr: false,
  loading: () => <div className="grid h-80 place-items-center font-mono text-xs text-steel">Opening the network…</div>,
});

const TILE_NAMES: Record<Tile, string> = { S: 'start', '.': 'floor', '#': 'wall', G: 'goal', H: 'hole', C: 'cliff' };

/** During a challenge: the bare world, and nothing the agent knows. */
const SECRET: Record<ViewOptions['dim'], ViewOptions> = {
  '2d': { ...DEFAULT_VIEW, dim: '2d', layer: 'plain', arrows: false },
  '3d': { ...DEFAULT_VIEW, layer: 'plain', arrows: false },
};

interface LabProps {
  /** Fix the main algorithm (an algorithm's card). Free when omitted (/lab). */
  algorithm?: string;
  env?: string;
  /** Free lab only: several agents instead of one. */
  team?: boolean;
  /** What the lesson asks to reach. */
  mission?: LabMission;
  /** The code of the algorithms, by id (lib/listing.ts). */
  listings?: Record<string, Listing>;
}

export default function Lab({ algorithm, env, team, mission, listings }: LabProps) {
  const first = algorithm ?? (team ? 'value_decomposition' : 'q_learning');
  const [engine] = useState(() => new LabEngine(env ?? getAlgorithm(first)?.defaultEnv ?? 'gridworld', [first], 0, mission));
  const presets = !engine.team ? ENV_PRESETS : [...TEAM_PRESETS, ...CHASE_PRESETS].filter((p) => fitsChase(engine.main.info, p.config.chase));
  useSyncExternalStore(engine.subscribe, engine.getVersion, engine.getVersion);
  useEffect(() => () => engine.dispose(), [engine]);

  const webgl = useWebGL();
  const [asked, setView] = useState<ViewOptions>(DEFAULT_VIEW);
  // Without WebGL the board is always flat.
  const view = useMemo<ViewOptions>(() => (webgl ? asked : { ...asked, dim: '2d' }), [webgl, asked]);
  const root = useRef<HTMLDivElement>(null);

  // A link can describe a whole experiment after its # (see share.ts): on arrival, and for links on this same page.
  useEffect(() => {
    const open = (event?: Event) => {
      const link = decode(window.location.hash);
      if (!link || link.controlId) return; // a continuous world: ControlLab's
      engine.apply(link, algorithm);
      setView((v) => ({ ...v, dim: link.dim ?? '3d', layer: link.layer ?? 'values' }));
      if (event || algorithm) root.current?.scrollIntoView({ behavior: 'smooth' });
    };
    open();
    window.addEventListener('hashchange', open);
    return () => window.removeEventListener('hashchange', open);
  }, [engine, algorithm]);

  const [brush, setBrush] = useState<Tile | null>(null);
  /** The parameter pointed at, on its slider or in the formula. */
  const [param, setParam] = useState<string | null>(null);
  const [hover, setHover] = useState<{ pane: number; state: number } | null>(null);

  const comparing = engine.panes.length === 2;
  const editing = brush !== null;

  const onHover = useCallback((pane: number) => (state: number | null) => setHover(state === null ? null : { pane, state }), []);
  const hoverHandlers = useMemo(() => [onHover(0), onHover(1)], [onHover]);

  const View = view.dim === '3d' ? GridView3D : GridView2D;

  return (
    <div ref={root} className="grid scroll-mt-32 gap-5 lg:grid-cols-[300px_minmax(0,1fr)]">
      {/* ---------------------------------------------------------------- controls */}
      <aside className="order-last space-y-4 lg:order-none">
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
            {presets.find((p) => p.id === engine.worldId)?.description ?? 'A world you built.'}
          </p>
          {engine.world.change && (
            <Btn onClick={() => engine.changeNow()} active={engine.changed} icon={<Shuffle size={14} />} title="The agent is not told: it has to find out">
              {engine.changed ? 'Change it back' : 'Change it now'}
            </Btn>
          )}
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
                      ? engine.chase
                        ? `${engine.nAgents} agents, and everybody sees everybody`
                        : `${engine.nAgents} agents, each sees ${SIGHT} cells around`
                      : 'searches' in pane.trainer.agent && pane.trainer.agent.searches
                        ? 'thinks before every move'
                        : 'learns from experience'}
                </p>
                {pane.info.params.map((spec) => (
                  <ParamSlider
                    key={spec.key}
                    spec={spec}
                    value={pane.params[spec.key]}
                    onChange={(v) => engine.setParam(i, spec.key, v)}
                    lit={isMain && param === spec.key}
                    onPoint={isMain ? (on) => setParam(on ? spec.key : null) : undefined}
                  />
                ))}
              </div>
            );
          })}
          <label className="flex cursor-pointer items-center gap-2 border-t border-line pt-3 text-sm text-frost">
            <input type="checkbox" className="accent-crimson" checked={comparing} onChange={(e) => engine.setComparing(e.target.checked)} />
            Compare side by side
          </label>
        </Section>
      </aside>

      {/* ---------------------------------------------------------------- views */}
      <section className="min-w-0 space-y-4">
        {mission && algorithm && <EngineMission lesson={algorithm} mission={mission} engine={engine} />}
        <div className="panel flex flex-wrap items-center gap-2 px-3 py-2">
          <Segmented
            value={view.dim}
            options={[...(webgl ? ([['3d', '3D']] as const) : []), ['2d', '2D']]}
            onChange={(dim) => setView({ ...view, dim })}
            icon={<Box size={13} />}
          />
          <Segmented
            value={view.layer}
            options={[
              ['values', 'V(s)'],
              ...(view.dim === '2d' ? ([['q', 'Q(s,a)']] as const) : []),
              ...(engine.hasTraces ? ([['trace', 'traces']] as const) : []),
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
                options={Array.from({ length: engine.nAgents }, (_, i) => [String(i), engine.role(i)] as const)}
                onChange={(i) => engine.setEyes(Number(i))}
                icon={<span className="block h-2 w-2 rounded-full" style={{ background: css(TEAM[engine.eyes % TEAM.length]) }} />}
              />
            </div>
          )}
          <span className="ml-auto hidden font-mono text-[11px] text-steel xl:inline">{view.dim === '3d' && 'drag to orbit · Ctrl or ⌘ + scroll to zoom'}</span>
          <VideoButton engine={engine} root={root} world={presets.find((p) => p.id === engine.worldId)?.label ?? 'a world of my own'} />
          <ShareButton link={() => encode(snapshot(engine, view))} />
        </div>

        <div className={`grid gap-4 ${comparing ? 'md:grid-cols-2' : ''}`}>
          {engine.panes.map((pane, i) => (
            <div key={`${i}-${pane.info.id}-${engine.nAgents}-${engine.world.layout.length}x${engine.world.layout[0].length}`} className="panel overflow-hidden">
              <PaneHud engine={engine} index={i} />
              <div className="viewport bg-ink" data-film data-live={engine.running || engine.replaying || !!engine.playback}>
                {engine.play && i === engine.panes.length - 1 && <PlayPad engine={engine} name={pane.info.name} accent={accentOf(pane.info.id, false)} />}
                <View
                  engine={engine}
                  index={i}
                  options={engine.secret ? SECRET[view.dim] : view.layer === 'q' && view.dim === '3d' ? { ...view, layer: 'values' } : view}
                  accent={accentOf(pane.info.id, i < engine.panes.length - 1)}
                  brush={brush}
                  onHover={hoverHandlers[i]}
                />
              </div>
              <Readout engine={engine} index={i} state={hover?.pane === i && !engine.secret ? hover.state : null} />
            </div>
          ))}
        </div>

        <Transport engine={engine} />

        {explains(engine.main.info.id) && !engine.secret && (
          <div className="panel p-4">
            <h3 className="eyebrow mb-4 text-steel">{engine.main.trainer.planning ? `The last ${engine.main.info.unit}, in numbers` : 'The last step, in numbers'}</h3>
            <StepPanel
              engine={engine}
              index={engine.panes.length - 1}
              listing={listings?.[engine.main.info.id]}
              param={param}
              onParam={setParam}
              cell={hover?.pane === engine.panes.length - 1 ? hover.state : null}
            />
          </div>
        )}

        <Analysis engine={engine} />
      </section>
    </div>
  );
}

// ------------------------------------------------------------------ pieces

/** What the training looks like in numbers: this run, many runs, or one parameter at a time. */
function Analysis({ engine }: { engine: LabEngine }) {
  const last = engine.panes.length - 1;
  const main = engine.panes[last];
  const deep = engine.networks(last).length > 0;
  const [chosen, setTab] = useState<'run' | 'seeds' | 'sweep' | 'inside' | 'tournament'>('run');
  const rivals = !!playerOf(engine);
  const tab = (chosen === 'inside' && !deep) || (chosen === 'tournament' && !rivals) ? 'run' : chosen;
  // A study belongs to the agents it was started for.
  const agents = engine.panes.map((p) => p.info.id).join('+');
  return (
    <div className="panel space-y-4 p-4">
      <Segmented
        value={tab}
        options={[
          ['run', 'This run'],
          ...(rivals ? ([['tournament', 'Tournament']] as const) : []),
          ['seeds', 'Many seeds'],
          ['sweep', 'Sweep a parameter'],
          ...(deep ? ([['inside', 'Inside the network']] as const) : []),
        ]}
        onChange={setTab}
      />
      {tab === 'run' ? (
        <Chart
          title={main.trainer.planning ? 'Greedy-policy return per step (mean of 10 rollouts)' : engine.chase ? 'Return of the hunters per episode' : engine.team ? 'Team return per episode' : 'Return per episode'}
          unit={main.info.unit}
          cursor={engine.rewind === null ? null : engine.countShown(engine.panes.length - 1)}
          series={engine.panes.map((p, i) => ({
            label: p.info.name,
            color: accentOf(p.info.id, i < engine.panes.length - 1),
            values: p.trainer.returns,
          }))}
        />
      ) : tab === 'tournament' ? (
        <TournamentPanel engine={engine} />
      ) : tab === 'inside' ? (
        <NetworkView engine={engine} index={last} />
      ) : (
        <StudyPanel key={`${tab}/${agents}`} engine={engine} mode={tab} />
      )}
    </div>
  );
}

function PaneHud({ engine, index }: { engine: LabEngine; index: number }) {
  const pane = engine.panes[index];
  const tr = pane.trainer;
  const accent = accentOf(pane.info.id, index < engine.panes.length - 1);
  const crowd = engine.playback?.kind === 'crowd';
  const score = crowd ? engine.score(index) : null;
  const last = tr.returns.last;
  let status = tr.count === 0 ? 'untrained' : engine.running ? 'learning' : 'paused';
  if (tr.planning && tr.converged) status = 'converged';
  else if (tr.planning && tr.done) status = 'step limit';
  const shown = engine.countShown(index);
  if (engine.rewind !== null) status = 'back in time';
  if (engine.playback?.kind === 'watch') status = 'greedy episode';
  if (engine.play && index === engine.panes.length - 1) status = engine.play.rival ? 'you against it' : 'you are playing';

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
            {score.goal} {engine.chase ? `of ${score.n} times caught` : engine.team ? `of ${score.n} teams all home` : 'reached the goal'}
          </span>
          {engine.world.layout.join('').includes('H') && <span className="text-ice">{score.fell} fell in</span>}
          {score.finished === score.n && <span className="text-steel">{score.out} {engine.chase ? 'got away' : 'ran out of steps'}</span>}
          {score.meanReturn !== null && <span className="text-frost/80">mean return {fmt(score.meanReturn)}</span>}
        </div>
      ) : (
        <div className="flex gap-4 font-mono text-xs text-steel">
          <span>
            <span className="text-frost">{shown.toLocaleString('en')}</span> {pane.info.unit}
            {shown === 1 ? '' : 's'}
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
      {!engine.team && (
        <Toggle
          label="agents keep what they learned"
          checked={engine.keepLearning}
          onChange={(on) => engine.setKeepLearning(on)}
        />
      )}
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
