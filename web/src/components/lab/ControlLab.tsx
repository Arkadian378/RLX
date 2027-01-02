'use client';

/**
 * The lab for continuous worlds: a car, a pole, a rocket. Same controls as the
 * grid lab, but instead of tiles there is a stage, and under it the landscape
 * of what the agent believes every state is worth.
 */
import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import dynamic from 'next/dynamic';
import EngineMission from '@/components/journey/EngineMission';
import type { LabMission } from '@/lib/missions';
import { CONTROL_PRESETS } from '@/rl/control';
import { ALGORITHMS, getAlgorithm } from '@/rl/registry';
import Chart from './Chart';
import { css, fmt } from './colors';
import { ControlEngine } from './control-engine';
import ControlPad from './ControlPad';
import ParamSlider from './ParamSlider';
import { decode, encode, snapshot } from './share';
import ShareButton from './ShareButton';
import Transport from './Transport';
import StudyPanel from './StudyPanel';
import { Chip, Section, Segmented } from './ui';
import VideoButton from './VideoButton';

const loading = () => <div className="grid h-full w-full place-items-center font-mono text-xs text-steel">Loading 3D…</div>;
const Stage = dynamic(() => import('./ControlScene').then((m) => m.Stage), { ssr: false, loading });
const Landscape = dynamic(() => import('./ControlScene').then((m) => m.Landscape), { ssr: false, loading });
const NetworkView = dynamic(() => import('./NetworkView'), {
  ssr: false,
  loading: () => <div className="grid h-80 place-items-center font-mono text-xs text-steel">Opening the network…</div>,
});

const ALGOS = ALGORITHMS.filter((a) => a.control);

export default function ControlLab({ algorithm, mission }: { algorithm?: string; mission?: LabMission }) {
  const first = algorithm ?? 'semi_gradient_sarsa';
  const [engine] = useState(() => new ControlEngine(mission?.world ?? getAlgorithm(first)!.control!.defaultEnv, [first], 0, mission));
  useSyncExternalStore(engine.subscribe, engine.getVersion, engine.getVersion);
  useEffect(() => () => engine.dispose(), [engine]);
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const open = (event?: Event) => {
      const link = decode(window.location.hash);
      if (!link?.controlId) return;
      engine.apply(link, algorithm);
      if (event || algorithm) root.current?.scrollIntoView({ behavior: 'smooth' });
    };
    open();
    window.addEventListener('hashchange', open);
    return () => window.removeEventListener('hashchange', open);
  }, [engine, algorithm]);

  const comparing = engine.panes.length === 2;
  const last = engine.panes.length - 1;
  const { dims, plane } = engine.env;

  return (
    <div ref={root} className="grid scroll-mt-32 gap-5 lg:grid-cols-[300px_minmax(0,1fr)]">
      <aside className="order-last space-y-4 lg:order-none">
        <Section title="World">
          <div className="flex flex-wrap gap-1.5">
            {CONTROL_PRESETS.filter((p) => engine.canLiveIn(p.id)).map((p) => (
              <Chip key={p.id} active={engine.worldId === p.id} onClick={() => engine.setWorld(p.id)} title={p.description}>
                {p.label}
              </Chip>
            ))}
          </div>
          <p className="text-xs leading-relaxed text-steel">{CONTROL_PRESETS.find((p) => p.id === engine.worldId)!.description}</p>
        </Section>

        <Section title={comparing ? 'Agents' : 'Agent'}>
          {engine.panes.map((pane, i) => (
            <div key={i} className={`space-y-3 ${i > 0 ? 'border-t border-line pt-4' : ''}`}>
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: css(engine.colorOf(i)) }} />
                {i === last && algorithm ? (
                  <span className="font-semibold text-frost">{pane.info.name}</span>
                ) : (
                  <select
                    aria-label={i === last ? 'Algorithm' : 'Compared algorithm'}
                    className="w-full rounded-md border border-line bg-raised px-2 py-1.5 text-sm text-frost"
                    value={pane.info.id}
                    onChange={(e) => engine.setAlgorithm(i, e.target.value)}
                  >
                    {ALGOS.map((a) => (
                      <option key={a.id} value={a.id}>
                        {a.name}
                      </option>
                    ))}
                  </select>
                )}
              </div>
              <p className="text-xs text-steel">
                {pane.info.reference} · {pane.info.id === 'semi_gradient_sarsa' ? 'tiles over the state' : 'a neural network over the state'}{pane.info.control?.continuous && ', and a push of any strength'}
              </p>
              {pane.info.params.map((spec) => (
                <ParamSlider key={spec.key} spec={spec} value={pane.params[spec.key]} onChange={(v) => engine.setParam(i, spec.key, v)} />
              ))}
            </div>
          ))}
          <label className="flex cursor-pointer items-center gap-2 border-t border-line pt-3 text-sm text-frost">
            <input type="checkbox" className="accent-crimson" checked={comparing} onChange={(e) => engine.setComparing(e.target.checked)} />
            Compare side by side
          </label>
        </Section>
      </aside>

      <section className="min-w-0 space-y-4">
        {mission && algorithm && <EngineMission lesson={algorithm} mission={mission} engine={engine} />}
        <div className="panel overflow-hidden">
          <Hud engine={engine} root={root} />
          <div data-film className="viewport h-[46vh] min-h-72 bg-ink" data-live={engine.lively}>
            {engine.play && <ControlPad engine={engine} />}
            <Stage engine={engine} />
          </div>
        </div>

        <Transport engine={engine} />

        <div className="panel overflow-hidden">
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-line px-4 py-3">
            <h3 className="text-base font-semibold text-frost">What it believes every state is worth</h3>
            <span className="font-mono text-[11px] text-steel">
              across: {dims[plane[0]].name} · away: {dims[plane[1]].name} · height: V(s)
            </span>
          </div>
          <div data-film className="viewport h-[42vh] min-h-72 bg-ink" data-live={engine.running}>
            <Landscape engine={engine} />
          </div>
        </div>

        <Analysis engine={engine} />
      </section>
    </div>
  );
}

function Analysis({ engine }: { engine: ControlEngine }) {
  const last = engine.panes.length - 1;
  const deep = engine.networks(last).length > 0;
  const [chosen, setTab] = useState<'run' | 'inside' | 'seeds' | 'sweep'>('run');
  const tab = chosen === 'inside' && !deep ? 'run' : chosen;
  return (
    <div className="panel space-y-4 p-4">
      <Segmented
        value={tab}
        options={[['run', 'This run'], ...(deep ? [['inside', 'Inside the network'] as const] : []), ['seeds', 'Many seeds'], ['sweep', 'Sweep a parameter']]}
        onChange={setTab}
      />
      {tab === 'run' ? (
        <Chart
          title="Return per episode"
          unit="episode"
          cursor={engine.rewind === null ? null : engine.countShown(last)}
          series={engine.panes.map((p, i) => ({ label: p.info.name, color: engine.colorOf(i), values: p.trainer.returns }))}
        />
      ) : tab === 'inside' ? (
        <NetworkView engine={engine} index={last} />
      ) : (
        <StudyPanel key={`${tab}/${engine.worldId}/${engine.panes.map((p) => p.info.id)}`} engine={engine} mode={tab} />
      )}
    </div>
  );
}

function Hud({ engine, root }: { engine: ControlEngine; root: React.RefObject<HTMLElement | null> }) {
  const { stage, main } = engine;
  const score = stage && engine.score();
  let status = !engine.trained ? 'untrained' : engine.running ? 'learning' : 'paused';
  if (engine.rewind !== null) status = 'back in time';
  if (stage) status = 'exploration off';
  if (engine.play) status = engine.play.rival ? 'you against it' : 'you are playing';
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 border-b border-line px-4 py-2.5">
      <div className="flex flex-wrap items-baseline gap-3">
        {engine.panes.map((p, i) => (
          <span key={i} className="text-base font-semibold" style={{ color: css(engine.colorOf(i)) }}>
            {p.info.name}
          </span>
        ))}
        <span className="eyebrow text-steel">{status}</span>
      </div>
      <div className="flex flex-wrap items-center gap-4 font-mono text-xs text-steel">
        {score ? (
          <>
            <span>
              <span className="text-frost">{score.over}</span> of {score.n} done
            </span>
            {score.well > 0 && <span className="text-gold">{score.well} made it</span>}
            {score.mean !== null && (
              <span>
                mean return <span className="text-frost">{fmt(score.mean)}</span>
              </span>
            )}
          </>
        ) : (
          <>
            <span>
              <span className="text-frost">{engine.countShown(engine.panes.length - 1).toLocaleString('en')}</span> episodes
            </span>
            <span>
              <span className="text-frost">{main.trainer.totalSteps.toLocaleString('en')}</span> steps
            </span>
            {main.trainer.returns.last !== undefined && (
              <span>
                last return <span className="text-frost">{fmt(main.trainer.returns.last)}</span>
              </span>
            )}
          </>
        )}
        <VideoButton engine={engine} root={root} world={CONTROL_PRESETS.find((p) => p.id === engine.worldId)!.label} />
        <ShareButton link={() => encode(snapshot(engine))} />
      </div>
    </div>
  );
}
