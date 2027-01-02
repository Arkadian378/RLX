'use client';

/**
 * An experiment inside the text: one world, its agents, and only the sliders that the
 * paragraph speaks of. It starts when it comes into view and rests when it leaves. The
 * full lab is one link away.
 */
import { useEffect, useEffectEvent, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import dynamic from 'next/dynamic';
import { ArrowDown, Eye, FastForward, Pause, Play, RotateCcw } from 'lucide-react';
import Inline from '@/components/journey/Inline';
import { useWebGL } from '@/components/scene/webgl';
import { actorOf, type Live } from '@/lib/explanation';
import { getAlgorithm } from '@/rl/registry';
import Chart from './Chart';
import { accentOf, css } from './colors';
import { ControlEngine } from './control-engine';
import { LabEngine } from './engine';
import GridView2D from './GridView2D';
import ParamSlider from './ParamSlider';
import { decode, type Shared } from './share';
import { Btn } from './ui';
import { DEFAULT_VIEW, type ViewOptions } from './view';

const loading = () => <div className="grid h-72 w-full place-items-center font-mono text-xs text-steel">Loading 3D…</div>;
const GridView3D = dynamic(() => import('./GridView3D'), { ssr: false, loading });
const Stage = dynamic(() => import('./ControlScene').then((m) => m.Stage), { ssr: false, loading });

/** "fast" on the speed slider: the learning is over in seconds, and can still be followed. */
const SPEED = 3;

interface Props {
  lesson: string;
  live: Live;
}

/** An experiment without a world happens where the algorithm is at home. */
function build(lesson: string, live: Live): { engine: LabEngine | ControlEngine; link: Shared; id: string } {
  const id = actorOf(lesson, live.hash);
  const info = getAlgorithm(id)!;
  const link = decode(live.hash)!;
  const onGrid = !link.controlId && (!!info.make || !!info.makeTeam);
  const engine = onGrid ? new LabEngine(info.defaultEnv, [id]) : new ControlEngine(link.controlId ?? info.control!.defaultEnv, [id]);
  engine.speed = SPEED;
  return { engine, link, id };
}

export default function LiveFigure({ lesson, live }: Props) {
  const [{ engine, link, id }] = useState(() => build(lesson, live));
  useSyncExternalStore(engine.subscribe, engine.getVersion, engine.getVersion);
  const webgl = useWebGL();
  const root = useRef<HTMLElement>(null);
  const [seen, setSeen] = useState(false);

  const enter = useEffectEvent(() => {
    if (seen) return;
    setSeen(true);
    if (engine instanceof LabEngine) engine.apply(link, id);
    else engine.apply({ ...link, controlId: link.controlId ?? engine.worldId }, id);
  });
  const leave = useEffectEvent(() => {
    if (engine.running) engine.pause();
  });
  useEffect(() => {
    const io = new IntersectionObserver(([e]) => (e.isIntersecting ? enter() : leave()), { threshold: 0.15 });
    io.observe(root.current!);
    return () => {
      io.disconnect();
      engine.dispose();
    };
  }, [engine]);

  const last = engine.panes.length - 1;
  const { main } = engine;
  const colorOf = (i: number) => accentOf(engine.panes[i].info.id, i < last);
  // Flat unless asked for: a browser can only draw a few 3D scenes at a time.
  const dim = /(^|&)view=3d(&|$)/.test(live.hash) && webgl ? '3d' : '2d';
  // The same object until it changes: the views redraw when it does.
  const view = useMemo<ViewOptions>(() => ({ ...DEFAULT_VIEW, dim, layer: link.layer ?? 'values' }), [dim, link.layer]);
  const View = dim === '3d' ? GridView3D : GridView2D;
  const sliders = main.info.params.filter((p) => live.sliders.includes(p.key));
  const here = actorOf(lesson, live.hash) === lesson;

  return (
    <figure ref={root} className="live">
      <div className="panel overflow-hidden">
        {engine instanceof LabEngine ? (
          <div className={`grid gap-px bg-line ${last ? 'sm:grid-cols-2' : ''}`}>
            {engine.panes.map((pane, i) => (
              <div key={`${i}-${pane.info.id}-${pane.env.rows}x${pane.env.cols}`} className="bg-panel">
                <Name color={css(colorOf(i))} name={pane.info.name} count={engine.countShown(i)} unit={pane.info.unit} />
                <div className="viewport bg-ink" data-live={engine.running || !!engine.playback}>
                  <View engine={engine} index={i} options={view} accent={colorOf(i)} brush={null} onHover={nobody} />
                </div>
              </div>
            ))}
          </div>
        ) : (
          <>
            {engine.panes.map((pane, i) => (
              <Name key={i} color={css(colorOf(i))} name={pane.info.name} count={engine.countShown(i)} unit={pane.info.unit} />
            ))}
            <div className="viewport h-72 bg-ink" data-live={engine.lively}>
              {seen && <Stage engine={engine} />}
            </div>
          </>
        )}
        {sliders.length > 0 && (
          <div className="grid gap-x-8 gap-y-3 border-t border-line px-5 py-4 sm:grid-cols-2">
            {sliders.map((spec) => (
              <ParamSlider key={spec.key} spec={spec} value={main.params[spec.key]} onChange={(v) => engine.panes.forEach((p, i) => p.info.params.some((s) => s.key === spec.key) && engine.setParam(i, spec.key, v))} />
            ))}
          </div>
        )}
        {live.chart && (
          <div className="border-t border-line p-4">
            <Chart title={engine instanceof LabEngine && engine.chase ? 'Return of the hunters per episode' : main.trainer.planning ? 'Greedy-policy return per step' : 'Return per episode'} unit={main.info.unit} series={engine.panes.map((p, i) => ({ label: p.info.name, color: colorOf(i), values: p.trainer.returns }))} />
          </div>
        )}
        <div className="flex flex-wrap items-center gap-1.5 border-t border-line p-3">
          <Btn primary onClick={() => engine.toggle()} disabled={engine.allDone} icon={engine.running ? <Pause size={14} /> : <Play size={14} />} className="min-w-24">
            {engine.running ? 'Pause' : 'Train'}
          </Btn>
          {!main.trainer.planning && (
            <Btn onClick={() => engine.trainEpisodes(100)} icon={<FastForward size={14} />} title="100 more episodes">
              +100
            </Btn>
          )}
          <Btn onClick={() => engine.watch()} disabled={!!engine.notReady} icon={<Eye size={14} />} title={engine.notReady ?? 'One episode with exploration off'}>
            Watch it
          </Btn>
          <Btn onClick={() => engine.reset()} icon={<RotateCcw size={14} />} title="Forget everything and start again">
            Reset
          </Btn>
          <a href={`${here ? '' : '/lab'}#${live.hash}`} className="ml-auto flex items-center gap-1.5 px-2 text-xs text-steel! no-underline! hover:text-blush!">
            Open it in the lab {here && <ArrowDown size={13} aria-hidden />}
          </a>
        </div>
      </div>
      {live.caption && (
        <figcaption>
          <Inline text={live.caption} />
        </figcaption>
      )}
    </figure>
  );
}

const nobody = () => {};

function Name({ color, name, count, unit }: { color: string; name: string; count: number; unit: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-line px-4 py-2 text-sm">
      <span className="font-semibold" style={{ color }}>
        {name}
      </span>
      <span className="font-mono text-xs text-steel">
        <span className="text-frost">{count.toLocaleString('en')}</span> {unit}
        {count === 1 ? '' : 's'}
      </span>
    </div>
  );
}
