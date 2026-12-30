'use client';

/**
 * The player under the view: run, step and speed up the training, go back in
 * time, then watch what came out of it.
 */
import { Dices, Eye, FastForward, Gamepad2, Pause, Play, RotateCcw, SkipForward, StepForward, Swords, Users } from 'lucide-react';
import { SPEEDS, type LabEngine } from './engine';
import Timeline from './Timeline';
import { Btn } from './ui';

export default function Transport({ engine }: { engine: LabEngine }) {
  const main = engine.panes[engine.panes.length - 1];
  const { planning } = main.trainer;
  const waiting = engine.notReady;
  return (
    <div className="panel space-y-3 p-3">
      <div className="flex flex-wrap items-center gap-1.5">
        <Btn primary onClick={() => engine.toggle()} disabled={engine.allDone} icon={engine.running ? <Pause size={14} /> : <Play size={14} />} className="min-w-28">
          {engine.running ? 'Pause' : engine.trained ? 'Resume' : 'Train'}
        </Btn>
        <Btn onClick={() => engine.stepOnce()} disabled={engine.allDone} icon={<StepForward size={14} />} title="One move (one sweep for a planner)">
          Step
        </Btn>
        <Btn onClick={() => engine.episodeOnce()} disabled={engine.allDone} icon={<SkipForward size={14} />} title="Finish the episode in progress">
          {planning ? 'Sweep' : 'Episode'}
        </Btn>
        {!planning && (
          <Btn onClick={() => engine.trainEpisodes(100)} icon={<FastForward size={14} />} title="100 more episodes, as fast as this computer can">
            +100
          </Btn>
        )}
        <Btn onClick={() => engine.reset()} icon={<RotateCcw size={14} />} title="Forget everything and start again">
          Reset
        </Btn>
        <Btn onClick={() => engine.setSeed(engine.seed + 1)} icon={<Dices size={14} />} title="Start again with other luck. The same seed always gives the same run">
          Seed <span className="font-mono text-blush">{engine.seed}</span>
        </Btn>
        <label className="flex min-w-44 flex-1 items-center gap-3 pl-2 font-mono text-xs">
          <span className="text-steel">speed</span>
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
          <span className="w-24 shrink-0 text-blush">{SPEEDS[engine.speed].label}</span>
        </label>
      </div>

      <Timeline engine={engine} />

      <div className="flex flex-wrap items-center gap-1.5 border-t border-line pt-3">
        <Btn onClick={() => engine.watch()} disabled={!!waiting} icon={<Eye size={14} />} title={waiting ?? 'One episode with exploration off'}>
          Watch it
        </Btn>
        <Btn onClick={() => engine.crowd()} disabled={!!waiting} icon={<Users size={14} />} title={waiting ?? 'A hundred greedy episodes at once'}>
          {engine.team ? 'Send 100 teams' : 'Send 100 agents'}
        </Btn>
        {!engine.team && (
          <>
            <Btn onClick={() => (engine.play && !engine.play.rival ? engine.stopPlay() : engine.startPlay())} active={!!engine.play && !engine.play.rival} icon={<Gamepad2 size={14} />}>
              {engine.play && !engine.play.rival ? 'Stop playing' : 'Play it yourself'}
            </Btn>
            <Btn
              onClick={() => (engine.play?.rival ? engine.stopPlay() : engine.startPlay(true))}
              disabled={!!waiting && !engine.play?.rival}
              active={!!engine.play?.rival}
              icon={<Swords size={14} />}
              title={waiting ?? 'Same world, same luck, one move each. What it knows stays hidden until the end'}
            >
              {engine.play?.rival ? 'Give up' : 'Challenge it'}
            </Btn>
          </>
        )}
        {waiting && !engine.play && <p className="pl-2 text-xs text-steel">{waiting}</p>}
      </div>
    </div>
  );
}
