'use client';

/**
 * The time machine: a slider over the film of the training. Drag it and the
 * tiles, the arrows and the path go back to what the agent believed then.
 */
import { Film, Radio, Square } from 'lucide-react';
import type { LabEngine } from './engine';
import { Btn } from './ui';

export default function Timeline({ engine }: { engine: LabEngine }) {
  const { frames } = engine;
  const last = frames.length - 1;
  const at = engine.rewind ?? last;
  const { unit } = engine.panes[engine.panes.length - 1].info;
  const empty = last < 1;
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-t border-line pt-3">
      <Btn
        onClick={() => (engine.replaying ? engine.rewindTo(engine.rewind) : engine.replay())}
        disabled={empty}
        active={engine.replaying}
        icon={engine.replaying ? <Square size={13} /> : <Film size={14} />}
        title="Play the whole training back, from the first episode"
      >
        {engine.replaying ? 'Stop' : 'Replay learning'}
      </Btn>
      <input
        type="range"
        aria-label="Go back in time"
        aria-valuetext={`${unit} ${frames[at].count}`}
        className="slider min-w-40 flex-1"
        min={0}
        max={Math.max(1, last)}
        step={1}
        value={empty ? 1 : at}
        disabled={empty}
        style={{ ['--fill' as string]: `${empty ? 100 : (100 * at) / last}%` }}
        onChange={(e) => engine.rewindTo(Number(e.target.value))}
      />
      <span className="w-36 shrink-0 font-mono text-xs text-steel">
        {unit} <span className="text-frost">{frames[at].count.toLocaleString('en')}</span>
      </span>
      <button
        type="button"
        onClick={() => engine.rewindTo(null)}
        disabled={engine.rewind === null}
        className={`flex items-center gap-1.5 font-mono text-xs transition ${engine.rewind === null ? 'text-flare' : 'text-steel hover:text-blush'}`}
        title="Back to the present"
      >
        <Radio size={13} /> now
      </button>
    </div>
  );
}
