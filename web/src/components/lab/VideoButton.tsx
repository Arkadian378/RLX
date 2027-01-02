'use client';

import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { Square, Video } from 'lucide-react';
import type { Player } from './player';
import { canFilm, film, save } from './video';

const never = () => () => {};
/** A last look at the end before the video stops. */
const TAIL_MS = 900;

/**
 * Makes a video of the lab. Standing still, it films the whole training played back from
 * the start; while something runs, it films that until it is stopped.
 * The canvases to film are those inside [data-film].
 */
export default function VideoButton({ engine, root, world }: { engine: Player; root: React.RefObject<HTMLElement | null>; world: string }) {
  const possible = useSyncExternalStore(never, canFilm, () => false);
  const [filming, setFilming] = useState<'replay' | 'live' | null>(null);
  const camera = useRef<ReturnType<typeof film> | null>(null);
  useEffect(() => () => camera.current?.stop(), []);

  // The playback has come to its end: so has the video.
  const over = filming === 'replay' && !engine.replaying;
  useEffect(() => {
    if (!over) return;
    const t = setTimeout(() => camera.current?.stop(), TAIL_MS);
    return () => clearTimeout(t);
  }, [over]);

  if (!possible) return null;
  const busy = engine.running || !!engine.play;
  const names = () => engine.panes.map((p) => p.info.name).join(' against ');

  const start = async () => {
    if (filming) return camera.current?.stop();
    const kind = busy ? 'live' : 'replay';
    if (kind === 'replay') {
      engine.rewindTo(0);
      engine.replay();
    }
    const last = engine.panes.length - 1;
    camera.current = film(
      () => [...(root.current?.querySelectorAll<HTMLCanvasElement>('[data-film] canvas') ?? [])],
      () => {
        const n = engine.countShown(last);
        return { title: `${names()} · ${world}`, count: `${engine.main.info.unit} ${n.toLocaleString('en')}`, foot: 'RLX · reinforcement learning, made visible' };
      },
    );
    setFilming(kind);
    const file = await camera.current.done;
    setFilming(null);
    if (file) save(file, `rlx-${engine.panes.map((p) => p.info.id).join('-vs-')}-${engine.worldId}`);
  };

  return (
    <button
      type="button"
      onClick={start}
      disabled={!filming && !busy && !engine.trained}
      title={filming ? 'Stop and download' : busy ? 'Film what is happening, until you stop it' : 'A video of the whole training, from the first episode. It is made here, in your browser'}
      className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs transition disabled:cursor-not-allowed disabled:opacity-40 ${filming ? 'border-flare/70 bg-crimson/15 text-blush' : 'border-line text-frost hover:border-flare/60 hover:text-blush'}`}
    >
      {filming ? <Square size={12} className="fill-current" /> : <Video size={13} />}
      <span aria-live="polite">{filming ? 'Stop filming' : 'Video'}</span>
    </button>
  );
}
