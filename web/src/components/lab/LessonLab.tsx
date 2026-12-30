'use client';

/** The lab of a lesson: on a grid, in the continuous worlds, or, for the deep methods, in both. */
import { useEffect, useState } from 'react';
import { getAlgorithm } from '@/rl/registry';
import ControlLab from './ControlLab';
import Lab from './Lab';
import { decode } from './share';
import { Segmented } from './ui';

export default function LessonLab({ algorithm }: { algorithm: string }) {
  const info = getAlgorithm(algorithm)!;
  const [world, setWorld] = useState<'grid' | 'control'>(info.kind === 'control' ? 'control' : 'grid');
  const both = !!info.control && info.kind !== 'control';

  useEffect(() => {
    if (!both) return;
    const open = () => {
      const link = decode(window.location.hash);
      if (link) setWorld(link.controlId ? 'control' : 'grid');
    };
    open();
    window.addEventListener('hashchange', open);
    return () => window.removeEventListener('hashchange', open);
  }, [both]);

  return (
    <div className="space-y-5">
      {both && (
        <Segmented
          value={world}
          options={[
            ['grid', 'On a grid'],
            ['control', 'Continuous worlds'],
          ]}
          onChange={setWorld}
        />
      )}
      {world === 'control' ? <ControlLab algorithm={algorithm} /> : <Lab algorithm={algorithm} />}
    </div>
  );
}
