'use client';

import { useEffect, useState } from 'react';
import { getAlgorithm } from '@/rl/registry';
import ControlLab from './ControlLab';
import Lab from './Lab';
import { decode } from './share';
import { Segmented } from './ui';

/** The lab page: every algorithm and every world, for one agent or for a team, on a grid or not. */
export default function FreeLab() {
  const [mode, setMode] = useState<'one' | 'control' | 'team'>('one');

  // A shared link decides which lab it needs; the lab then reads the rest.
  useEffect(() => {
    const open = () => {
      const link = decode(window.location.hash);
      const algo = link?.algo;
      if (link?.controlId) setMode('control');
      else if (algo) setMode(getAlgorithm(algo)?.kind === 'team' ? 'team' : 'one');
    };
    open();
    window.addEventListener('hashchange', open);
    return () => window.removeEventListener('hashchange', open);
  }, []);

  return (
    <div className="space-y-5">
      <div className="flex">
        <Segmented
          value={mode}
          options={[
            ['one', 'One agent'],
            ['control', 'Continuous worlds'],
            ['team', 'A team'],
          ]}
          onChange={setMode}
        />
      </div>
      {mode === 'control' ? <ControlLab /> : <Lab key={mode} team={mode === 'team'} />}
    </div>
  );
}
