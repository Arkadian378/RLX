'use client';

import { useEffect, useState } from 'react';
import { getAlgorithm } from '@/rl/registry';
import Lab from './Lab';
import { decode } from './share';
import { Segmented } from './ui';

/** The lab page: every algorithm and every world, for one agent or for a team. */
export default function FreeLab() {
  const [mode, setMode] = useState<'one' | 'team'>('one');

  // A shared link decides which lab it needs; the lab then reads the rest.
  useEffect(() => {
    const open = () => {
      const algo = decode(window.location.hash)?.algo;
      if (algo) setMode(getAlgorithm(algo)?.kind === 'team' ? 'team' : 'one');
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
            ['team', 'A team'],
          ]}
          onChange={setMode}
        />
      </div>
      <Lab key={mode} team={mode === 'team'} />
    </div>
  );
}
