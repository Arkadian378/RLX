'use client';

import { useState } from 'react';
import Lab from './Lab';
import { Segmented } from './ui';

/** The lab page: every algorithm and every world, for one agent or for a team. */
export default function FreeLab() {
  const [mode, setMode] = useState<'one' | 'team'>('one');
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
