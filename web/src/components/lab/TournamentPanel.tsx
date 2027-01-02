'use client';

/** Every version of the hunters against every version of the prey: who beats whom, and whether anybody forgot how. */
import { useEffect, useState } from 'react';
import { Trophy } from 'lucide-react';
import { SelfPlay, tournament, type Version } from '@/rl/algorithms/self_play';
import { TeamTrainer } from '@/rl/team';
import { css, inkOn, ramp } from './colors';
import type { LabEngine } from './engine';
import { Btn } from './ui';

const GAMES = 60;
/** More versions than these are thinned out: the first and the latest always stay. */
const MOST = 7;

interface Table {
  agent: SelfPlay;
  versions: Version[];
  /** One row for each version of the hunters, filled one at a time. */
  rows: number[][];
}

/** The self-play agent of a lab, if there is one. */
export function playerOf(engine: LabEngine): { agent: SelfPlay; trainer: TeamTrainer } | null {
  const { trainer } = engine.main;
  return trainer instanceof TeamTrainer && trainer.agent instanceof SelfPlay ? { agent: trainer.agent, trainer } : null;
}

export default function TournamentPanel({ engine }: { engine: LabEngine }) {
  const main = playerOf(engine);
  const [table, setTable] = useState<Table | null>(null);
  const shown = table && table.agent === main?.agent ? table : null;
  const busy = !!shown && shown.rows.length < shown.versions.length;

  // One row at a time, so the page never stops.
  useEffect(() => {
    if (!shown || !busy || !main) return;
    const t = setTimeout(() => {
      const row = tournament(shown.agent, main.trainer.env, shown.versions, GAMES, shown.rows.length);
      setTable({ ...shown, rows: [...shown.rows, row] });
    }, 0);
    return () => clearTimeout(t);
  }, [shown, busy, main]);

  if (!main) return null;
  const play = () => {
    engine.pause();
    const all = [...main.agent.versions, ...(main.agent.episodes > main.agent.versions[main.agent.versions.length - 1].episode ? [main.agent.now()] : [])];
    const versions = all.length <= MOST ? all : Array.from({ length: MOST }, (_, i) => all[Math.round((i * (all.length - 1)) / (MOST - 1))]);
    setTable({ agent: main.agent, versions, rows: [] });
  };
  const stale = shown && main.agent.episodes > shown.versions[shown.versions.length - 1].episode;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-4">
        <Btn primary onClick={play} disabled={busy || main.agent.episodes < 1} icon={<Trophy size={14} />}>
          {busy ? 'Playing…' : shown ? 'Play it again' : 'Play the tournament'}
        </Btn>
        <p className="max-w-[60ch] text-[13px] text-steel">
          {main.agent.episodes < 1
            ? 'Train them first. Along the way both sides are stored as they are, further and further apart.'
            : stale
              ? 'They have trained more since this table.'
              : `Every version of the hunters meets every version of the prey, ${GAMES} times.`}
        </p>
      </div>
      {shown && (
        <div className="overflow-x-auto">
          <table className="border-separate border-spacing-1 font-mono text-xs">
            <caption className="caption-bottom pt-3 text-left font-sans text-[13px] text-steel">
              How often the prey is caught. A column that gets lighter going down: the hunters learned to beat that prey, and did not forget.
            </caption>
            <thead>
              <tr>
                <th className="pr-3 text-left font-normal text-steel">hunters ↓ prey →</th>
                {shown.versions.map((v) => (
                  <th key={v.episode} scope="col" className="min-w-14 px-1 pb-1 text-center font-normal text-steel">
                    {v.episode.toLocaleString('en')}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {shown.versions.map((v, r) => (
                <tr key={v.episode}>
                  <th scope="row" className="pr-3 text-right font-normal text-steel">
                    {v.episode.toLocaleString('en')}
                  </th>
                  {shown.versions.map((p, c) => {
                    const won = shown.rows[r]?.[c];
                    const tile = ramp(won ?? 0);
                    return (
                      <td key={p.episode} className="h-10 rounded text-center" style={won === undefined ? { background: 'var(--color-raised)' } : { background: css(tile), color: css(inkOn(tile)) }}>
                        {won === undefined ? '' : `${Math.round(100 * won)}%`}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
