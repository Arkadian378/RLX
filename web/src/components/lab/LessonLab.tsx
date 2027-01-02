'use client';

/** The lab of a lesson, with its mission: on a grid, in the continuous worlds, in both, or one of its own. */
import { useEffect, useState } from 'react';
import dynamic from 'next/dynamic';
import MissionCard from '@/components/journey/MissionCard';
import type { Listing } from '@/lib/listing';
import { MISSIONS, inLab } from '@/lib/missions';
import { CONTROL_PRESETS } from '@/rl/control';
import { getAlgorithm } from '@/rl/registry';
import { decode } from './share';
import { Segmented } from './ui';

const loading = () => <div className="panel grid h-96 place-items-center font-mono text-xs text-steel">Opening the lab…</div>;
const Lab = dynamic(() => import('./Lab'), { loading });
const ControlLab = dynamic(() => import('./ControlLab'), { loading });
const BanditLab = dynamic(() => import('./BanditLab'), { loading });
const BellmanLab = dynamic(() => import('./BellmanLab'), { loading });
const PredictionLab = dynamic(() => import('./PredictionLab'), { loading });
const BiasLab = dynamic(() => import('./BiasLab'), { loading });
const SamplingLab = dynamic(() => import('./SamplingLab'), { loading });
const TriadLab = dynamic(() => import('./TriadLab'), { loading });
const MatrixLab = dynamic(() => import('./MatrixLab'), { loading });

type Place = 'own' | 'grid' | 'control';
/** What the lab of its own is about, where there is also a grid. */
const OWN: Record<string, string> = { double_q_learning: 'The bias', off_policy_mc: 'The two estimates' };
const LABELS: Record<Place, string> = { own: 'Its own lab', grid: 'On a grid', control: 'Continuous worlds' };

/** Where a lesson can be tried, first the place of its mission. */
function placesOf(id: string): Place[] {
  const info = getAlgorithm(id)!;
  const mission = MISSIONS[id];
  const places: Place[] = [];
  if (!inLab(mission)) places.push('own');
  if (info.make || info.makeTeam) places.push('grid');
  if (info.control) places.push('control');
  const home = inLab(mission) && CONTROL_PRESETS.some((p) => p.id === mission.world) ? 'control' : places[0];
  return [home, ...places.filter((p) => p !== home)];
}

export default function LessonLab({ algorithm, listings }: { algorithm: string; listings?: Record<string, Listing> }) {
  const [places] = useState(() => placesOf(algorithm));
  const [place, setPlace] = useState(places[0]);
  const mission = MISSIONS[algorithm];

  // A link to an experiment opens the lab it needs.
  useEffect(() => {
    if (places.length < 2) return;
    const open = () => {
      const link = decode(window.location.hash);
      if (!link) return;
      const wanted: Place = link.controlId ? 'control' : link.worldId || link.world || !places.includes('own') ? 'grid' : 'own';
      if (places.includes(wanted)) setPlace(wanted);
    };
    open();
    window.addEventListener('hashchange', open);
    return () => window.removeEventListener('hashchange', open);
  }, [places]);

  return (
    <div className="space-y-5">
      {places.length > 1 && <Segmented value={place} options={places.map((p) => [p, (p === 'own' && OWN[algorithm]) || LABELS[p]] as const)} onChange={setPlace} />}
      {place === 'own' ? (
        <OwnLab algorithm={algorithm} />
      ) : place === 'control' ? (
        <ControlLab algorithm={algorithm} mission={inLab(mission) && place === places[0] ? mission : undefined} />
      ) : (
        <Lab algorithm={algorithm} listings={listings} env={inLab(mission) && place === places[0] ? mission.world : undefined} mission={inLab(mission) && place === places[0] ? mission : undefined} />
      )}
    </div>
  );
}

/** The labs made for one lesson: each says when its mission is reached. */
function OwnLab({ algorithm }: { algorithm: string }) {
  const [reached, setReached] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  /** For the missions in two parts: what has been seen so far. */
  const [seen, setSeen] = useState({ explosion: false, calm: false });
  const reach = (yes: boolean) => yes && setReached(true);
  const { text, hint } = MISSIONS[algorithm];
  return (
    <>
      <MissionCard lesson={algorithm} text={text} hint={hint} reached={reached}>
        {note && <span className="font-mono">{note}</span>}
      </MissionCard>
      {algorithm === 'bandits' && (
        <BanditLab
          onAverage={(best) => {
            setNote(`the best of the three: ${best.toFixed(0)}% in the last 100 pulls`);
            reach(best > BEST_ARM);
          }}
        />
      )}
      {algorithm === 'mdp' && (
        <BellmanLab
          onRight={(n) => {
            setNote(`${Math.min(n, RIGHT)} of ${RIGHT}`);
            reach(n >= RIGHT);
          }}
        />
      )}
      {algorithm === 'td_prediction' && (
        <PredictionLab
          onError={(td) => {
            setNote(`error of TD(0): ${td.toFixed(3)}`);
            reach(td < SMALL_ERROR);
          }}
        />
      )}
      {algorithm === 'off_policy_mc' && (
        <SamplingLab
          onError={(off) => {
            setNote(`the ordinary estimate, off by ${off.toFixed(3)}`);
            reach(off < CLOSE);
          }}
        />
      )}
      {algorithm === 'deadly_triad' && (
        <TriadLab
          onOutcome={({ explosion, calm }) => {
            const now = { explosion: seen.explosion || explosion, calm: seen.calm || calm };
            if (now.explosion === seen.explosion && now.calm === seen.calm) return;
            setSeen(now);
            setNote(now.explosion && now.calm ? 'seen both' : now.explosion ? 'it exploded: now take one away' : 'calm with two: now with all three');
            reach(now.explosion && now.calm);
          }}
        />
      )}
      {algorithm === 'double_q_learning' && <BiasLab onFooled={() => setReached(true)} />}
      {algorithm === 'vdn_vs_qmix' && <MatrixLab onOutcome={([vdn, qmix], best) => reach(qmix === best && vdn < best)} />}
    </>
  );
}

// What each mission asks. They are here, and not in the labs, so that the labs load only when they are needed.
const BEST_ARM = 90;
const RIGHT = 3;
const SMALL_ERROR = 0.04;
const CLOSE = 0.1;
