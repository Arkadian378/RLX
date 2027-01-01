'use client';

/** The mission of a lesson whose lab has an engine: how the training on screen is doing against it. */
import { fmt } from '@/components/lab/colors';
import type { Player } from '@/components/lab/player';
import type { LabMission } from '@/lib/missions';
import { WINDOW } from '@/rl/milestone';
import MissionCard from './MissionCard';

interface Props {
  lesson: string;
  mission: LabMission;
  engine: Player & { setWorld: (id: string) => void };
}

/** Rendered again by the lab, which follows the engine. */
export default function EngineMission({ lesson, mission, engine }: Props) {
  const { milestone, trainer, info, params } = engine.main;
  const { mean, steps, over = WINDOW, within, keep = {} } = mission.goal;
  const reached = milestone?.reachedAt != null;
  const late = within !== undefined && trainer.count >= within && !reached;
  const low = Object.entries(keep).find(([key, least]) => params[key] < least);
  const label = low && info.params.find((p) => p.key === low[0])?.label;
  const recent = (steps === undefined ? trainer.returns : trainer.lengths).recent(over);

  return (
    <MissionCard lesson={lesson} text={mission.text} hint={mission.hint} reached={reached}>
      {!milestone ? (
        <button type="button" onClick={() => engine.setWorld(mission.world)} className="text-blush underline underline-offset-4 hover:text-frost">
          Back to the world of the mission
        </button>
      ) : reached ? (
        <span className="font-mono">
          reached at {info.unit} <span className="text-gold">{milestone.reachedAt}</span>
        </span>
      ) : label ? (
        <span className="text-ice">
          It only counts with the {label} at {low[1]} or more.
        </span>
      ) : late ? (
        <span className="flex items-center gap-3">
          <span className="text-ice">
            {within} {info.unit}s are gone.
          </span>
          <button type="button" onClick={() => engine.reset()} className="text-blush underline underline-offset-4 hover:text-frost">
            Start again
          </button>
        </span>
      ) : (
        trainer.count > 0 && (
          <span className="font-mono">
            {mean === undefined && steps === undefined ? (
              <>
                {info.unit} <span className="text-frost">{trainer.count}</span>
                {within && ` of ${within}`}
              </>
            ) : (
              <>
                last {Math.min(over, trainer.count)}: mean {steps === undefined ? 'return' : 'steps'} <span className="text-frost">{fmt(recent)}</span>, to reach {steps ?? mean}
                {within && ` · episode ${trainer.count} of ${within}`}
              </>
            )}
          </span>
        )
      )}
    </MissionCard>
  );
}
