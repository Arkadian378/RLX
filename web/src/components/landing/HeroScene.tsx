'use client';

/**
 * The landing scene is a real run, not an animation: Value Iteration solves a
 * maze sweep by sweep (the value rises from the goal), then an agent walks
 * the policy it found, then everything starts again.
 */
import { useEffect, useState } from 'react';
import dynamic from 'next/dynamic';
import { LabEngine } from '@/components/lab/engine';
import { C } from '@/components/lab/colors';
import { DEFAULT_VIEW } from '@/components/lab/view';

const GridView3D = dynamic(() => import('@/components/lab/GridView3D'), { ssr: false });

const MAZE = [
  'S...#.......',
  '.##.#.####..',
  '.#....#..#..',
  '.#.####.##.#',
  '.#......#...',
  '.####.###.#.',
  '......#...#G',
];

function makeEngine() {
  const engine = new LabEngine('gridworld', ['value_iteration']);
  engine.editWorld({ layout: MAZE, rewards: { step: 0, goal: 1, hole: 0, cliff: -100 }, slip: 0, maxSteps: 200 });
  engine.setParam(0, 'gamma', 0.93);
  engine.setSpeed(1);
  return engine;
}

export default function HeroScene() {
  const [engine] = useState(makeEngine);

  useEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      // No motion: show the solved maze, still.
      engine.trainEpisodes(1000);
      return;
    }
    let timer = 0;
    const loop = () => {
      if (engine.running) return void (timer = window.setTimeout(loop, 300));
      if (!engine.allDone) {
        engine.start();
      } else if (!engine.playback) {
        engine.watch();
      } else if (engine.playbackStep() > engine.panes[0].playback![0].states.length + 6) {
        engine.reset();
      }
      timer = window.setTimeout(loop, 300);
    };
    timer = window.setTimeout(loop, 900);
    return () => {
      window.clearTimeout(timer);
      engine.dispose();
    };
  }, [engine]);

  return (
    <GridView3D
      engine={engine}
      index={0}
      options={{ ...DEFAULT_VIEW, trail: true }}
      accent={C.cyan}
      brush={null}
      onHover={() => {}}
      showcase
      className="absolute inset-0"
    />
  );
}
