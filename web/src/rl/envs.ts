/**
 * The classic tabular environments, as GridEnv presets.
 * Layouts and rewards match `rlx/envs/classic.py`.
 */
import { GridEnv, type GridConfig } from './grid';

export interface EnvPreset {
  id: string;
  label: string;
  description: string;
  config: GridConfig;
}

const frozen = (rows: string[]) => rows.map((r) => r.replaceAll('F', '.'));

export const ENV_PRESETS: EnvPreset[] = [
  {
    id: 'gridworld',
    label: 'GridWorld',
    description: 'A small deterministic maze: -1 per step, +10 at the goal. The shortest path wins.',
    config: {
      name: 'GridWorld',
      layout: ['S....', '.##..', '...#.', '.#...', '...#G'],
      rewards: { step: -1, goal: 10 },
      maxSteps: 100,
    },
  },
  {
    id: 'frozenlake4',
    label: 'FrozenLake 4x4',
    description: 'Slippery ice: each move goes where you meant only 1 time in 3. +1 at the goal, holes end the episode.',
    config: {
      name: 'FrozenLake 4x4',
      layout: frozen(['SFFF', 'FHFH', 'FFFH', 'HFFG']),
      rewards: { step: 0, goal: 1, hole: 0 },
      slip: 2 / 3,
      maxSteps: 100,
    },
  },
  {
    id: 'frozenlake8',
    label: 'FrozenLake 8x8',
    description: 'The larger slippery lake: long detours are worth it to stay away from the holes.',
    config: {
      name: 'FrozenLake 8x8',
      layout: frozen([
        'SFFFFFFF',
        'FFFFFFFF',
        'FFFHFFFF',
        'FFFFFHFF',
        'FFFHFFFF',
        'FHHFFFHF',
        'FHFFHFHF',
        'FFFHFFFG',
      ]),
      rewards: { step: 0, goal: 1, hole: 0 },
      slip: 2 / 3,
      maxSteps: 100,
    },
  },
  {
    id: 'cliffwalking',
    label: 'CliffWalking',
    description: 'Sutton & Barto Example 6.6: -1 per step, -100 and back to the start for stepping on the cliff.',
    config: {
      name: 'CliffWalking',
      layout: ['............', '............', '............', 'SCCCCCCCCCCG'],
      rewards: { step: -1, goal: -1, cliff: -100 },
      maxSteps: 500,
    },
  },
];

/** Worlds for several agents (see team.ts): the first S goes with the first G, reading row by row, and so on. */
const teamRewards = { step: -0.1, goal: 1 };
export const TEAM_PRESETS: EnvPreset[] = [
  {
    id: 'switch',
    label: 'Switch',
    description: 'Two agents, two rooms, one corridor a single cell wide: somebody has to wait. -0.1 per step until home, +1 for getting there.',
    config: { name: 'Switch', layout: ['S.###.G', '.......', 'G.###.S'], rewards: teamRewards, maxSteps: 60 },
  },
  {
    id: 'crossing',
    label: 'Crossing',
    description: 'Two roads, one crossing, and both agents reach it at the same moment.',
    config: { name: 'Crossing', layout: ['##S##', '##.##', 'S...G', '##.##', '##G##'], rewards: teamRewards, maxSteps: 60 },
  },
  {
    id: 'rushhour',
    label: 'Rush hour',
    description: 'Three agents and two corridors: two go one way, the third comes back the other.',
    config: {
      name: 'Rush hour',
      layout: ['S..#..G', '.......', 'S..#..G', '.......', 'G..#..S'],
      rewards: teamRewards,
      maxSteps: 60,
    },
  },
];

export const getPreset = (id: string) => [...ENV_PRESETS, ...TEAM_PRESETS].find((p) => p.id === id);

export function makeEnv(id: string, seed?: number): GridEnv {
  const preset = getPreset(id);
  if (!preset) throw new Error(`Unknown environment '${id}'.`);
  return new GridEnv(preset.config, seed);
}
