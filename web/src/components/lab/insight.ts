/** What the network view asks of an engine, whatever the world its agents live in. */
import type { NetworkInfo } from '@/rl/agent';
import type { Input } from '@/rl/nn';

/** The world as a small map, to paint what a unit does in each place. */
export interface WorldMap {
  rows: number;
  cols: number;
  /** What the network is given in place k; null where nobody can be. */
  input: (k: number) => Input | null;
  /** The place the agent is thinking about. */
  here: number | null;
  /** What the two directions are, when they are not space. */
  axes?: [string, string];
}

export interface Memories {
  size: number;
  capacity: number;
  /** How many of them happened in each place of the map. */
  counts: number[];
  /** The places of the last minibatch. */
  drawn: number[];
}

export interface Insight {
  readonly running: boolean;
  networks(index: number): NetworkInfo[];
  /** The weights on screen: now, or where the time machine is. */
  weights(index: number, network: number): ArrayLike<number>;
  /** What this network is thinking about at this moment. */
  thought(index: number, info: NetworkInfo): Input;
  map(index: number, info: NetworkInfo): WorldMap;
  memories(index: number): Memories | null;
}
