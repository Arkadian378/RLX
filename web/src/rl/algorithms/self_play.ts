/**
 * Self-play between hunters and a prey (Bansal et al. 2018, here with tables).
 *
 * Nobody writes the opponent: each side learns against the other, which is learning
 * too. Every agent runs Q-learning on its own reward,
 *
 *     Q_i(o_i, a_i) <- Q_i(o_i, a_i) + alpha * [ r_i + gamma * max_a' Q_i(o_i', a') - Q_i(o_i, a_i) ]
 *
 * and the hunters share one table, since they do the same job.
 *
 * The danger is to learn only how to beat the opponent of today, and forget how to beat
 * the one of yesterday. So every now and then a side is frozen and stored in a pool, and
 * with probability `past` an episode is played against an old version: one side plays as
 * it was then, and only the other learns.
 */
import type { Params } from '../agent';
import type { Features } from '../nn';
import { Rng, argmaxRandom } from '../random';
import { makeTeamEnv } from '../chase';
import { look, type TeamEnv, type TeamTransition, type TeamView } from '../team';
import { IndependentQLearning } from './iql';

type Table = Map<string, Float64Array>;

/** Both sides as they were after some episodes. */
export interface Version {
  episode: number;
  hunters: Table;
  prey: Table;
}

const copy = (table: Table): Table => new Map(Array.from(table, ([key, row]) => [key, row.slice()]));
/** Versions are stored further and further apart: after this many episodes, then each time it has doubled. */
const FIRST_VERSION = 125;

export class SelfPlay extends IndependentQLearning {
  /** From the one that knows nothing to the latest, in order. */
  readonly versions: Version[] = [{ episode: 0, hunters: new Map(), prey: new Map() }];
  episodes = 0;
  /** The side that plays as it was, and when; null while both are learning. */
  ghost: { side: 'hunters' | 'prey'; version: Version } | null = null;
  private readonly prey: number;

  constructor(env: TeamEnv, params: Params, seed?: number) {
    super(env, params, seed);
    this.prey = this.nAgents - 1;
    for (let i = 1; i < this.prey; i++) this.tables[i] = this.tables[0]; // one table for all the hunters
  }

  private sideOf(i: number): 'hunters' | 'prey' {
    return i === this.prey ? 'prey' : 'hunters';
  }

  act(view: TeamView, greedy = false): number[] {
    if (greedy || !this.ghost) return super.act(view, greedy);
    const { side, version } = this.ghost;
    return view.obs.map((obs, i) => (this.sideOf(i) === side ? this.play(version[side], obs, this.params.epsilon) : this.actOne(i, obs, false)));
  }

  /** The move of a table, from now or from the past. What it has never seen, it plays at random. */
  play(table: Table, obs: Features, epsilon: number, rng = this.rng): number {
    const row = table.get(obs.join());
    if (!row || rng.random() < epsilon) return rng.int(this.nActions);
    return argmaxRandom(row, rng);
  }

  protected learns(i: number): boolean {
    return this.ghost?.side !== this.sideOf(i);
  }

  observe(t: TeamTransition): void {
    super.observe(t);
    if (t.terminated || t.truncated) this.nextEpisode();
  }

  private nextEpisode(): void {
    this.episodes++;
    const latest = this.versions[this.versions.length - 1];
    if (this.episodes >= Math.max(FIRST_VERSION, 2 * latest.episode)) this.versions.push(this.now());
    const old = this.versions.slice(1);
    this.ghost = old.length && this.rng.random() < this.params.past ? { side: this.rng.random() < 0.5 ? 'hunters' : 'prey', version: this.rng.pick(old) } : null;
  }

  /** Both sides as they are, copied. */
  now(): Version {
    return { episode: this.episodes, hunters: copy(this.tables[0]), prey: copy(this.tables[this.prey]) };
  }
}

/**
 * The hunters of one version against the prey of every version: how often they catch it.
 * All the rows together say whether getting better today cost something against yesterday.
 */
export function tournament(agent: SelfPlay, world: TeamEnv, versions: readonly Version[], games: number, hunters: number): number[] {
  const prey = world.nAgents - 1;
  const table = versions[hunters].hunters;
  const rng = new Rng(hunters);
  return versions.map((p) => {
    // The same starts for everybody: the differences are in who plays.
    const env = makeTeamEnv(world.config, 1);
    let caught = 0;
    for (let g = 0; g < games; g++) {
      env.reset();
      for (;;) {
        const { obs } = look(env);
        const { terminated, truncated } = env.step(obs.map((o, i) => agent.play(i === prey ? p.prey : table, o, 0, rng)));
        if (terminated) caught++;
        if (terminated || truncated) break;
      }
    }
    return caught / games;
  });
}
