/**
 * The training loop, cut into small steps so the page can draw between them.
 *
 * `Trainer.step()` does one unit of work: one move in the environment for a
 * learning agent, one planning step (a sweep, or a Policy Iteration cycle)
 * for a planning agent. The page calls it as often as its frame budget allows:
 * once per frame to watch every move, thousands of times to train fast.
 */
import { Agent, PlanningAgent } from './agent';
import { MCTS } from './algorithms/mcts';
import { Curve } from './curve';
import type { GridEnv } from './grid';

export interface Rollout {
  states: number[];
  ret: number;
  terminated: boolean;
}

/** Play one episode without learning. `greedy` turns exploration off. */
export function rollout(env: GridEnv, agent: Agent, greedy = true): Rollout {
  let state = env.reset();
  const states = [state];
  let ret = 0;
  for (;;) {
    const res = env.step(agent.act(state, greedy));
    ret += res.reward;
    state = res.state;
    states.push(state);
    if (res.terminated || res.truncated) return { states, ret, terminated: res.terminated };
  }
}

/** What every training loop offers the page, for one agent or for a team. */
export abstract class TrainLoop {
  /** Return of every finished episode (learning) or greedy return per step (planning). */
  returns = new Curve();
  lengths = new Curve();
  totalSteps = 0;
  readonly planning: boolean = false;
  /** One step takes long enough to look at the clock after each: a sweep, or a tree search. */
  protected slow = false;
  converged = false;
  /** Largest change in V of the last planning step. */
  delta = Infinity;
  /** Called whenever an episode (or a planning step) ends. */
  onEpisode: (() => void) | null = null;

  /** One unit of work. Returns true when an episode (or a planning step) ended. */
  abstract step(): boolean;

  /** Nothing left to learn: only planning ever gets there. */
  get done(): boolean {
    return false;
  }

  get count(): number {
    return this.returns.length;
  }

  /** Steps until `episodes` more episodes have finished (or planning steps for a planner). */
  runEpisodes(episodes: number, maxSteps = 1e6): void {
    let ended = 0;
    for (let i = 0; i < maxSteps && ended < episodes && !this.done; i++) if (this.step()) ended++;
  }

  /** As many steps as fit in `ms` milliseconds; how many episodes ended. */
  runFor(ms: number, maxEpisodes = Infinity): number {
    const end = performance.now() + ms;
    let ended = 0;
    let i = 0;
    while (ended < maxEpisodes && !this.done) {
      if (this.step()) ended++;
      // Reading the clock is not free: check it every 8 steps, unless a step is a lot of work by itself.
      if ((this.slow || (++i & 7) === 0) && performance.now() > end) break;
    }
    return ended;
  }
}

export class Trainer extends TrainLoop {
  readonly env: GridEnv;
  readonly agent: Agent;
  /** A second copy of the world, so watching an agent never disturbs its training. */
  readonly evalEnv: GridEnv;
  private evalVersion = 0;
  readonly planning: boolean;

  // ------------------------------------------------------- learning agents
  /** States of the episode in progress. */
  current: number[] = [];
  /** States of the last finished episode. */
  lastEpisode: number[] = [];
  episodeReturn = 0;
  state = 0;
  private inEpisode = false;

  // ------------------------------------------------------- planning agents
  iterations = 0;
  /** Planning stops below this change in V. */
  tol = 1e-6;
  maxIterations = 1000;
  evalEpisodes = 10;
  private evaluatedPolicy: Float64Array[] | null = null;

  constructor(env: GridEnv, agent: Agent, seed?: number) {
    super();
    this.env = env;
    this.agent = agent;
    this.planning = agent instanceof PlanningAgent;
    this.slow = this.planning || agent instanceof MCTS;
    this.evalEnv = env.clone(seed === undefined ? undefined : seed + 7919);
    if (seed !== undefined) env.reset(seed);
  }

  get done(): boolean {
    return this.planning && (this.converged || this.iterations >= this.maxIterations);
  }

  get count(): number {
    return this.planning ? this.iterations : this.returns.length;
  }

  step(): boolean {
    return this.planning ? this.planStep() : this.envStep();
  }

  private envStep(): boolean {
    const { env, agent } = this;
    if (!this.inEpisode) {
      this.state = env.reset();
      agent.beginEpisode(this.state);
      this.current = [this.state];
      this.episodeReturn = 0;
      this.inEpisode = true;
    }
    const action = agent.act(this.state);
    const res = env.step(action);
    agent.observe({
      state: this.state,
      action,
      reward: res.reward,
      next: res.state,
      terminated: res.terminated,
      truncated: res.truncated,
    });
    this.state = res.state;
    this.current.push(res.state);
    this.episodeReturn += res.reward;
    this.totalSteps++;
    if (!res.terminated && !res.truncated) return false;

    agent.endEpisode();
    this.returns.push(this.episodeReturn);
    this.lengths.push(this.current.length - 1);
    this.lastEpisode = this.current;
    this.inEpisode = false;
    this.onEpisode?.();
    return true;
  }

  private planStep(): boolean {
    if (this.done) return false;
    const agent = this.agent as PlanningAgent;
    this.delta = agent.planStep();
    this.iterations++;
    this.converged = this.delta < this.tol;
    // Rolling out a policy that has not changed would only re-draw the same
    // estimate with new noise (and Policy Evaluation never changes its policy).
    const pi = agent.policy();
    if (this.evalEpisodes > 0) {
      if (!this.evaluatedPolicy || !samePolicy(pi, this.evaluatedPolicy)) {
        this.evaluatedPolicy = pi.map((row) => row.slice());
        let total = 0;
        for (let i = 0; i < this.evalEpisodes; i++) total += rollout(this.evalEnv, agent).ret;
        this.returns.push(total / this.evalEpisodes);
      } else {
        this.returns.push(this.returns.last ?? 0);
      }
    }
    this.onEpisode?.();
    return true;
  }

  /** A greedy episode in the evaluation copy of the world, for "watch" and crowds. */
  rollout(greedy = true): Rollout {
    if (this.evalVersion !== this.env.version) {
      this.evalEnv.become(this.env); // the world has changed
      this.evalVersion = this.env.version;
    }
    return rollout(this.evalEnv, this.agent, greedy);
  }
}

function samePolicy(a: Float64Array[], b: Float64Array[]): boolean {
  for (let s = 0; s < a.length; s++) for (let i = 0; i < a[s].length; i++) if (a[s][i] !== b[s][i]) return false;
  return true;
}
