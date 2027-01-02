/**
 * Learning about one policy while another one plays (S&B 5.5-5.7).
 *
 * The returns of the behaviour b say nothing directly about the target pi: some
 * episodes are more likely under one than under the other. The importance
 * sampling ratio puts that right:
 *
 *     rho = product over the steps of  pi(A|S) / b(A|S)
 *
 *     ordinary   V = sum(rho * G) / n            right on average, but its variance can be infinite
 *     weighted   V = sum(rho * G) / sum(rho)     a little wrong at first, far steadier
 *
 * `OffPolicyMC` is the control method built on the weighted one.
 */
import { epsilonGreedy, TabularAgent, type Params, type Transition } from '../agent';
import { Rng } from '../random';

/**
 * Off-policy Monte Carlo control (S&B 5.7). The behaviour explores, epsilon-greedy;
 * the target is the greedy policy. Each episode is walked backwards with the weight W
 * of what followed, and the walk stops at the first action the target would not take:
 * there the ratio becomes 0. So it learns only from the tails of the episodes.
 */
export class OffPolicyMC extends TabularAgent {
  /** C(s, a): the sum of the weights given to each pair so far. */
  readonly C: Float64Array[];
  private episode: { state: number; action: number; reward: number; b: number }[] = [];
  /** Updates made by the last episode, out of its steps. */
  used = { updates: 0, steps: 0 };

  constructor(nStates: number, nActions: number, params: Params, seed?: number) {
    super(nStates, nActions, params, seed);
    this.C = Array.from({ length: nStates }, () => new Float64Array(nActions));
  }

  beginEpisode(): void {
    this.episode = [];
  }

  observe({ state, action, reward }: Transition): void {
    // How likely the behaviour was to do this, now: Q will have changed by the end.
    const b = epsilonGreedy(this.Q[state], this.epsilon)[action];
    this.episode.push({ state, action, reward, b });
  }

  endEpisode(): void {
    let G = 0;
    let W = 1;
    this.used = { updates: 0, steps: this.episode.length };
    for (let t = this.episode.length - 1; t >= 0; t--) {
      const { state: s, action: a, reward: r, b } = this.episode[t];
      G = this.gamma * G + r;
      this.C[s][a] += W;
      const step = W / this.C[s][a];
      this.note(s, a, null, { target: G, alpha: step, weight: W, to: this.Q[s][a] + step * (G - this.Q[s][a]) }, this.rewardsFrom(t));
      this.Q[s][a] += step * (G - this.Q[s][a]);
      this.used.updates++;
      if (a !== this.target(s)) break; // pi would not do this: the ratio is 0 from here back
      W /= b;
    }
  }

  /** The action of the target policy: the best one, the first of them when they are tied. */
  target(s: number): number {
    return this.Q[s].indexOf(Math.max(...this.Q[s]));
  }

  private rewardsFrom(t: number): number[] {
    return this.explain ? this.episode.slice(t).map((e) => e.reward) : [];
  }
}

// ------------------------------------------------------------ prediction: one number to guess

/** An episode of the behaviour: what it paid, and how much it counts for the target. */
export interface Sampled {
  G: number;
  rho: number;
  steps: number;
}

export interface OffPolicyProblem {
  id: 'loop' | 'blackjack';
  label: string;
  description: string;
  /** What the slider of the behaviour is the probability of. */
  action: string;
  /** Where the slider starts: the behaviour of the book. */
  b: number;
  truth: number;
  sample: (rng: Rng, b: number) => Sampled;
}

/**
 * S&B Example 5.5: one state. Right ends with 0. Left comes back 9 times in 10, and
 * otherwise ends with +1. The target always goes left, so the value is 1.
 */
function loop(rng: Rng, b: number): Sampled {
  let rho = 1;
  for (let steps = 1; ; steps++) {
    if (rng.random() >= b) return { G: 0, rho: 0, steps };
    rho /= b;
    if (rng.random() < 0.1) return { G: 1, rho, steps };
  }
}

/** An infinite deck: ten, jack, queen and king are all worth 10, an ace is 1 here. */
const card = (rng: Rng) => Math.min(10, 1 + rng.int(13));

/**
 * S&B Example 5.4: blackjack from one state. The dealer shows a two, the player has
 * 13 with a usable ace. The target sticks only on 20 and 21.
 */
function blackjack(rng: Rng, b: number): Sampled {
  let player = 13;
  let usable = true;
  let rho = 1;
  let steps = 0;
  for (;;) {
    steps++;
    const hit = rng.random() < b;
    rho *= hit === player < 20 ? 1 / (hit ? b : 1 - b) : 0;
    if (!hit) break;
    player += card(rng);
    if (player > 21 && usable) {
      player -= 10;
      usable = false;
    }
    if (player > 21) return { G: -1, rho, steps };
  }
  let dealer = 2;
  let ace = false;
  while (dealer < 17) {
    const c = card(rng);
    dealer += c;
    if (c === 1 && dealer + 10 <= 21) {
      dealer += 10;
      ace = true;
    }
    if (dealer > 21 && ace) {
      dealer -= 10;
      ace = false;
    }
  }
  return { G: dealer > 21 || player > dealer ? 1 : player === dealer ? 0 : -1, rho, steps };
}

export const PROBLEMS: OffPolicyProblem[] = [
  {
    id: 'loop',
    label: 'The loop',
    description: 'Sutton & Barto Example 5.5. One state: right ends with nothing, left comes back 9 times in 10 and otherwise pays 1. The target always goes left.',
    action: 'left',
    b: 0.5,
    truth: 1,
    sample: loop,
  },
  {
    id: 'blackjack',
    label: 'Blackjack',
    description: 'Sutton & Barto Example 5.4. The dealer shows a two, you hold an ace and a two. The target takes cards up to 19.',
    action: 'hit',
    b: 0.5,
    truth: -0.27726,
    sample: blackjack,
  },
];

/** The two estimates, built from the same episodes. */
export class ImportanceSampler {
  n = 0;
  last: Sampled | null = null;
  private weighted_ = 0;
  private weights = 0;

  constructor(
    readonly problem: OffPolicyProblem,
    public b: number,
    readonly rng: Rng,
  ) {}

  episode(): Sampled {
    const e = this.problem.sample(this.rng, this.b);
    this.n++;
    this.weighted_ += e.rho * e.G;
    this.weights += e.rho;
    return (this.last = e);
  }

  get ordinary(): number {
    return this.n ? this.weighted_ / this.n : 0;
  }
  get weighted(): number {
    return this.weights ? this.weighted_ / this.weights : 0;
  }
}

/** The mean absolute error of both after each episode, over many runs. */
export function samplingError(problem: OffPolicyProblem, b: number, episodes: number, runs: number): { ordinary: number[]; weighted: number[] } {
  const ordinary = new Array<number>(episodes).fill(0);
  const weighted = new Array<number>(episodes).fill(0);
  for (let run = 0; run < runs; run++) {
    const s = new ImportanceSampler(problem, b, new Rng(1000 + run));
    for (let e = 0; e < episodes; e++) {
      s.episode();
      ordinary[e] += Math.abs(s.ordinary - problem.truth) / runs;
      weighted[e] += Math.abs(s.weighted - problem.truth) / runs;
    }
  }
  return { ordinary, weighted };
}
