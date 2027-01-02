/**
 * One-step TD control: SARSA, Q-learning, Expected SARSA (S&B 6.4-6.6) and
 * Double Q-learning (6.7).
 *
 * They all nudge one entry of Q toward a target after every step:
 *
 *     Q(s, a) <- Q(s, a) + alpha * (target - Q(s, a))
 *
 * and differ only in the guess of the future inside the target:
 *
 *     SARSA           r + gamma * Q(s', a')                a' = the action really taken next
 *     Q-learning      r + gamma * max_a Q(s', a)           the best action, taken or not
 *     Expected SARSA  r + gamma * sum_a pi(a|s') Q(s', a)  the average over the policy
 *
 * If the episode really ended (terminated) the future is worth 0. If it was
 * only cut by the step limit (truncated) we keep bootstrapping.
 */
import { TabularAgent, type Params, type Transition } from '../agent';
import { argmaxRandom } from '../random';

export class QLearning extends TabularAgent {
  observe(t: Transition): void {
    this.update(t.state, t.action, t.reward, t.next, t.terminated);
  }

  /** One Q-learning backup. Dyna-Q reuses it for its simulated steps. */
  update(s: number, a: number, r: number, s2: number, terminated: boolean): void {
    const future = terminated ? 0 : Math.max(...this.Q[s2]);
    const target = r + this.gamma * future;
    this.note(s, a, terminated ? null : s2, { reward: r, future, target });
    this.Q[s][a] += this.alpha * (target - this.Q[s][a]);
  }
}

/**
 * On-policy: the target uses A_{t+1}, the action the agent will really take.
 * The trainer asks for that action only after `observe`, so `observe` picks it,
 * remembers it, and the next `act` returns that same action.
 */
export class Sarsa extends TabularAgent {
  private nextAction: number | null = null;
  private nextState: number | null = null;

  beginEpisode(_state: number): void {
    this.nextAction = this.nextState = null;
  }

  act(state: number, greedy = false): number {
    if (!greedy && this.nextAction !== null && state === this.nextState) {
      const a = this.nextAction;
      this.nextAction = this.nextState = null;
      return a;
    }
    return super.act(state, greedy);
  }

  observe(t: Transition): void {
    const { state: s, action: a, reward: r, next: s2 } = t;
    const future = t.terminated ? 0 : this.Q[s2][this.choose(s2)];
    const target = r + this.gamma * future;
    this.note(s, a, t.terminated ? null : s2, { reward: r, future, target });
    this.Q[s][a] += this.alpha * (target - this.Q[s][a]);
  }

  /** Pick A_{t+1}, with the same epsilon-greedy rule, and promise to take it. */
  protected choose(s2: number): number {
    this.nextState = s2;
    return (this.nextAction = super.act(s2));
  }
}

/** Like SARSA, but averages over the next action instead of sampling it: less noisy targets. */
export class ExpectedSarsa extends TabularAgent {
  observe(t: Transition): void {
    const { state: s, action: a, reward: r, next: s2 } = t;
    let future = 0;
    if (!t.terminated) {
      const probs = this.actionProbs(s2);
      for (let b = 0; b < this.nActions; b++) future += probs[b] * this.Q[s2][b];
    }
    const target = r + this.gamma * future;
    this.note(s, a, t.terminated ? null : s2, { reward: r, future, target });
    this.Q[s][a] += this.alpha * (target - this.Q[s][a]);
  }
}

/**
 * The max of noisy estimates is too high on average. Double Q-learning learns two
 * tables from different steps (S&B 6.7): at every step a coin decides which one
 * learns; that one picks the best next action, the other says what it is worth.
 *
 *     Q1(s, a) <- Q1(s, a) + alpha * (r + gamma * Q2(s', argmax_a Q1(s', a)) - Q1(s, a))
 *
 * The agent acts on their mean, which is also what the views show.
 */
export class DoubleQLearning extends TabularAgent {
  readonly tables: [Float64Array[], Float64Array[]];

  constructor(nStates: number, nActions: number, params: Params, seed?: number) {
    super(nStates, nActions, params, seed);
    const zeros = () => Array.from({ length: nStates }, () => new Float64Array(nActions));
    this.tables = [zeros(), zeros()];
  }

  observe({ state: s, action: a, reward: r, next: s2, terminated }: Transition): void {
    const coin = this.rng.int(2);
    const [learner, judge] = [this.tables[coin], this.tables[1 - coin]];
    const best = argmaxRandom(learner[s2], this.rng);
    const future = terminated ? 0 : judge[s2][best];
    const target = r + this.gamma * future;
    this.note(s, a, terminated ? null : s2, { reward: r, future, target, from: learner[s][a], coin });
    learner[s][a] += this.alpha * (target - learner[s][a]);
    this.Q[s][a] = (learner[s][a] + judge[s][a]) / 2;
  }
}
