/**
 * Dynamic Programming (S&B chapter 4): Policy Evaluation, Policy Iteration and
 * Value Iteration. All three read the model P and sweep over every state.
 */
import { PlanningAgent, greedyPolicy } from '../agent';

const maxAbsDiff = (a: Float64Array, b: Float64Array) => {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
};

/**
 * How good is a fixed policy (uniform random)? One step is one sweep of the
 * Bellman expectation backup:
 *
 *     V(s) <- sum_a pi(a|s) sum_{s',r} p(s',r|s,a) [r + gamma V(s')]
 */
export class PolicyEvaluation extends PlanningAgent {
  planStep(): number {
    return this.evaluationSweep();
  }

  /** One synchronous sweep: every new value is computed from the old V. */
  evaluationSweep(): number {
    const Q = this.qFromV(this.V);
    const next = Float64Array.from(Q, (q, s) => q.reduce((sum, v, a) => sum + this.pi[s][a] * v, 0));
    const delta = maxAbsDiff(next, this.V);
    this.before = this.V;
    this.V = next;
    return delta;
  }
}

/**
 * Evaluate the current policy fully, make it greedy, repeat until it stops changing.
 * One step is one evaluate + improve cycle (an "iteration"), made of many sweeps.
 * If evaluation barely moved V, the new policy is no better than the last:
 * that also counts as converged (it avoids flipping between tied policies, S&B Ex. 4.4).
 */
export class PolicyIteration extends PolicyEvaluation {
  /** Sweeps spent in the last evaluation, for the HUD. */
  lastSweeps = 0;

  planStep(): number {
    const before = this.V.slice();
    const tol = this.params.evalTol;
    this.lastSweeps = 0;
    let delta: number;
    do {
      delta = this.evaluationSweep();
      this.lastSweeps++;
    } while (delta >= tol && this.lastSweeps < 100_000);
    const moved = maxAbsDiff(this.V, before);

    const next = greedyPolicy(this.qFromV(this.V));
    const stable = next.every((row, s) => row.every((p, a) => p === this.pi[s][a]));
    this.pi = next;
    return stable || moved < tol ? 0 : moved;
  }
}

/**
 * Bellman optimality backup on every state, then the greedy policy of the new values:
 *
 *     V(s) <- max_a sum_{s',r} p(s',r|s,a) [r + gamma V(s')]
 */
export class ValueIteration extends PlanningAgent {
  planStep(): number {
    const Q = this.qFromV(this.V);
    const next = Float64Array.from(Q, (q) => Math.max(...q));
    const delta = maxAbsDiff(next, this.V);
    this.before = this.V;
    this.V = next;
    this.pi = greedyPolicy(Q);
    return delta;
  }
}
