"""Policy Evaluation and Policy Iteration (Sutton & Barto, Sections 4.1 and 4.3).

Both read the model P of the environment, like Value Iteration.

* Policy Evaluation answers "how good is this fixed policy?": it repeats the
  Bellman *expectation* backup until V stops changing.
* Policy Iteration alternates that evaluation with a greedy improvement step,
  and stops when improving no longer changes the policy.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from rlx.algorithms.dp.value_iteration import greedy_policy
from rlx.core.agent import PlanningAgent


class PolicyEvaluation(PlanningAgent):
    """Iterative policy evaluation of ``self.pi`` (uniform random by default).

    One ``plan_step`` is one sweep over every state:

        V(s) <- sum_a pi(a|s) sum_{s', r} p(s', r | s, a) [ r + gamma V(s') ]

    ``q_from_v`` computes the inner sum for every (s, a); weighting it by pi
    and summing over actions gives the new V. The policy is never changed, so
    the arrows shown are those of the random policy being evaluated.
    """

    name: ClassVar[str] = "Policy Evaluation (random policy)"
    reference: ClassVar[str] = "S&B 4.1"
    default_params: ClassVar[dict[str, Any]] = {"gamma": 0.99}

    def plan_step(self) -> float:
        return self.evaluation_sweep()

    def evaluation_sweep(self) -> float:
        """One synchronous expectation backup of V under ``self.pi``; returns max |delta|."""
        new_V = (self.pi * self.q_from_v(self.V)).sum(axis=1)
        delta = float(np.max(np.abs(new_V - self.V)))
        self.V = new_V
        return delta


class PolicyIteration(PolicyEvaluation):
    """Policy Iteration: evaluate the current policy fully, then make it greedy.

    One ``plan_step`` is one evaluate + improve cycle:

    1. Evaluation: sweep until V changes by less than ``eval_tol``.
    2. Improvement: ``pi <- greedy(q_from_v(V))``. By the policy improvement
       theorem the new policy is at least as good everywhere.
    3. Return how much V moved during this cycle, or 0 when the policy is
       stable, which tells the training loop to stop.

    Starting each evaluation from the previous V (not from zero) makes later
    cycles short, because the values change little between similar policies.

    Ties: when two actions are equally good, the greedy policy can flip between
    them forever (S&B Exercise 4.4). If evaluation barely moved V, the new
    policy is no better than the last one, so that also counts as converged.
    """

    name: ClassVar[str] = "Policy Iteration"
    reference: ClassVar[str] = "S&B 4.3"
    unit: ClassVar[str] = "iteration"  # one evaluate + improve cycle, many sweeps
    default_params: ClassVar[dict[str, Any]] = {"gamma": 0.99, "eval_tol": 1e-6}

    def __init__(self, env, gamma: float = 0.99, eval_tol: float = 1e-6, seed: int | None = None):
        super().__init__(env, gamma=gamma, seed=seed)
        self.eval_tol = eval_tol

    def plan_step(self) -> float:
        V_before = self.V.copy()
        while self.evaluation_sweep() >= self.eval_tol:
            pass
        moved = float(np.max(np.abs(self.V - V_before)))

        new_pi = greedy_policy(self.q_from_v(self.V))
        stable = np.array_equal(new_pi, self.pi)
        self.pi = new_pi
        return 0.0 if stable or moved < self.eval_tol else moved
