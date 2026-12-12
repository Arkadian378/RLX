"""On-policy first-visit Monte Carlo control (Sutton & Barto, Section 5.4).

Monte Carlo does not bootstrap: it waits for the episode to end, computes the
return that actually followed each state-action pair, and moves Q(s, a) toward
it. No guess about the future is involved, only what really happened.
"""

from __future__ import annotations

from typing import Any, ClassVar

from rlx.core.agent import TabularAgent, Transition


class MonteCarloControl(TabularAgent):
    """First-visit MC control with an epsilon-greedy (epsilon-soft) policy.

    * ``observe`` only records ``(state, action, reward)``.
    * ``end_episode`` walks the episode *backwards*, so the return can be built
      one step at a time with ``G <- gamma * G + R``, and updates each pair at
      its *first* visit in the episode:

          Q(s, a) <- Q(s, a) + alpha * (G - Q(s, a))

    The book's pseudocode averages all returns seen so far (step size 1/N).
    Here the step size is a constant ``alpha``: the policy keeps improving, so
    old returns describe a worse policy and should be forgotten (S&B 2.5).

    A truncated episode gives a return that stops at the step limit. That is a
    biased sample, but it still ranks a slow path below a fast one.
    """

    name: ClassVar[str] = "Monte Carlo Control"
    reference: ClassVar[str] = "S&B 5.4"
    default_params: ClassVar[dict[str, Any]] = {"gamma": 0.99, "alpha": 0.1, "epsilon": 0.1}

    def __init__(self, n_states: int, n_actions: int, **kwargs) -> None:
        super().__init__(n_states, n_actions, **kwargs)
        self.episode: list[tuple[int, int, float]] = []

    def begin_episode(self, state: int) -> None:
        self.episode = []

    def observe(self, transition: Transition) -> None:
        self.episode.append((transition.state, transition.action, transition.reward))

    def end_episode(self) -> None:
        # Index of the first visit of every pair, so the backward pass knows
        # which occurrence counts.
        first: dict[tuple[int, int], int] = {}
        for t, (s, a, _) in enumerate(self.episode):
            first.setdefault((s, a), t)

        G = 0.0
        for t in reversed(range(len(self.episode))):
            s, a, r = self.episode[t]
            G = self.gamma * G + r
            if first[(s, a)] == t:
                self.Q[s, a] += self.alpha * (G - self.Q[s, a])
        self.episode = []
