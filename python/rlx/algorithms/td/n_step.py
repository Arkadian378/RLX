"""n-step SARSA (Sutton & Barto, Section 7.2).

One-step SARSA looks one reward ahead and then trusts Q. Monte Carlo looks at
every reward until the end and trusts nothing. n-step SARSA sits in between:
the target for the pair visited n steps ago is

    G = R_1 + gamma R_2 + ... + gamma^(n-1) R_n + gamma^n Q(S_n, A_n)

so a reward travels back n states in one update instead of one. With n = 1
this is exactly SARSA; with n larger than the episode it is Monte Carlo.
"""

from __future__ import annotations

from collections import deque
from typing import Any, ClassVar

from rlx.core.agent import TabularAgent, Transition


class NStepSarsa(TabularAgent):
    """``self.buffer`` holds the last (at most n) transitions not yet updated.

    * ``observe`` appends the new step and, once n steps have piled up, updates
      the *oldest* pair with its n-step return and drops it.
    * ``end_episode`` flushes what is left: those pairs see fewer than n
      rewards, because the episode ended before they could.

    Like SARSA it needs the next action for the bootstrap, so ``observe``
    picks it and ``act`` returns it.
    """

    name: ClassVar[str] = "n-step SARSA"
    reference: ClassVar[str] = "S&B 7.2"
    default_params: ClassVar[dict[str, Any]] = {
        "gamma": 0.99,
        "alpha": 0.1,
        "epsilon": 0.1,
        "n": 4,
    }

    def __init__(self, n_states: int, n_actions: int, n: int = 4, **kwargs) -> None:
        super().__init__(n_states, n_actions, **kwargs)
        self.n = int(n)
        if self.n < 1:
            raise ValueError("n must be at least 1.")
        self.buffer: deque[Transition] = deque()
        self.next_action: int | None = None
        self.next_state: int | None = None

    def begin_episode(self, state: int) -> None:
        self.buffer.clear()
        self.next_action = self.next_state = None

    def act(self, state: int, greedy: bool = False) -> int:
        if not greedy and self.next_action is not None and state == self.next_state:
            action, self.next_action, self.next_state = self.next_action, None, None
            return action
        return super().act(state, greedy)

    def observe(self, transition: Transition) -> None:
        self.buffer.append(transition)
        if not transition.terminated:
            self.next_state = transition.next_state
            self.next_action = super().act(transition.next_state)  # A_{t+1}
        if len(self.buffer) == self.n:
            self._update_oldest()

    def end_episode(self) -> None:
        while self.buffer:
            self._update_oldest()

    def _update_oldest(self) -> None:
        """Update the first pair in the buffer with the rewards after it, then drop it."""
        G, discount = 0.0, 1.0
        for t in self.buffer:
            G += discount * t.reward
            discount *= self.gamma
        last = self.buffer[-1]
        if not last.terminated:
            # Bootstrap from the pair the agent is about to take (S_n, A_n).
            G += discount * self.Q[last.next_state, self.next_action]

        first = self.buffer.popleft()
        s, a = first.state, first.action
        self.Q[s, a] += self.alpha * (G - self.Q[s, a])
