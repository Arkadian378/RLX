"""One-step TD control: SARSA, Q-learning, Expected SARSA (S&B 6.4-6.6).

All three keep a table Q(s, a) and, after every step, nudge one entry toward a
*target* built from the reward just received plus a guess of what comes next:

    Q(s, a) <- Q(s, a) + alpha * (target - Q(s, a))

They differ only in that guess of the future (the "bootstrap" term):

    SARSA           r + gamma * Q(s', a')                a' = the action really taken next
    Q-learning      r + gamma * max_a Q(s', a)           the best action, taken or not
    Expected SARSA  r + gamma * sum_a pi(a|s') Q(s', a)  the average over the policy

When the episode really ends (``terminated``) there is no future, so the target
is just ``r``. When it is only cut by the step limit (``truncated``) the state
is not special, so we keep bootstrapping as usual.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from rlx.core.agent import TabularAgent, Transition


class QLearning(TabularAgent):
    """Off-policy TD control.

    The agent *behaves* epsilon-greedily but *learns* about the greedy policy:
    the target uses ``max_a Q(s', a)`` whatever the next action turns out to be.
    On CliffWalking this is why it learns the shortest path along the edge,
    even though exploring there makes it fall in now and then.
    """

    name: ClassVar[str] = "Q-learning"
    reference: ClassVar[str] = "S&B 6.5"

    def observe(self, transition: Transition) -> None:
        s, a, r, s2 = transition.state, transition.action, transition.reward, transition.next_state
        self.update(s, a, r, s2, transition.terminated)

    def update(self, s: int, a: int, r: float, s2: int, terminated: bool) -> None:
        """One Q-learning backup. Dyna-Q reuses it for its simulated steps."""
        future = 0.0 if terminated else self.Q[s2].max()
        target = r + self.gamma * future
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


class Sarsa(TabularAgent):
    """On-policy TD control: learns the value of the epsilon-greedy policy itself.

    The target needs A_{t+1}, the action the agent will actually take in s'.
    The training loop only asks for it *after* ``observe``, so ``observe``
    chooses it now, remembers it, and ``act`` hands back that same action on
    the next call. The update and the behaviour therefore agree, which is the
    whole point of SARSA (State, Action, Reward, State, Action).
    """

    name: ClassVar[str] = "SARSA"
    reference: ClassVar[str] = "S&B 6.4"

    def __init__(self, n_states: int, n_actions: int, **kwargs) -> None:
        super().__init__(n_states, n_actions, **kwargs)
        self.next_action: int | None = None
        self.next_state: int | None = None

    def begin_episode(self, state: int) -> None:
        # An action picked at the end of the previous episode belongs to it.
        self.next_action = self.next_state = None

    def act(self, state: int, greedy: bool = False) -> int:
        if not greedy and self.next_action is not None and state == self.next_state:
            action, self.next_action, self.next_state = self.next_action, None, None
            return action
        return super().act(state, greedy)

    def observe(self, transition: Transition) -> None:
        s, a, r, s2 = transition.state, transition.action, transition.reward, transition.next_state
        if transition.terminated:
            target = r
        else:
            a2 = super().act(s2)  # A_{t+1}, chosen with the same epsilon-greedy rule
            self.next_action, self.next_state = a2, s2
            target = r + self.gamma * self.Q[s2, a2]
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


class ExpectedSarsa(TabularAgent):
    """Like SARSA, but averages over the next action instead of sampling it.

    Taking the expectation removes the randomness of A_{t+1} from the target,
    so the updates are less noisy and a larger alpha is safe (S&B Figure 6.3).
    """

    name: ClassVar[str] = "Expected SARSA"
    reference: ClassVar[str] = "S&B 6.6"

    def observe(self, transition: Transition) -> None:
        s, a, r, s2 = transition.state, transition.action, transition.reward, transition.next_state
        future = 0.0 if transition.terminated else float(self.action_probs(s2) @ self.Q[s2])
        target = r + self.gamma * future
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def action_probs(self, state: int) -> np.ndarray:
        """pi(.|s) of the epsilon-greedy policy, ties split as ``act`` splits them."""
        q = self.Q[state]
        best = q == q.max()
        probs = np.full(self.n_actions, self.epsilon / self.n_actions)
        probs[best] += (1.0 - self.epsilon) / best.sum()
        return probs
