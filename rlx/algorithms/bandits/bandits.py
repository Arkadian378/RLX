"""k-armed bandits (Sutton & Barto, Chapter 2).

Bandits have a single state, so they get their own tiny interface instead of
``Env``/``Agent``. There is nothing to plan ahead: the whole problem is
*exploration*, finding out which arm pays most while still earning on the way.
The three agents explore in three different ways:

* epsilon-greedy explores blindly, a random arm with probability epsilon;
* UCB explores where it is least sure, adding a bonus to rarely pulled arms;
* the gradient bandit learns preferences and samples from their softmax.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BanditTestbed:
    """The 10-armed testbed of S&B 2.3: q*(a) ~ N(0, 1), R ~ N(q*(a), 1)."""

    def __init__(self, k: int = 10, seed: int | None = None) -> None:
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.q_star = self.rng.normal(0.0, 1.0, size=k)

    @property
    def optimal_action(self) -> int:
        return int(np.argmax(self.q_star))

    def pull(self, action: int) -> float:
        return float(self.rng.normal(self.q_star[action], 1.0))


class BanditAgent(ABC):
    def __init__(self, k: int, seed: int | None = None) -> None:
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros(k)  # action-value estimates
        self.N = np.zeros(k)  # pull counts

    @abstractmethod
    def act(self) -> int: ...

    def argmax(self, x: np.ndarray) -> int:
        """Index of the largest entry, ties broken at random (not always the first)."""
        return int(self.rng.choice(np.flatnonzero(x == x.max())))

    def record(self, action: int, reward: float) -> None:
        """Incremental sample average, S&B eq. 2.3: Q <- Q + (R - Q) / N."""
        self.N[action] += 1
        self.Q[action] += (reward - self.Q[action]) / self.N[action]

    @abstractmethod
    def update(self, action: int, reward: float) -> None: ...


class EpsilonGreedy(BanditAgent):
    """S&B 2.4: exploit the best estimate, but with probability epsilon pull any arm."""

    def __init__(self, k: int, epsilon: float = 0.1, seed: int | None = None) -> None:
        super().__init__(k, seed)
        self.epsilon = epsilon

    def act(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.k))
        return self.argmax(self.Q)

    def update(self, action: int, reward: float) -> None:
        self.record(action, reward)


class UCB(BanditAgent):
    """S&B 2.7: pull argmax_a Q(a) + c sqrt(ln t / N(a)).

    The bonus is large for arms pulled rarely and shrinks as N(a) grows, while
    ln t slowly raises it for arms left alone: no arm is ever given up for good.
    An arm never pulled has an infinite bonus, so each one is tried first.
    """

    def __init__(self, k: int, c: float = 2.0, seed: int | None = None) -> None:
        super().__init__(k, seed)
        self.c = c
        self.t = 0  # pulls so far

    def act(self) -> int:
        untried = np.flatnonzero(self.N == 0)
        if untried.size:
            return int(self.rng.choice(untried))
        t = self.t + 1  # the time step of this pull
        return self.argmax(self.Q + self.c * np.sqrt(np.log(t) / self.N))

    def update(self, action: int, reward: float) -> None:
        self.t += 1
        self.record(action, reward)


class GradientBandit(BanditAgent):
    """S&B 2.8: keep a preference H(a), act with pi = softmax(H).

    After each reward, compare it with the average reward so far (the baseline):

        H(A) += alpha (R - baseline) (1 - pi(A))     for the arm pulled
        H(a) -= alpha (R - baseline) pi(a)           for every other arm

    A better-than-usual reward makes the pulled arm more likely, a worse one
    less likely. Only differences between preferences matter, so adding a
    constant to every reward changes nothing; without the baseline it would.
    """

    def __init__(self, k: int, alpha: float = 0.1, seed: int | None = None) -> None:
        super().__init__(k, seed)
        self.alpha = alpha
        self.H = np.zeros(k)
        self.baseline = 0.0

    def probs(self) -> np.ndarray:
        e = np.exp(self.H - self.H.max())  # shifting by max avoids overflow
        return e / e.sum()

    def act(self) -> int:
        return int(self.rng.choice(self.k, p=self.probs()))

    def update(self, action: int, reward: float) -> None:
        self.record(action, reward)
        t = self.N.sum()
        # The book's baseline is the mean of the rewards *before* this one,
        # with R_1 itself as the first baseline (so the first step changes nothing).
        if t == 1:
            self.baseline = reward
        one_hot = np.zeros(self.k)
        one_hot[action] = 1.0
        self.H += self.alpha * (reward - self.baseline) * (one_hot - self.probs())
        self.baseline += (reward - self.baseline) / t


def run_testbed(
    agent: BanditAgent, bandit: BanditTestbed, steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Play ``steps`` pulls; return the rewards and whether each pull was the best arm."""
    rewards = np.zeros(steps)
    optimal = np.zeros(steps, dtype=bool)
    for t in range(steps):
        a = agent.act()
        r = bandit.pull(a)
        agent.update(a, r)
        rewards[t], optimal[t] = r, a == bandit.optimal_action
    return rewards, optimal
