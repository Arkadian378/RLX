"""Tabular Dyna-Q (Sutton & Barto, Section 8.2).

Dyna-Q is Q-learning that also *remembers* what the world did and replays it.
Every real step is used twice over:

    (d) direct RL       a normal Q-learning update on the real transition;
    (e) model learning  remember model(s, a) = (r, s', terminated);
    (f) planning        ``planning_steps`` times: pick a pair seen before,
                        ask the model what happens, Q-learning update on that.

The model is learned from experience only: unlike Value Iteration, Dyna-Q
never reads ``env.P``. With ``planning_steps = 0`` it is plain Q-learning.
"""

from __future__ import annotations

from typing import Any, ClassVar

from rlx.algorithms.td.td_control import QLearning
from rlx.core.agent import Transition


class DynaQ(QLearning):
    """Q-learning + a learned model + ``planning_steps`` simulated updates per step.

    The model stores the *last* outcome seen for each (s, a), as in the book,
    which is exact for deterministic worlds such as GridWorld and CliffWalking.
    On a slippery lake it remembers only one of the possible outcomes, so
    planning there is biased by whatever happened most recently.
    """

    name: ClassVar[str] = "Dyna-Q"
    reference: ClassVar[str] = "S&B 8.2"
    default_params: ClassVar[dict[str, Any]] = {
        "gamma": 0.95,
        "alpha": 0.1,
        "epsilon": 0.1,
        "planning_steps": 10,
    }

    def __init__(self, n_states: int, n_actions: int, planning_steps: int = 10, **kwargs) -> None:
        super().__init__(n_states, n_actions, **kwargs)
        self.planning_steps = int(planning_steps)
        self.model: dict[tuple[int, int], tuple[float, int, bool]] = {}

    def observe(self, transition: Transition) -> None:
        s, a, r, s2 = transition.state, transition.action, transition.reward, transition.next_state

        # (d) learn from the real step
        self.update(s, a, r, s2, transition.terminated)

        # (e) remember it
        self.model[(s, a)] = (r, s2, transition.terminated)

        # (f) replay remembered steps chosen at random
        seen = list(self.model)
        for i in self.rng.integers(len(seen), size=self.planning_steps):
            ps, pa = seen[i]
            pr, ps2, pdone = self.model[(ps, pa)]
            self.update(ps, pa, pr, ps2, pdone)
