"""Run the algorithms and record what happens. No drawing here."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rlx.algorithms import make_agent
from rlx.envs import FrozenLake, GridEnv, make_custom_env
from rlx.training import Callback, EpisodeLog, IterationLog, Run, run_episode, train

MAZE_LAYOUT = [
    "S..#.......#....",
    ".#.#.###.#.#.##.",
    ".#...#.H.#.#..#.",
    ".###.#.#.#.##.#.",
    "...#...#...H..#.",
    ".#.###.#.###.##.",
    ".#.....#.......G",
]

Path = tuple[int, ...]  # the states visited in one episode


@dataclass
class MazeRun:
    env: GridEnv
    values: list[np.ndarray]  # V after each sweep; values[0] is the starting point
    policies: list[np.ndarray]
    episodes: list[EpisodeLog]

    @property
    def sweeps(self) -> int:
        return len(self.values) - 1


@dataclass
class CompareRun:
    env: GridEnv
    random: list[Path]
    learned: list[Path]


@dataclass
class _Snapshots(Callback):
    """Keeps V and the policy as they were after every sweep."""

    values: list[np.ndarray] = field(default_factory=list)
    policies: list[np.ndarray] = field(default_factory=list)

    def on_train_begin(self, run: Run) -> None:
        self._record(run)

    def on_iteration_end(self, run: Run, log: IterationLog) -> None:
        self._record(run)

    def _record(self, run: Run) -> None:
        self.values.append(run.agent.values().copy())
        self.policies.append(run.agent.policy().copy())


def run_maze(n_episodes: int = 2) -> MazeRun:
    """Value iteration on the maze, then ``n_episodes`` following its policy."""
    env = make_custom_env(MAZE_LAYOUT, step=0.0, goal=1.0, hole=-1.0, slip=0.1, seed=3)
    agent = make_agent("value_iteration", env, gamma=0.95, seed=3)
    snapshots = _Snapshots()
    train(env, agent, callbacks=[snapshots], tol=1e-4)
    episodes = [run_episode(env, agent, learn=False) for _ in range(n_episodes)]
    return MazeRun(env, snapshots.values, snapshots.policies, episodes)


def run_compare(n_agents: int = 100) -> CompareRun:
    """The same ``n_agents`` seeded episodes on FrozenLake 8x8, at random and with the policy."""
    env = FrozenLake(size=8, max_steps=200)
    agent = make_agent("value_iteration", env, gamma=0.999, seed=0)
    train(env, agent, max_iterations=10_000, tol=1e-8)
    seeds = [1000 + k for k in range(n_agents)]
    learned = [run_episode(env, agent, learn=False, seed=s).states for s in seeds]

    rng = np.random.default_rng(0)
    random = [_random_episode(env, rng, s) for s in seeds]
    return CompareRun(env, random, learned)


def _random_episode(env: GridEnv, rng: np.random.Generator, seed: int) -> Path:
    states = [env.reset(seed=seed)]
    while True:
        step = env.step(int(rng.integers(env.n_actions)))
        states.append(step.state)
        if step.done:
            return tuple(states)


def count_outcomes(env: GridEnv, paths: list[Path], step: int) -> tuple[int, int]:
    """How many have (reached the goal, fallen in a hole) once ``step`` moves are made."""
    tiles = [env.tile(p[-1]) for p in paths if len(p) - 1 <= step]
    return tiles.count("G"), tiles.count("H")
