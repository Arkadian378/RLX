# rlx (Python)

The reference implementations behind the RLX site: tabular reinforcement learning written from first principles with NumPy, behind small typed interfaces, and covered by tests. The site runs a TypeScript port of the same code in the browser; `scripts/export_reference.py` writes the values the port is checked against.

## Quick start

From this folder:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

```python
from rlx.algorithms import make_agent
from rlx.envs import CliffWalking
from rlx.training import History, evaluate, train

env = CliffWalking(seed=0)
agent = make_agent("value_iteration", env, gamma=1.0)
train(env, agent, callbacks=[History()])
print(evaluate(env, agent, n_episodes=1))   # -13.0, the optimal path along the cliff
```

## What's inside

| Area | Contents |
|---|---|
| `rlx/core` | `Env` / `DiscreteEnv` (with full model `P[s][a] = [(p, s', r, done)]`), `Agent`, `TabularAgent`, `PlanningAgent` |
| `rlx/envs` | `GridEnv` built from a text layout; GridWorld, FrozenLake 4x4 / 8x8, CliffWalking |
| `rlx/algorithms` | registry + one module per family (bandits, DP, MC, TD, n-step, planning) |
| `rlx/training` | `train` loop for online and planning agents, callbacks (`History`, `PrintLogger`, `EarlyStopping`, ...) |
| `rlx/viz` | neon videos of real runs, drawn with Pillow and encoded with ffmpeg |

## How the algorithms are tested

`tests/test_algorithms_learn.py` checks each method three ways:

- against small episodes worked out by hand;
- against the methods it should reduce to: n-step SARSA with n = 1 is SARSA, Expected SARSA with ε = 0 is Q-learning, Dyna-Q without planning is Q-learning;
- against results from the book:
  - on CliffWalking, Q-learning learns the edge path (−13), while SARSA keeps away from it and earns more while exploring (Example 6.6);
  - planning makes Dyna-Q solve a maze in far fewer real steps (Figure 8.2);
  - on the 10-armed testbed, exploring beats greedy and UCB beats ε-greedy (Figures 2.2 and 2.4).

## Videos

The videos are 1280×720 MP4s of real runs. They need [ffmpeg](https://ffmpeg.org/download.html) on the `PATH`, plus Pillow, which comes with the `viz` extra (already part of `dev`):

```bash
python -m rlx.viz maze --out maze.mp4      # value iteration fills a maze, then the agent crosses it twice
python -m rlx.viz compare --out lake.mp4   # FrozenLake 8x8: 100 random agents vs 100 following the learned policy
```

## Reference values for the site

```bash
python scripts/export_reference.py ../web/src/rl/__fixtures__/reference.json
```

This writes the transition model and the values that Policy Evaluation, Policy Iteration and Value Iteration reach on every preset world. `npm test` in `../web` checks the TypeScript port against them. Run it again whenever an environment or a DP method changes.
