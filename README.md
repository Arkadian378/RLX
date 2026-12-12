# RLX

**Reinforcement Learning, Deep RL and Multi-Agent RL algorithms, implemented from scratch**, plus a live web dashboard to watch them learn.

![tests](https://github.com/Arkadian378/RLX/actions/workflows/tests.yml/badge.svg)

![RLX dashboard: Value Iteration on GridWorld](docs/dashboard.png)

RLX has two goals:

1. **Clean reference implementations.** Every algorithm is written from first principles with NumPy, behind small, typed interfaces, and covered by tests.
2. **An educational playground.** Pick an environment and an algorithm, watch values and policy evolve live, replay the greedy agent, play the environment yourself, or draw your own grid world.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
python -m rlx.dashboard            # open http://127.0.0.1:8000
```

From Python:

```python
from rlx.algorithms import make_agent
from rlx.envs import CliffWalking
from rlx.training import History, evaluate, train

env = CliffWalking(seed=0)
agent = make_agent("value_iteration", env, gamma=1.0)
train(env, agent, callbacks=[History()])
print(evaluate(env, agent, n_episodes=1))   # -13.0, the optimal path along the cliff
```

## The dashboard

Colours show the values: **violet to cyan** from the worst to the best, with **magenta** for negative values when a grid has both signs. Values fade from one sweep to the next, and *Watch greedy* slides the agent along its policy. Yellow is the agent and the goal, magenta rings are holes, hatched cells are the cliff. The animations switch off if your system asks for reduced motion.

Tick **compare side by side with** to put two algorithms on the same grid, or the same one with different parameters. *Train* and *Watch greedy* then run both, the two learning curves share their vertical scale, and *Send 100 agents* releases a crowd on each side and counts who reaches the goal and who falls in.

![Random moves against the policy learned by Value Iteration on FrozenLake 8x8](docs/compare.png)

## Videos

The same look, as 1280×720 MP4s of real runs. They need [ffmpeg](https://ffmpeg.org/download.html) on the `PATH` and Pillow, which comes with the `viz` extra (already part of `dev`):

```bash
pip install -e ".[viz]"
python -m rlx.viz maze --out maze.mp4      # value iteration fills a maze, then the agent crosses it twice
python -m rlx.viz compare --out lake.mp4   # FrozenLake 8x8: 100 random agents vs 100 following the learned policy
```

The maze converges in 46 sweeps. On the lake the learned policy brings 88 agents out of 100 to the goal and none into a hole (the other 12 run out of their 200 steps); moving at random, all 100 fall in.

## What's inside

| Area | Contents |
|---|---|
| `rlx/core` | `Env` / `DiscreteEnv` (with full model `P[s][a] = [(p, s', r, done)]`), `Agent`, `TabularAgent`, `PlanningAgent` |
| `rlx/envs` | `GridEnv` built from a text layout; GridWorld, FrozenLake 4x4 / 8x8, CliffWalking |
| `rlx/algorithms` | registry + one module per family (bandits, DP, MC, TD, n-step, planning) |
| `rlx/training` | `train` loop for online and planning agents, callbacks (`History`, `PrintLogger`, `EarlyStopping`, ...) |
| `rlx/dashboard` | FastAPI + WebSocket server, dependency-free canvas front-end |
| `rlx/viz` | neon videos of real runs, drawn with Pillow and encoded with ffmpeg |

## Roadmap

Tabular methods follow Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.).

- [x] k-armed bandits: ε-greedy, UCB, gradient bandit (ch. 2)
- [x] Policy Evaluation, Policy Iteration (4.1, 4.3)
- [x] Value Iteration (4.4)
- [x] Monte Carlo control (5.4)
- [x] SARSA, Q-learning, Expected SARSA (6.4–6.6)
- [x] n-step SARSA (7.2)
- [x] Dyna-Q (8.2)
- [ ] Deep RL: DQN, REINFORCE, A2C, PPO
- [ ] MARL: independent learners, centralised critics, value decomposition

`tests/test_algorithms_learn.py` checks each method three ways: against small episodes worked out by hand, against the methods it should reduce to (n-step SARSA with n = 1 is SARSA, Expected SARSA with ε = 0 is Q-learning, Dyna-Q without planning is Q-learning), and against results from the book: on CliffWalking Q-learning learns the edge path (−13) while SARSA keeps away from it and earns more while exploring (Example 6.6), planning makes Dyna-Q solve a maze in far fewer real steps (Figure 8.2), and on the 10-armed testbed exploring beats greedy and UCB beats ε-greedy (Figures 2.2 and 2.4).

## License

MIT
