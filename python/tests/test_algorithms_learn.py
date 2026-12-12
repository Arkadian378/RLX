"""Checks that every algorithm learns, and learns what the book says it should.

Three kinds of test:

* hand-worked examples, where the expected Q values are computed on paper;
* exact equivalences between algorithms (n-step SARSA with n = 1 *is* SARSA);
* results reproduced from Sutton & Barto (CliffWalking, Example 6.6; the
  10-armed testbed, Chapter 2).

Every run is seeded, so the tests are deterministic.
"""

import numpy as np
import pytest

from rlx.algorithms import ALGORITHMS, make_agent
from rlx.algorithms.bandits.bandits import (
    UCB,
    BanditTestbed,
    EpsilonGreedy,
    GradientBandit,
    run_testbed,
)
from rlx.algorithms.mc.mc_control import MonteCarloControl
from rlx.algorithms.td.n_step import NStepSarsa
from rlx.algorithms.td.td_control import ExpectedSarsa, QLearning, Sarsa
from rlx.core.agent import Transition
from rlx.envs import CliffWalking, GridWorld, make_custom_env
from rlx.training import History, evaluate, train

ONLINE = [k for k, cls in ALGORITHMS.items() if cls.kind == "online" and k != "random"]


def test_every_registered_algorithm_is_implemented():
    assert all(cls.implemented for cls in ALGORITHMS.values())


# ----------------------------------------------------------- learning at all
@pytest.mark.parametrize("algo_id", ONLINE)
def test_online_algorithm_finds_the_shortest_path(algo_id):
    env = GridWorld(seed=0)
    agent = make_agent(algo_id, env, seed=0, gamma=0.95)
    train(env, agent, n_episodes=500, seed=0)
    assert evaluate(env, agent, n_episodes=1) == 3  # 8 steps: 10 - 7


# ------------------------------------------------------ hand-worked examples
def _feed(agent, steps, terminated=True):
    """Play a fixed episode into ``agent``: steps are (s, a, r, s')."""
    agent.begin_episode(steps[0][0])
    for i, (s, a, r, s2) in enumerate(steps):
        last = i == len(steps) - 1
        agent.observe(Transition(s, a, r, s2, terminated=last and terminated))
    agent.end_episode()


def test_monte_carlo_updates_first_visits_only():
    # Returns with gamma = 0.5, walking back: G_2 = 4, G_1 = 2 + 2 = 4, G_0 = 1 + 2 = 3.
    agent = MonteCarloControl(3, 2, gamma=0.5, alpha=0.5, seed=0)
    _feed(agent, [(0, 0, 1.0, 1), (1, 0, 2.0, 0), (0, 0, 4.0, 2)])
    # (0, 0) is visited at t=0 and t=2: only G_0 = 3 counts. Every-visit would give 2.5.
    assert agent.Q[0, 0] == pytest.approx(0.5 * 3)
    assert agent.Q[1, 0] == pytest.approx(0.5 * 4)


def test_n_step_sarsa_by_hand():
    agent = NStepSarsa(3, 2, n=2, gamma=0.5, alpha=1.0, seed=0)
    _feed(agent, [(0, 0, 1.0, 1), (1, 0, 2.0, 2), (2, 0, 4.0, 2)])
    assert agent.Q[0, 0] == pytest.approx(1 + 0.5 * 2)  # bootstraps on Q(2, .) = 0
    assert agent.Q[1, 0] == pytest.approx(2 + 0.5 * 4)  # episode ended: no bootstrap
    assert agent.Q[2, 0] == pytest.approx(4)


@pytest.mark.parametrize("cls", [Sarsa, QLearning, ExpectedSarsa])
def test_td_bootstraps_unless_terminated(cls):
    for terminated, expected in [(True, 1.0), (False, 1.0 + 0.5 * 10)]:
        agent = cls(2, 2, gamma=0.5, alpha=1.0, epsilon=0.0, seed=0)
        agent.Q[1] = 10.0
        agent.begin_episode(0)
        # ``truncated`` means the step limit, not the end of the world: keep bootstrapping.
        agent.observe(Transition(0, 0, 1.0, 1, terminated=terminated, truncated=not terminated))
        assert agent.Q[0, 0] == pytest.approx(expected)


def test_sarsa_takes_the_action_it_learned_from():
    agent = Sarsa(2, 4, epsilon=1.0, seed=0)  # fully random, so a mismatch would show
    agent.begin_episode(0)
    for _ in range(50):
        agent.observe(Transition(0, 0, 0.0, 1, terminated=False))
        planned = agent.next_action
        assert agent.act(1) == planned


# ----------------------------------------------------- exact equivalences
def _train_q(algo_id, episodes=200, **params):
    env = CliffWalking(seed=0)
    agent = make_agent(algo_id, env, seed=0, **params)
    train(env, agent, n_episodes=episodes, seed=0)
    return agent.Q


def test_one_step_n_step_sarsa_is_sarsa():
    assert np.array_equal(_train_q("n_step_sarsa", n=1), _train_q("sarsa"))


def test_greedy_expected_sarsa_is_q_learning():
    # With epsilon = 0 the expectation over pi is the max.
    assert np.array_equal(
        _train_q("expected_sarsa", epsilon=0.0), _train_q("q_learning", epsilon=0.0)
    )


def test_dyna_q_without_planning_is_q_learning():
    assert np.array_equal(_train_q("dyna_q", planning_steps=0, gamma=0.99), _train_q("q_learning"))


# --------------------------------------------------- results from the book
def test_cliff_walking_sarsa_is_safe_q_learning_is_optimal():
    """S&B Example 6.6: Q-learning learns the edge path but falls off while exploring."""
    results = {}
    for algo_id in ("sarsa", "q_learning"):
        env = CliffWalking(seed=0)
        agent = make_agent(algo_id, env, seed=0, alpha=0.5)
        history = History()
        train(env, agent, n_episodes=500, callbacks=[history], seed=0)
        online = np.mean([e.ret for e in history.episodes[-100:]])
        results[algo_id] = (evaluate(env, agent, n_episodes=1), online)

    (sarsa_greedy, sarsa_online), (q_greedy, q_online) = results["sarsa"], results["q_learning"]
    assert q_greedy == -13  # the shortest path, right along the cliff
    assert -100 < sarsa_greedy < -13  # a longer path, away from the edge
    assert sarsa_online > q_online  # ...which pays off while still exploring


def test_dyna_q_planning_speeds_up_learning():
    """S&B Figure 8.2: with planning, a maze is solved in far fewer real steps."""
    maze = [
        ".......#G",
        "..#....#.",
        "S.#....#.",
        "..#......",
        ".....#...",
        ".........",
    ]
    steps = {}
    for planning_steps in (0, 20):
        env = make_custom_env(maze, step=0.0, goal=1.0, max_steps=2000, seed=0)
        agent = make_agent("dyna_q", env, seed=0, planning_steps=planning_steps)
        history = History()
        train(env, agent, n_episodes=10, callbacks=[history], seed=0)
        steps[planning_steps] = sum(e.length for e in history.episodes[1:])
    assert steps[20] < steps[0] / 3


def test_policy_evaluation_matches_linear_solve():
    env = GridWorld()
    gamma = 0.9
    agent = make_agent("policy_evaluation", env, gamma=gamma)
    train(env, agent, max_iterations=10_000, tol=1e-10)

    # Solve V = R_pi + gamma * P_pi V exactly, where P_pi only keeps
    # transitions that don't end the episode (terminal successors are worth 0).
    pi = agent.policy()
    P_pi = np.zeros((env.n_states, env.n_states))
    R_pi = np.zeros(env.n_states)
    for s in range(env.n_states):
        for a in range(env.n_actions):
            for p, s2, r, done in env.P[s][a]:
                R_pi[s] += pi[s, a] * p * r
                if not done:
                    P_pi[s, s2] += pi[s, a] * p
    V = np.linalg.solve(np.eye(env.n_states) - gamma * P_pi, R_pi)
    assert np.allclose(agent.V, V, atol=1e-6)


@pytest.mark.parametrize("env_id", ["gridworld", "frozenlake8", "cliffwalking"])
def test_policy_iteration_matches_value_iteration(env_id):
    from rlx.envs import make_env

    env = make_env(env_id)
    pi_agent = make_agent("policy_iteration", env, gamma=0.9, eval_tol=1e-10)
    run = train(env, pi_agent, max_iterations=100, tol=1e-12)
    vi_agent = make_agent("value_iteration", env, gamma=0.9)
    train(env, vi_agent, max_iterations=10_000, tol=1e-12)
    assert run.iterations_done < 10  # a handful of improvements, not hundreds of sweeps
    assert np.allclose(pi_agent.V, vi_agent.V, atol=1e-6)


def _testbed(make_agent_fn, runs=50, steps=1000):
    """Average reward and %-optimal over ``runs`` testbeds, second half of each run."""
    reward = optimal = 0.0
    for i in range(runs):
        r, o = run_testbed(make_agent_fn(i), BanditTestbed(seed=1000 + i), steps)
        reward += r[steps // 2 :].mean() / runs
        optimal += o[steps // 2 :].mean() / runs
    return reward, optimal


def test_bandits_reproduce_chapter_2():
    greedy = _testbed(lambda i: EpsilonGreedy(10, epsilon=0.0, seed=i))
    eps = _testbed(lambda i: EpsilonGreedy(10, epsilon=0.1, seed=i))
    ucb = _testbed(lambda i: UCB(10, c=2.0, seed=i))
    grad = _testbed(lambda i: GradientBandit(10, alpha=0.1, seed=i))

    # Figure 2.2: pure greedy locks onto a bad arm; exploring finds the best one.
    assert eps[0] > greedy[0] + 0.2
    assert eps[1] > 0.65 > greedy[1]
    # Figure 2.4: UCB explores more cleverly than epsilon-greedy.
    assert ucb[0] > eps[0]
    # The gradient bandit also settles on the best arm most of the time.
    assert grad[1] > 0.75


def test_ucb_tries_every_arm_first():
    agent = UCB(10, seed=0)
    pulled = []
    for _ in range(10):
        a = agent.act()
        agent.update(a, 0.0)
        pulled.append(a)
    assert sorted(pulled) == list(range(10))


def test_gradient_bandit_probabilities_sum_to_one():
    agent = GradientBandit(5, seed=0)
    for _ in range(100):
        a = agent.act()
        agent.update(a, float(a))  # arm 4 pays most
    assert agent.probs().sum() == pytest.approx(1.0)
    assert agent.probs().argmax() == 4
