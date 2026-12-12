"""Write the numbers the TypeScript port must reproduce.

The web app re-implements the environments and algorithms in TypeScript so
they run in the browser. This script records, from the Python reference,
the full transition model of every preset and the exact values found by the
planning algorithms; ``web/src/rl/reference.test.ts`` checks the port against
them.

    python scripts/export_reference.py ../web/src/rl/__fixtures__/reference.json
"""

from __future__ import annotations

import json
import sys

from rlx.algorithms import make_agent
from rlx.envs import ENVS, make_env
from rlx.training import train

GAMMA = 0.9


def solved(env_id: str, algo: str) -> list[float]:
    env = make_env(env_id)
    params = {"gamma": GAMMA} | ({"eval_tol": 1e-12} if algo == "policy_iteration" else {})
    agent = make_agent(algo, env, **params)
    train(env, agent, max_iterations=100_000, tol=1e-12)
    return [round(float(v), 10) for v in agent.V]


def main(path: str) -> None:
    out = {"gamma": GAMMA, "envs": {}}
    for env_id in ENVS:
        env = make_env(env_id)
        out["envs"][env_id] = {
            "layout": env.layout,
            "P": [
                [[[round(p, 12), s2, r, done] for p, s2, r, done in outcomes] for outcomes in row]
                for row in env.P
            ],
            "V": {
                algo: solved(env_id, algo)
                for algo in ("value_iteration", "policy_iteration", "policy_evaluation")
            },
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
        f.write("\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reference.json")
