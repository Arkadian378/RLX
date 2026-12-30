# RLX

**Reinforcement learning, made visible.** A website that teaches reinforcement learning by letting you watch every algorithm learn, in 2D and 3D, and change its parameters while it does. The algorithms behind it are written from scratch and tested. All the explanation are clear to make you help start in this world.

![tests](https://github.com/Arkadian378/RLX/actions/workflows/tests.yml/badge.svg)

| Folder | What it is |
|---|---|
| [`web/`](web) | The site: Next.js + three.js, exported as static pages. The algorithms run in the visitor's browser, in TypeScript. |
| [`python/`](python) | `rlx`, the reference library in NumPy: the same tabular algorithms, tests against the book's results, and video export. |

The TypeScript port is checked against the Python library. Its transition model and the values the DP methods reach must match on every world, to 1e-6. The learning tests are the same in both languages. The deep and multi-agent methods exist only in TypeScript: their tests check the gradients against finite differences, and that every method learns.

## The site

```bash
cd web
npm install
npm run dev        # http://localhost:3000
```

- **Learn** (`/learn`): the path through RL in the order of Sutton & Barto. Each algorithm has a card with:
  - its update rule;
  - an explanation, written in `web/content/algorithms/<id>.md`;
  - a lab running on the page.
- **Lab** (`/lab`): any algorithm, in three kinds of world: grids, teams on a grid, and continuous worlds (Mountain Car, CartPole, Pendulum, Acrobot, a rocket to land). You can:
  - draw your own grid, even while the agent is learning on it;
  - compare two agents side by side;
  - watch the greedy policy, or send many agents at once;
  - play the world yourself, or challenge the agent;
  - go back in time over the whole training;
  - run many seeds, or sweep a parameter, on every core of the computer (on grids);
  - look inside the networks while they learn;
  - share the whole experiment as a link.
- **Every hyperparameter is a slider.** It acts on the next update, so you can change γ, α or ε in the middle of training.

| Command (in `web/`) | |
|---|---|
| `npm run dev` | development server |
| `npm test` | algorithm tests (Node's test runner) |
| `npm run typecheck` / `npm run lint` | TypeScript and ESLint |
| `npm run build` | static export to `web/out/`, ready for any static host |

## The library

```bash
cd python
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

See [`python/README.md`](python/README.md).

## License

MIT
