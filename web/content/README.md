# Explanations

One Markdown file per algorithm in `algorithms/`, named after its id (`q_learning.md`, `sarsa.md`, ...).
The page `/learn/<id>` shows the file above the lab; while it is empty (or only has comments) the page says the explanation is being written.

What works in these files:

- Headings from `##` down (the page already has the title).
- Inline maths `$Q(s,a)$` and display maths on their own lines:

  ```
  $$
  V(s) \leftarrow \max_a \sum_{s',r} p(s',r \mid s,a)\,[r + \gamma V(s')]
  $$
  ```

- Lists, links, `code`, code blocks and quotes.
- `<!-- comments -->` for notes: they are never shown.

The update rule in the box at the top of each page, the one-line summary and the slider hints are in `src/rl/registry.ts`.

## Linking to an experiment

A link can set up the lab of the page and train it: put the experiment after a `#`.

```markdown
Try [a step size of 1](#alpha=1&train=200), then compare it [with SARSA on the cliff](#w=cliffwalking&vs=sarsa&seed=3&train=500).
```

The easiest way to write one: set the lab up as you want it, press **Share** and copy what comes after the `#`.

| Key | |
|---|---|
| `a`, `vs` | algorithm (only on `/lab`), and the one to compare it with |
| `w` | world: `gridworld`, `frozenlake4`, `frozenlake8`, `cliffwalking`, `switch`, ... |
| `alpha`, `gamma`, `epsilon`, ... | any parameter by its key in `registry.ts`; `vs.alpha` for the other agent |
| `seed`, `train` | the seed, and how many episodes to train on arrival |
| `view=2d`, `show=q` | the view |
