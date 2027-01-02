# What the lessons say

The explanations are in `algorithms/`, the quizzes in `quizzes/`.

## Explanations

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

- Lists, links, `code`, code blocks, quotes and tables (`| a | b |`).
- Footnotes: `a word[^1]`, and further down `[^1]: The note.`
- Figures: put the file in `web/public/figures/` and write `![The caption](/figures/name.png)` on a line of its own.
- Boxes, from the first line of a quote: `IDEA` (Intuition), `MISTAKE` (Common mistake), `BOOK` (In the book), `NOTE`.

  ```markdown
  > [!MISTAKE]
  > The text of the box.
  ```

- `<!-- comments -->` for notes: they are never shown.

Every explanation has the same parts, in this order, so a reader knows where to look: `## The idea`, `## How it works`, `## The formula, piece by piece`, `## Watch it happen`, and if they help `## Where it goes wrong` and `## In short`. The list is `SECTIONS` in `src/lib/explanation.ts`.

A file that starts with `<!-- draft -->` is a short text that holds the place: the page says so. Take the line away when the explanation is the real one.

A mistake (a formula that cannot be read, a figure that is not there, a slider that does not exist) stops the build and says what it is.

The update rule in the box at the top of each page, the one-line summary and the slider hints are in `src/rl/registry.ts`.

## An experiment inside the text

A block `lab` is a small lab in the middle of the page. It trains when it comes into view.

````markdown
```lab
w=cliffwalking&vs=sarsa&train=200
sliders: epsilon, alpha
chart: yes
caption: Who walks along the edge, and why?
```
````

- The first line is an experiment, as in the links below. With `a=` it can use another algorithm than the one of the lesson, and the lessons with only a lab of their own need it.
- `sliders` are the ones the reader can move. `chart` draws the returns. `caption` can have maths. All three are optional.
- It is flat unless the first line has `view=3d`. Two or three 3D ones are the most a page can hold.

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

The chases (`courtyard`, `ruins`, `duel`) are only for `self_play` and `independent_learners`.

Some lessons have a lab of their own, with its own keys:

| Lesson | Keys |
|---|---|
| `bandits` | `epsilon`, `initial`, `c`, `alpha`, `seed`, `train` (pulls), `average=1` (also average 200 runs) |
| `mdp` | `gamma`, `slip`, `step`, `cell` (the selected square), `sweeps` |
| `td_prediction` | `alpha` (TD), `mc` (Monte Carlo), `states`, `seed`, `train` |
| `double_q_learning` | `arms`, `alpha`, `epsilon`, `seed`; with a `w` it opens the grid |
| `off_policy_mc` | `b` (the behaviour), `blackjack=1`, `seed`, `train`; with a `w` it opens the grid |
| `deadly_triad` | `table=1`, `returns=1`, `onpolicy=1` (take an ingredient away), `tdc=1`, `gamma`, `alpha`, `beta`, `seed`, `train` (steps) |
| `vdn_vs_qmix` | `w` (`two_step`, `additive`, `climb`), the sliders, `seed`, `train` |

## Quizzes

One file per lesson in `quizzes/`, with the same name. Every `##` is a question. Maths, `code`, *emphasis* and links work everywhere.

```markdown
## With $\gamma = 0$, what is the value of a state?

- [ ] Always zero
- [x] The next reward, on average
- [ ] The sum of all the rewards to come

> Why, in your words: shown after the answer. Optional.

Try: [the world with no future](#gamma=0&sweeps=5)

## The rewards are $1$ and $2$, and $\gamma = 0.5$. What is the return?

= 2
```

- Exactly one answer has the `[x]`. They are shown in the order of the file.
- `= 2` asks for a number, right within 0.005. For another margin: `= 2 ± 0.1`.
- `Try:` is an experiment, as above. It opens in the lab of the lesson.
- Changing the words of a question makes it a new one for who was reviewing it. Moving it does not.
- A mistake in a file stops the build and says where it is.

The missions are in `src/lib/missions.ts`. `missions.test.ts` checks that each can be reached: run `npm test` after changing a number.
