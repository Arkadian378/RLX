<!-- draft -->

## The idea

Tree search is powerful, but it needs the rules of the world. MuZero asks: what if the agent **learned** the rules, and then searched inside them?

It does not try to copy the world. Its model only has to be right about what matters for deciding: the rewards, the values, and which moves are good.

## How it works

Three small networks:

- $h$ turns what it sees into a hidden state, a handful of numbers;
- $g$ imagines a move: from a hidden state and an action, the reward and the next hidden state;
- $f$ looks at a hidden state and says what to do there, and how much it is worth.

Before every move it grows a tree, as in MCTS, but all in its imagination. Then it learns from what really happened.

## The formula, piece by piece

$$
\mathcal{L} = \sum_{k=0}^{K} \ell^r(u_{t+k}, r^k) + \ell^v(G_{t+k}, v^k) + \ell^p(\boldsymbol{\pi}_{t+k}, \mathbf{p}^k)
$$

- It takes a real moment, and imagines the $K$ moves that really followed.
- $\ell^r$: the imagined rewards must match the real ones.
- $\ell^v$: the values must match the returns.
- $\ell^p$: the policy must match what the search preferred. The search is better than the network, so it is its teacher.

## Watch it happen

```lab
w=gridworld&train=60
sliders: simulations
chart: yes
caption: Nobody told it the rules. The first episodes are bad, because it is searching in a world it has not understood yet.
```

## Where it goes wrong

It is the heaviest method of the course: a search before every move, and three networks to train. At the start the model is wrong, so the search is wrong too. This small version solves GridWorld, not the frozen lakes.

## In short

Learn a model that is useful and not faithful, then think inside it before every move.

<!-- To expand: the line from AlphaGo to AlphaZero to MuZero; the squeezed values; what the hidden state ends up representing. -->
