<!-- draft -->

## The idea

Q-learning uses each step once and throws it away. But a step in the world can be expensive, while thinking is cheap. Dyna-Q **remembers** what happened and replays it in its head, many times, between one real step and the next.

Learning from experience and planning become the same thing: the same update, from real or from remembered steps.

## How it works

After every real step:

1. learn from it, with the usual Q-learning update;
2. write it in the **model**: in this state, this action gave this reward and led there;
3. repeat $n$ times: take a random pair it has already seen, ask the model what happened, and learn from it as if it were happening now.

## The formula, piece by piece

$$
\text{model}(S,A) \leftarrow (R,S') \qquad \text{then} \qquad n \times \text{Q-learning on remembered steps}
$$

- The model is only a memory: for each pair, the last thing that happened.
- $n$ is the number of planning steps. With $n = 0$ this is plain Q-learning.
- With $n = 10$ every real step is worth $11$ updates.

## Watch it happen

```lab
w=gridworld&vs=q_learning&vs.alpha=0.1&vs.gamma=0.95&train=30
sliders: epsilon
chart: yes
caption: The same step size, the same 30 episodes. Dyna-Q already knows the way, Q-learning is still looking for it.
```

## Where it goes wrong

If the world changes, the memory is wrong, and planning spreads the mistake. Dyna-Q has no reason to go and check again: this is the next lesson.

## In short

Live once, think about it many times. When steps are expensive, planning saves a lot of them.

<!-- To expand: the Dyna maze of Figure 8.2; models for random worlds; planning in the background against planning before a move. -->
