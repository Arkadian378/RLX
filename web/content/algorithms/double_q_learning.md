<!-- draft -->

## The idea

Ten actions are all worth $0$, but your estimates are noisy: some are a bit above, some a bit below. The largest of them is almost surely above $0$. Q-learning takes that maximum at every step, and so it believes in values that are not there. This is **maximization bias**.

The cure is to ask two different people: one says *which* action is best, the other says *how much* it is worth.

## How it works

1. Keep two tables, $Q_1$ and $Q_2$.
2. At every step toss a coin to decide which one learns.
3. If it is $Q_1$, it picks the best next action, and $Q_2$ gives its value. If it is $Q_2$, the other way round.
4. To act, use both together.

An action overrated by one table has no reason to be overrated by the other.

## The formula, piece by piece

$$
y = R + \gamma\, Q_2\big(S', \arg\max_a Q_1(S',a)\big)
$$

- $\arg\max_a Q_1(S',a)$: the first table **chooses**.
- $Q_2(S', \cdot)$: the second one **judges**.
- $y$ is the target for $Q_1(S,A)$, with the usual step $\alpha$.

## Watch it happen

In the small world of the book, going left is a mistake. With [many actions on the left](#arms=40) Q-learning keeps falling for it, and its double much less. With [only one](#arms=1) the bias disappears: there is no maximum to take.

On the cliff, compare the values, and not only the paths:

```lab
w=cliffwalking&vs=q_learning&seed=1&train=500
sliders: epsilon
chart: yes
caption: The same world for both. Each table of the double one sees only half of the steps.
```

## Where it goes wrong

Each table learns from half of the experience, so the start is slower. And it is not perfectly right either: it can underestimate.

## In short

Who chooses the best action should not be the one who says how good it is.

<!-- To expand: a small table with numbers for the bias; why the error has the other sign; the road to Double DQN. -->
