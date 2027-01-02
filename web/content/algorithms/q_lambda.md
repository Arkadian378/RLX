<!-- draft -->

## The idea

Traces work well with SARSA. Can Q-learning have them too? There is a catch. Q-learning learns about the **greedy** policy, but it does not always follow it. What happens after a random move says nothing about what the greedy policy would have got.

Watkins's answer is simple: when the agent explores, **cut the trace**.

## How it works

It is SARSA($\lambda$) with two changes:

1. the error uses the best next action, as in Q-learning;
2. if the next action is not a greedy one, all the traces go to $0$.

So the credit goes back along the path only as far as the last random move.

## The formula, piece by piece

$$
E(s,a) \leftarrow \begin{cases}\gamma\lambda\,E(s,a) & \text{if } A' \text{ is greedy} \\ 0 & \text{otherwise}\end{cases}
$$

- While the agent is greedy, the trace fades as usual with $\gamma\lambda$.
- At the first random move the past is forgotten.
- The error is $\delta = R + \gamma \max_a Q(S',a) - Q(S,A)$, the one of Q-learning.

## Watch it happen

```lab
w=gridworld&train=30
sliders: epsilon, lambda
chart: yes
caption: Raise the exploration, then Reset and Train. The more it explores, the shorter its traces, and the less they help.
```

## Where it goes wrong

At the start the agent explores a lot, and that is when long traces would help most. Here they are cut all the time, so part of the advantage is lost.

## In short

Traces for an off-policy method: keep them while you do what you are learning about, drop them when you do not.

<!-- To expand: later methods that cut less (tree backup, Retrace); a path with its traces drawn step by step. -->
