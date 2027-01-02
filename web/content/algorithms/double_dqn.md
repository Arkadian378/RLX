<!-- draft -->

## The idea

DQN takes a maximum over noisy values, so it is **optimistic**, just like Q-learning. Double Q-learning fixed this with two tables. DQN already has two networks, the present one and its old copy: why not use them?

Double DQN changes one line of DQN.

## How it works

Everything is as in DQN: the buffer, the random batch, the target network. Only the target changes:

1. the **current** network picks the best next action;
2. the **target** network says how much that action is worth.

If the current network is wrong about an action, the old copy is less likely to be wrong in the same way.

## The formula, piece by piece

$$
y = r + \gamma\, Q\big(s', \arg\max_{a'} Q(s',a';\theta);\, \theta^-\big)
$$

- $\arg\max_{a'} Q(s',a';\theta)$: the present network **chooses**.
- $Q(s', \cdot\,;\theta^-)$: the old one **judges**.
- In DQN $\theta^-$ did both jobs.

## Watch it happen

```lab
w=gridworld&vs=dqn&train=100
sliders: epsilon
chart: yes
caption: Look at the values, not only at the returns. Point at the same cell in both, and compare.
```

## Where it goes wrong

The two networks are not really independent: one is an old copy of the other. So the bias gets smaller, it does not disappear. And in a small world like this one, the difference in the returns can be hard to see.

## In short

One network chooses, the other judges. One line of code, and the values are closer to the truth.

<!-- To expand: the figures of the paper with estimated against true values; a numerical example with both targets. -->
