<!-- draft -->

## The idea

A team receives one reward. Who earned it? If every agent gets all of it, nobody knows their own part. If we learn one value for every joint action, the table explodes: with $4$ actions, two agents have $16$ joint actions, five have $1024$.

VDN makes a simple bet: the value of the team is the **sum** of one value per agent.

## How it works

1. Every agent has a small network, from its observation to the values of its own actions.
2. The value of the team is the sum of the values of the chosen actions.
3. That sum learns as in DQN, from the reward of the team, with a replay buffer and a target network.
4. The gradient goes back through the sum, and each network gets its share of the correction.

Nobody tells the agents who was good: they find out on their own.

## The formula, piece by piece

$$
Q_{\text{tot}}(\boldsymbol{\tau},\mathbf{a}) = \sum_i Q_i(\tau_i,a_i)
$$

- $Q_i$ depends only on what agent $i$ sees and does, so it can act alone.
- $Q_{\text{tot}}$ exists only during training, to be compared with the reward of the team.
- Since it is a sum, if each agent takes its own best action, the team gets its best total.

## Watch it happen

```lab
w=crossing&train=300
sliders: epsilon
chart: yes
caption: Both reach the crossing at the same moment. There is one reward for two: they learn who waits.
```

## Where it goes wrong

Not everything is a sum. If what I should do depends on what you do, adding two separate opinions is not enough. QMIX goes one step further.

## In short

One reward for the team, one value for each agent, and a sum to hold them together.

<!-- To expand: credit assignment with numbers; the lazy agent; the recurrent networks of the paper. -->
