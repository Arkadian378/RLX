<!-- draft -->

## The idea

Tiles have to be designed by hand. A **neural network** can find by itself what matters in a state. DQN is Q-learning with a network in place of the table. In 2015 it learned to play dozens of Atari games from the pixels.

But a network that learns from its own guesses is unstable: this is the deadly triad. DQN became famous for the two tricks that keep it standing.

## How it works

1. Play, and store every step in a **replay buffer**.
2. Take a random handful of old steps from it. Steps in a row look alike, a random mix does not.
3. Compute the targets with a **target network**: an old copy of the weights, refreshed now and then.
4. Move the weights so that the values get closer to the targets.

## The formula, piece by piece

$$
\mathcal{L}(\theta) = \mathbb{E}\Big[\big(r + \gamma \max_{a'} Q(s',a';\theta^-) - Q(s,a;\theta)\big)^2\Big]
$$

- $\theta$ are the weights that learn, $\theta^-$ the old copy: the target stays still for a while.
- Inside the brackets there is the error of Q-learning.
- The square makes it a loss to bring down with gradient descent, as in any other network.

## Watch it happen

```lab
w=gridworld&train=150
sliders: epsilon, targetEvery
chart: yes
caption: The values are smooth: nearby cells learn together. The curve is not: the network sometimes forgets what it knew.
```

## Where it goes wrong

It oscillates, and different seeds can give very different stories. It also believes its values more than it should, like Q-learning: see Double DQN.

> [!MISTAKE]
> Trusting a single run. With deep RL, always look at several seeds.

## In short

Q-learning, a network, and two tricks: learn from a shuffled past, and chase a target that stays still.

<!-- To expand: the Atari results; what the network reads here; the effect of each trick taken away. -->
