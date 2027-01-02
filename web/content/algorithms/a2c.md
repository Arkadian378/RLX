<!-- draft -->

## The idea

REINFORCE waits for the end of the episode to know how it went. But we know how not to wait: bootstrapping. A2C puts the two families together. An **actor** chooses the actions, a **critic** learns the values and judges them, after only a few steps.

## How it works

1. The actor plays $k$ steps.
2. The critic estimates what the rest is worth.
3. For every action, compute the **advantage**: was it better or worse than the critic expected?
4. The actor makes the actions with a positive advantage more likely, and the others less.
5. The critic corrects its values, with the same data.

## The formula, piece by piece

$$
\hat{A}_t = \sum_{i=0}^{k-1} \gamma^i R_{t+i+1} + \gamma^k V(S_{t+k};w) - V(S_t;w)
$$

- The sum is the rewards really seen.
- $\gamma^k V(S_{t+k};w)$ is the guess of the critic for what comes after.
- $V(S_t;w)$ is what was expected. What is left is the surprise.

The actor follows $\nabla_\theta\, \hat{A}_t \ln \pi(A_t\mid S_t,\theta)$, plus a small **entropy** bonus $\beta\,\mathcal{H}(\pi)$ that keeps it from becoming too sure too early.

## Watch it happen

```lab
w=gridworld&train=200
sliders: entropy, lr
chart: yes
caption: The colours are the critic, the arrows are the actor. They learn together.
```

## Where it goes wrong

If the critic is wrong, the actor learns the wrong thing. And a single update that is too large can ruin a good policy, which then collects bad data. PPO is the answer to this.

## In short

One acts, the other judges. The advantage says whether an action was better than expected.

<!-- To expand: why parallel worlds help (A3C and A2C); the two losses together; the role of k. -->
