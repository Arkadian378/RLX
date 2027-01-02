<!-- draft -->

## The idea

Left, right, nothing: until now the actions were buttons. But a motor can push a little, a lot, or anything in between. There is no list of actions any more, so no probability for each one.

The policy becomes a **bell curve** over all the possible pushes: where its centre is, and how wide.

## How it works

1. The network reads the state and gives two numbers: the centre $\mu$ and the width $\sigma$.
2. The agent draws its push from that curve.
3. If the push went better than expected, the curve moves toward it. If it went worse, away from it.
4. Everything else is PPO: the same ratio, the same clip, the same critic.

The width is the exploration. As the agent gets surer, the curve gets narrower.

## The formula, piece by piece

$$
a \sim \mathcal{N}\big(\mu_\theta(s),\, \sigma_\theta(s)^2\big)
$$

- $\mu_\theta(s)$ is the push the agent believes to be the best.
- $\sigma_\theta(s)$ is how much it still tries around it.
- The ratio $\rho_t$ of PPO is now the height of the new curve over the height of the old one, at the push that was taken.

## Watch it happen

```lab
w=pendulum&train=150
sliders: lr, clip
chart: yes
caption: The motor is too weak to lift the pendulum in one go. It learns to swing first, in about a hundred episodes.
```

## Where it goes wrong

A single bell curve has one centre. If pushing hard left and hard right are both good, and doing nothing is bad, the average of the two is the worst choice. And like PPO, it needs a lot of steps.

## In short

When actions are numbers, learn where to aim and how much to try around it.

<!-- To expand: the log-probability and its two gradients; several actions at once; limits on the width. -->
