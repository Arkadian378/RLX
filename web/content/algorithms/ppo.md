<!-- draft -->

## The idea

In policy gradient methods the data come from the policy itself. If one update goes too far, the policy gets worse, collects worse data, and may never come back. So you take small steps, and throw every batch away after one use.

PPO allows **several passes over the same batch**, with a brake that stops the policy from moving too far.

## How it works

1. Play a number of steps with the present policy.
2. Compute the advantages with the critic, as in A2C.
3. Go over the same steps several times, improving the policy.
4. For each step, if the probability of the action has already changed enough, stop pushing it.
5. Throw the batch away and play again.

## The formula, piece by piece

$$
L(\theta) = \mathbb{E}_t\Big[\min\big(\rho_t \hat{A}_t,\ \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat{A}_t\big)\Big]
$$

- $\rho_t$ is the probability of the action now, divided by the one it had when it was taken. It starts at $1$.
- $\hat{A}_t$ is the advantage: better or worse than expected.
- The **clip** cuts $\rho_t$ at $1-\epsilon$ and $1+\epsilon$. Past that point the objective is flat, so there is nothing to gain by going further.
- The $\min$ keeps the more cautious of the two.

## Watch it happen

```lab
w=cartpole&train=150
sliders: clip, epochs
chart: yes
caption: Change the clip or the number of passes, then Reset and Train again.
```

Below, the same algorithm learns to land a rocket. That takes a few hundred episodes.

## Where it goes wrong

It is still on-policy: old batches are lost, so it needs many steps. And it has many small settings that matter more than one would like.

## In short

Use each batch several times, but never move too far from the policy that collected it.

<!-- To expand: the four cases of the min, drawn; generalised advantage estimation; the link with TRPO. -->
