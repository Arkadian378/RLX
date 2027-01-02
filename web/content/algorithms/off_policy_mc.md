<!-- draft -->

## The idea

To learn the best policy you have to follow it, but to discover it you have to explore. Off-policy learning splits the two jobs: a **behaviour** policy plays and explores, and a **target** policy is the one you learn about.

The trouble is that the episodes come from the wrong policy. **Importance sampling** corrects this, by giving each episode a weight.

## How it works

1. Play an episode with the behaviour $b$.
2. Compute how much more likely that episode was under the target $\pi$: this is the ratio $\rho$.
3. Count its return $\rho$ times.

If the target would never have done one of those actions, $\rho = 0$ and the episode does not count.

## The formula, piece by piece

$$
\rho = \prod_{k=t}^{T-1} \frac{\pi(A_k\mid S_k)}{b(A_k\mid S_k)}
$$

- It is a product: one factor for every step, so over long episodes it can become enormous.
- The **ordinary** estimate divides $\sum \rho\,G$ by the number of episodes. It is right on average, but it can jump wildly.
- The **weighted** estimate divides it by $\sum \rho$. It is a little wrong at the start, and much steadier.

## Watch it happen

Give the loop [five thousand episodes](#b=0.5&train=5000): the weighted estimate is right almost at once, the ordinary one keeps jumping. The same idea, used to learn a policy:

```lab
w=gridworld&train=300
sliders: epsilon
chart: yes
caption: The curve is the behaviour, which keeps exploring. Press Watch it to see the target: it has found the shortest path.
```

## Where it goes wrong

The control method learns only from the end of each episode, after the last action that the target would not have taken. With a lot of exploration, that is a very short piece.

## In short

Learn about one policy from the life of another, by weighing what you see. The price is variance.

<!-- To expand: why the variance is infinite in Example 5.5; coverage; the incremental form with C(s,a). -->
