<!-- draft -->

## The idea

TD looks at one reward and then trusts its guess. Monte Carlo looks at all the rewards and trusts no guess. Between the two there is a whole range: look at $n$ rewards, *then* trust the guess.

## How it works

1. Play, and keep the last $n$ steps in memory.
2. When $n$ rewards have arrived after a pair, add them up with their discounts.
3. Add the value of where you are now, as the guess for everything that follows.
4. Move the value of the pair of $n$ steps ago toward this sum.

When the agent reaches the goal, the last $n$ pairs all learn from it, not only the last one.

## The formula, piece by piece

$$
G_{t:t+n} = \sum_{i=1}^{n} \gamma^{i-1} R_{t+i} + \gamma^n Q(S_{t+n},A_{t+n})
$$

- The sum is the real part: $n$ rewards that were seen.
- $\gamma^n Q(S_{t+n},A_{t+n})$ is the guessed part: everything after them.
- With $n = 1$ this is SARSA. With $n$ longer than the episode, the guess disappears and it is Monte Carlo.

## Watch it happen

```lab
w=gridworld&n=8&vs=sarsa&vs.alpha=0.1&train=40
sliders: alpha
chart: yes
caption: Eight rewards against one, with the same step size. After 40 episodes SARSA is still far behind.
```

## Where it goes wrong

A large $n$ has a price: the agent waits longer before learning, and its targets contain more random events. The best $n$ is usually in the middle, and depends on the problem.

## In short

Look a few steps ahead, then guess the rest. $n$ decides how much you trust what you saw and how much what you believe.

<!-- To expand: the random walk of Figure 7.2; how n and alpha depend on each other; off-policy versions. -->
