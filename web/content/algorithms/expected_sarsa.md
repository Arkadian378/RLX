<!-- draft -->

## The idea

SARSA waits to see which action comes next, and that action is partly random. So two identical situations can give two different targets. But the agent *knows* its own policy: it can compute the average over all the next actions, with no need to draw one.

## How it works

1. In $S$, take $A$. See $R$ and $S'$.
2. For every action of $S'$, take its value times the probability of choosing it, and add them up.
3. Move $Q(S,A)$ toward the reward plus that average.

It costs a little more computation at every step, and removes one source of noise.

## The formula, piece by piece

$$
Q(S,A) \leftarrow Q(S,A) + \alpha\,\Big[R + \gamma \sum_a \pi(a\mid S')\,Q(S',a) - Q(S,A)\Big]
$$

- $\pi(a\mid S')$ is the probability that the policy takes $a$. With $\varepsilon$-greedy, most of it is on the best action.
- The sum takes the place of $Q(S',A')$ in SARSA.
- If the policy is greedy, the sum is just the maximum, and this becomes Q-learning.

## Watch it happen

```lab
w=cliffwalking&alpha=1&vs=sarsa&vs.alpha=1&train=500
sliders: epsilon
chart: yes
caption: Both with a step size of 1. Expected SARSA holds, SARSA keeps falling apart.
```

With $\alpha = 1$ every target replaces the old value completely. If the target is noisy, so is everything the agent knows.

## Where it goes wrong

With many actions the sum becomes expensive, and with continuous actions it cannot be written at all.

## In short

Do not draw the next action: average over it. Less noise, so larger steps are possible.

<!-- To expand: the comparison of Figure 6.3; using a target policy different from the behaviour. -->
