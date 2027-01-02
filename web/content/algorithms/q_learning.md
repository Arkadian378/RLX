<!-- draft -->

## The idea

SARSA learns the value of what it does, random moves included. Q-learning asks a different question: how much would this action be worth if, *from the next step on*, I always did the best thing?

So it can explore as much as it likes and still learn about the optimal policy. This is called **off-policy**.

## How it works

1. In $S$, take an action $A$, usually the best known, sometimes a random one.
2. See the reward $R$ and the next state $S'$.
3. Look at all the actions of $S'$ and take the largest value.
4. Move $Q(S,A)$ toward the reward plus that value.

What the agent really does in $S'$ does not matter for the update.

## The formula, piece by piece

$$
Q(S,A) \leftarrow Q(S,A) + \alpha\,\big[R + \gamma \max_a Q(S',a) - Q(S,A)\big]
$$

- $\max_a Q(S',a)$ is the best it believes it can do from $S'$. SARSA has $Q(S',A')$ here, and it is the only difference.
- $\gamma$ is how much the future counts.
- $\alpha$ is how far the value moves. With $\alpha = 1$ the old value is thrown away.

## Watch it happen

```lab
w=cliffwalking&train=500
sliders: epsilon, alpha
chart: yes
caption: The path is the shortest one, 13 steps along the edge. The drops in the curve are the falls: exploration keeps pushing it off.
```

It knows the best path, and still collects less than SARSA while it learns. Put [the two side by side](#vs=sarsa&train=500).

## Where it goes wrong

The maximum of noisy guesses is usually too high, so Q-learning tends to be **optimistic**. Double Q-learning is the answer to this.

> [!MISTAKE]
> Judging what it has learned from the rewards collected during training. Those include the exploration: turn it off to see the policy.

## In short

Act as you like, learn as if you were going to be perfect from the next step on.

<!-- To expand: one update worked out by hand; proof idea of convergence; link to value iteration. -->
