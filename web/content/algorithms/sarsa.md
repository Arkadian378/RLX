<!-- draft -->

## The idea

TD(0) learns what the states are worth. To choose actions without a model, we need the values of the **actions**. SARSA is the same update, moved from $V(s)$ to $Q(s,a)$.

Its name is what it reads at every step: **S**tate, **A**ction, **R**eward, next **S**tate, next **A**ction.

## How it works

1. In $S$, take $A$. See $R$ and $S'$.
2. Choose the next action $A'$ with the same policy, exploration included.
3. Update $Q(S,A)$ using $Q(S',A')$.
4. Really take $A'$, and go on.

It learns the value of what it actually does, mistakes included. This is called **on-policy**.

## The formula, piece by piece

$$
Q(S,A) \leftarrow Q(S,A) + \alpha\,\big[R + \gamma Q(S',A') - Q(S,A)\big]
$$

- $R + \gamma Q(S',A')$ is the target: the reward, plus the value of the action *it is about to take*.
- If $A'$ is a random move toward the cliff, its bad value goes into the target.
- At the end of the episode there is no next action, and $Q(S',A')$ is $0$.

## Watch it happen

```lab
w=cliffwalking&vs=q_learning&train=500
sliders: epsilon
chart: yes
caption: Press Watch it. SARSA stays away from the edge, Q-learning walks along it.
```

SARSA knows that it sometimes moves at random, and that near the edge this is expensive. So it takes the longer, safer road.

## Where it goes wrong

As long as it explores, it learns the best way to behave *for somebody who explores*. To reach the optimal policy, $\varepsilon$ has to go down with time.

## In short

Learn from the action you will really take. SARSA is careful because it knows its own mistakes.

<!-- To expand: one update worked out by hand; conditions for convergence (GLIE); the windy gridworld of Example 6.5. -->
