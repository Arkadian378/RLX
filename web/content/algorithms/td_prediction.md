<!-- draft -->

## The idea

You are driving home and hit a traffic jam. You do not wait until you are home to revise your arrival time: you do it now, from the new guess. Monte Carlo waits for the end. **Temporal-difference learning** learns from the next guess, one step later.

It is perhaps the most important idea of the course.

## How it works

After every step, TD(0) compares two guesses about the same thing:

1. what it thought this state was worth;
2. the reward it just got, plus what it thinks the next state is worth.

The second contains a piece of reality, so the first is moved toward it.

## The formula, piece by piece

$$
V(S_t) \leftarrow V(S_t) + \alpha\,\big[R_{t+1} + \gamma V(S_{t+1}) - V(S_t)\big]
$$

- $R_{t+1} + \gamma V(S_{t+1})$ is the **target**. Monte Carlo would put the real return $G_t$ here.
- The whole bracket is the **TD error**: how surprised the agent is.
- $\alpha$ is how much it trusts one surprise.

## Watch it happen

Look at the values after [one episode](#train=1): TD(0) has changed only the last state before the exit. After [a hundred](#train=100), they are close to the straight line of the true values.

## Where it goes wrong

It learns a guess from a guess. At the start the guesses are wrong, so the targets are wrong too.

> [!MISTAKE]
> Thinking that a larger $\alpha$ is always faster. It learns quickly, but it never settles: the values keep shaking around the right ones.

## In short

Do not wait for the end: correct each guess with the next one.

<!-- To expand: the driving home example in full; batch TD against batch Monte Carlo; bias and variance of the two targets. -->
