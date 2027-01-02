<!-- draft -->

## The idea

Ten slot machines, and nobody tells you which one pays best. Pull the one that looks best so far and you may miss a better one. Keep trying the others and you waste pulls. This is the choice between **exploiting** and **exploring**, and it is in every lesson of this course.

There are no states here: only actions, rewards, and what you believe about them.

## How it works

1. Keep an estimate $Q(a)$ for every arm.
2. Choose an arm: usually a good one, sometimes one you know little about.
3. See the reward, and move the estimate of that arm toward it.

The three agents differ in step 2. **$\varepsilon$-greedy** pulls a random arm now and then. **UCB** adds a bonus to the arms it has tried little. The **gradient bandit** keeps a preference for each arm, and compares every reward with the average so far.

## The formula, piece by piece

$$
Q_{n+1} = Q_n + \tfrac{1}{n}\,\big(R_n - Q_n\big)
$$

- $Q_n$ is the estimate before the pull, and $R_n$ is the reward that came.
- $R_n - Q_n$ is the error: how far the guess was from what happened.
- $\tfrac{1}{n}$ is the step size. With it, $Q$ is exactly the average of the rewards seen.

*New guess = old guess + step × error*: almost every update in the course has this shape.

## Watch it happen

Run [UCB with a large bonus](#c=5&train=300) and see how it keeps going back to arms it has already understood. Then [average 200 runs](#average=1): one run is mostly luck, the average shows who is better.

## Where it goes wrong

> [!MISTAKE]
> Judging a method from a single run. With noisy rewards, a bad strategy can win once.

With $\varepsilon$ at $0$, the agent can settle on the first arm that pays well, and never find the best one.

## In short

Estimate, choose, correct the estimate. To learn what is best, you sometimes have to do what does not look best.

<!-- To expand: the ten-armed testbed of the book; optimistic initial values; a constant step size when the payouts change. -->
