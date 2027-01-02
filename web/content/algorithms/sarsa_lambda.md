<!-- draft -->

## The idea

When a reward arrives, who deserves the credit? SARSA gives it only to the last action. But the earlier ones helped too. An **eligibility trace** is the memory of who was there: every pair leaves a mark that slowly fades, and each new error teaches everyone who still has one.

## How it works

At every step:

1. compute the error, as SARSA does;
2. light up the trace of the present pair;
3. update **all** the pairs, each in proportion to its trace;
4. let all the traces fade a little.

It gives an effect like $n$-step SARSA, without having to wait: the past is corrected as soon as something new is known.

## The formula, piece by piece

$$
\delta = R + \gamma Q(S',A') - Q(S,A) \qquad Q(s,a) \leftarrow Q(s,a) + \alpha\,\delta\,E(s,a)
$$

- $\delta$ is one error, the same for everybody.
- $E(s,a)$ is the trace: how much the pair is responsible for what is happening now.
- After every step $E \leftarrow \gamma\lambda\,E$. With $\lambda = 0$ only the last pair learns, and this is SARSA. With $\lambda$ near $1$ it is close to Monte Carlo.

## Watch it happen

```lab
w=gridworld&vs=sarsa&vs.alpha=0.2&train=30
sliders: epsilon
chart: yes
caption: The same step size. With traces, thirty episodes are enough. Without them, the values are still far from the start.
```

To see the trace itself, [look at the trail behind the agent](#show=trace&lambda=0.95&train=3).

## Where it goes wrong

With a long trace and a large $\alpha$, one bad surprise hits the whole path at once. If you raise $\lambda$, you often have to lower $\alpha$.

## In short

Keep a fading memory of where you have been, and share every surprise with it.

<!-- To expand: forward and backward view; replacing against accumulating traces (the slider); true online methods. -->
