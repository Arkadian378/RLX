<!-- draft -->

## The idea

So far we learned values and read the policy from them. We can also do without: give a network the state, let it answer with the **probability of each action**, and change those probabilities directly.

The rule is the simplest one can think of: *if it went well, do it more often*.

## How it works

1. Play a whole episode, drawing every action from the policy.
2. Compute the return that followed each action.
3. Make each action more likely, in proportion to its return.

With a **baseline**, the return is first compared with what was expected in that state. Better than usual: the action goes up. Worse: it goes down.

## The formula, piece by piece

$$
\theta \leftarrow \theta + \alpha\,\gamma^t \big(G_t - b(S_t)\big)\, \nabla_\theta \ln \pi(A_t\mid S_t,\theta)
$$

- $\nabla_\theta \ln \pi(A_t\mid S_t,\theta)$ is the direction that makes the action more likely.
- $G_t - b(S_t)$ says how much to go that way, or the opposite way if it is negative.
- $b(S_t)$ depends only on the state, so on average it does not change the direction. It only removes noise.

## Watch it happen

```lab
w=cartpole&train=100
sliders: baseline
chart: yes
caption: Put the baseline on 0, then Reset and Train again. It still learns, but more slowly and with more jumps.
```

## Where it goes wrong

It is Monte Carlo: it waits for the end, and its returns are noisy. Each episode is used once and thrown away. And where rewards are very rare, almost every episode says nothing.

## In short

Do not learn values to choose actions: make the good actions more likely.

<!-- To expand: the policy gradient theorem; where the logarithm comes from; softmax policies. -->
