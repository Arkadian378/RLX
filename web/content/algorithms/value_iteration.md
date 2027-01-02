<!-- draft -->

## The idea

Policy iteration evaluates a policy completely before improving it. Most of that work is wasted, because the policy is about to change. Value iteration does not wait: it puts the improvement **inside** the evaluation, and goes straight for the values of the best policy.

## How it works

1. Start with every value at $0$.
2. For each state, compute what every action is worth, and keep the largest.
3. Repeat until the values stop moving.
4. Read the policy at the end: in every state, the action that gave the largest value.

## The formula, piece by piece

$$
V(s) \leftarrow \max_a \sum_{s',r} p(s',r\mid s,a)\,\big[r + \gamma V(s')\big]
$$

- The part after $\max_a$ is the same as in policy evaluation: look one step ahead with the model.
- $\max_a$ takes the place of the average over the policy. It is the only difference.
- $\gamma$ says how far the agent looks. The closer to $1$, the more sweeps it takes.

## Watch it happen

```lab
w=frozenlake8&train=5
sliders: gamma
caption: Five sweeps: only the squares near the goal know about it. Press Train and the values spread back to the start.
```

With $\gamma = 0.99$ this lake needs 370 sweeps to settle. With $\gamma = 0.9$ it needs 86.

## Where it goes wrong

Like all dynamic programming, it needs the model and it visits every state at every sweep. With a large enough world, even one sweep is too much.

## In short

One step of looking ahead, always keeping the best. Repeat it and you get the optimal values, without ever writing down a policy on the way.

<!-- To expand: the contraction argument; the stopping threshold; asynchronous versions. -->
