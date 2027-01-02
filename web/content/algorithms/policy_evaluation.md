<!-- draft -->

## The idea

Before looking for a better way to behave, ask how good the present one is. Policy evaluation takes a **fixed policy** and computes the value of every state under it. It does not change the policy: it only judges it.

Here the policy to judge moves at random.

## How it works

1. Start with every value at $0$.
2. For each state, look one step ahead with the model, and average over what the policy would do.
3. Write the result as the new value.
4. Repeat for all the states until the values stop moving. One pass is a **sweep**.

No agent is walking: everything comes from the model of the world.

## The formula, piece by piece

$$
V(s) \leftarrow \sum_a \pi(a\mid s) \sum_{s',r} p(s',r\mid s,a)\,\big[r + \gamma V(s')\big]
$$

- $\pi(a\mid s)$ is how often the policy takes action $a$: the values are averaged over its habits.
- $p(s',r\mid s,a)$ is the model: where each action leads, and what it pays.
- $V(s')$ is the present guess for the next state. A guess is used to improve another: this is **bootstrapping**.

## Watch it happen

```lab
w=gridworld&train=5
sliders: gamma
caption: Five sweeps of a policy that moves at random. Press Train and watch the values settle, then lower $\gamma$ and start again: it takes far fewer sweeps.
```

## Where it goes wrong

It needs the full model, which a real agent rarely has. And with $\gamma$ close to $1$ it is slow, because every reward has to travel across the whole map.

## In short

Look one step ahead, average over the policy, repeat. What comes out is how good the policy is, not how to improve it.

<!-- To expand: why it converges (contraction); in-place updates against two arrays; the 4x4 gridworld of Example 4.1. -->
