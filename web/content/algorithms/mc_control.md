<!-- draft -->

## The idea

Until now the agent had the rules of the world. Here it has nothing: it can only play. Monte Carlo takes the simplest way out. **Play a whole episode, see how it went, and adjust the value of everything you did.**

There is no model and no guess about the future: only returns that really happened.

## How it works

1. Play an episode to the end, mostly greedy, sometimes at random.
2. Walk it backwards, adding up the rewards: that is the return $G_t$ after each step.
3. Move the value of each pair (state, action) toward its return.
4. The policy follows the new values, and the next episode starts.

## The formula, piece by piece

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha\,\big[G_t - Q(S_t,A_t)\big]
$$

- $Q(s,a)$ is the value of an *action* in a state. Without a model, the values of the states alone would not tell you what to do.
- $G_t$ is the return that followed, all the way to the end.
- $\alpha$ is how much one episode counts.

## Watch it happen

```lab
w=gridworld&train=100
sliders: alpha, epsilon
chart: yes
caption: The curve is rough: one unlucky episode moves every value on its path.
```

## Where it goes wrong

- It learns nothing until the episode ends. If the episode never ends, it never learns.
- Returns are noisy, because they contain every random event until the end.

> [!MISTAKE]
> Turning exploration off too early. An action never tried never gets a value.

## In short

Wait for the end, then learn from what really happened. It is honest, and slow.

<!-- To expand: first visit against every visit; exploring starts; why alpha is constant here and not 1/N. -->
