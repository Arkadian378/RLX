<!-- draft -->

## The idea

For a single agent the others are noise. But during training we are in a simulator: nothing forbids us from **looking at everything**. What matters is that each agent, when it acts, uses only what it can see.

This is *centralised training, decentralised execution*, the idea behind most of multi-agent RL.

## How it works

It is PPO, for a team. This version is called MAPPO.

1. Every agent has its own policy, which reads only its own observation.
2. The team has **one critic**, which reads the full state: where everybody is.
3. The critic computes one advantage for the whole team.
4. Each policy improves with that advantage, with the clip of PPO.

When training is over, the critic is thrown away.

## The formula, piece by piece

$$
\hat{A}_t = \sum_l (\gamma\lambda)^l \big[r_{t+l} + \gamma V(\mathbf{s}_{t+l+1}) - V(\mathbf{s}_{t+l})\big]
$$

- $\mathbf{s}$, in bold, is the state of the whole team. Only the critic sees it.
- $r$ is the reward of the team.
- The bracket is a TD error, and $\lambda$ decides how many of them to add up.
- $\hat{A}_t$ is the same for every agent. In the objective of each one, only its own ratio $\rho_t^i$ changes.

## Watch it happen

```lab
w=switch&train=300
sliders: entropy
chart: yes
caption: Two agents and one corridor. Change who is looking in the lab below, to see what each of them believes.
```

## Where it goes wrong

Everybody gets the same advantage, so an agent that did nothing useful is praised with the others. This is the **credit assignment** problem. And with many agents the full state becomes very large.

## In short

While you train, look at everything. While you act, use only what you see.

<!-- To expand: why a critic with the full state removes the non-stationarity; shared policies; the surprise of the MAPPO paper. -->
