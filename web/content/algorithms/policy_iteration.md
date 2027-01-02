<!-- draft -->

## The idea

If you know how good your policy is in every state, you can improve it: in each state, take the action that leads to the best place. But a new policy has new values, so you evaluate it again. Policy iteration goes back and forth between these two steps until there is nothing left to improve.

## How it works

1. **Evaluate**: compute $V_\pi$, the values of the present policy.
2. **Improve**: in every state, switch to the action that looks best according to $V_\pi$.
3. If the policy did not change, stop: it is optimal. Otherwise go back to 1.

## The formula, piece by piece

$$
\pi'(s) = \arg\max_a \sum_{s',r} p(s',r\mid s,a)\,\big[r + \gamma V_\pi(s')\big]
$$

- $V_\pi(s')$ is how good the next state is *if you go on with the old policy*.
- $\arg\max_a$ gives the action with the best result, not its value.
- $\pi'$ is the new policy. It is never worse than the old one, in any state.

## Watch it happen

```lab
w=frozenlake8&train=1
sliders: gamma
caption: One iteration on the slippery lake. Each press of Train goes on from there: the arrows stop changing after very few iterations.
```

Look at the arrows near the holes. On ice that slips, the best move is often to push *away* from the danger, even if it does not point to the goal.

## Where it goes wrong

Each iteration hides a complete evaluation, with many sweeps inside. Few iterations does not mean little work.

## In short

Judge the policy, make it greedy, repeat. When being greedy changes nothing, the policy is optimal.

<!-- To expand: the policy improvement theorem; why the number of policies is finite; generalised policy iteration as the idea behind the whole course. -->
