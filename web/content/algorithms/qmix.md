<!-- draft -->

## The idea

VDN can only add. But the value of a team is often more than a sum: a good pass is worth a lot only if somebody is there to receive it. QMIX keeps one network per agent, and puts them together with a **learned mix**, which can change with the situation.

Only one rule must hold: if an agent does better, the team must not do worse.

## How it works

1. Every agent computes the values of its own actions, from what it sees.
2. A small **mixing network** combines them into the value of the team.
3. The weights of the mix come from another network, which reads the full state. Those weights are never negative.
4. Everything learns together, as in DQN.

To act, the mix is not needed: each agent takes its own best action.

## The formula, piece by piece

$$
Q_{\text{tot}} = f_{\text{mix}}\big(Q_1, \dots, Q_n;\, \mathbf{s}\big) \qquad \frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0
$$

- $f_{\text{mix}}$ can be any function that the mixing network can draw, not only a sum.
- $\mathbf{s}$ is the full state: it decides how much each agent counts now. It is used only in training.
- The condition on the right is the rule. When $Q_i$ goes up, $Q_{\text{tot}}$ never goes down, so the best for each one is the best for all.

## Watch it happen

```lab
w=crossing&vs=value_decomposition&train=300
sliders: epsilon
chart: yes
caption: On this crossing a sum is enough, and the two end up close. The next lesson has a game where it is not.
```

## Where it goes wrong

The rule is also a limit. If the best action of one agent **depends** on what the other does, no mix of this kind can describe the game.

It is also heavier to train, and where a sum is enough it gives nothing more.

## In short

Mix the values of the agents as you like, as long as more for one is never less for the team.

<!-- To expand: the hypernetwork, drawn; the StarCraft results; QTRAN and other ways past the monotonic limit. -->
