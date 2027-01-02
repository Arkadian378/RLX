<!-- draft -->

## The idea

Dyna-Q trusts its memory. If a shorter road opens, it will not notice: the old one still works, so why look elsewhere? Dyna-Q+ adds **curiosity**. The longer an action has not been tried, the more interesting it becomes.

## How it works

It is Dyna-Q with one addition.

1. For every pair (state, action), count how many steps have passed since it was last tried.
2. While planning, add a bonus to the remembered reward, which grows with that time.
3. Planning then spreads the bonus backwards, like any other reward. The agent can cross the whole map to check a place it has not seen for a long time.

The bonus exists only in its head: the real rewards do not change.

## The formula, piece by piece

$$
\text{replayed reward} = r + \kappa\sqrt{\tau(s,a)}
$$

- $\tau(s,a)$ is the number of steps since the pair was last tried.
- The square root makes the bonus grow quickly at first, then more and more slowly.
- $\kappa$ is how curious the agent is. It has to be small compared with the real rewards.

## Watch it happen

```lab
w=shortcut&vs=dyna_q&train=600
sliders: kappa
caption: After 3000 steps a shorter way opens on the right. Press Watch it: who has noticed?
```

## Where it goes wrong

Curiosity has a cost. If the world never changes, those checks are wasted steps. And if $\kappa$ is too large, the agent runs after the bonus and forgets the goal.

## In short

What you know gets old. A small reward for checking again keeps the agent ready for a world that changes.

<!-- To expand: the blocking maze of Example 8.2; why the bonus is in planning and not in the real step; links with UCB. -->
