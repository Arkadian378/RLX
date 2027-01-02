<!-- draft -->

## The idea

What changes when there are several agents? The simplest answer is: nothing. Give each one its own Q-learning and let it treat the others as **part of the world**, like walls that happen to move.

It is naive, and it often works. It is the first thing to compare any other method with.

## How it works

Every agent, on its own:

1. looks at what it can see: its cell, and the others if they are close;
2. picks its action from its own table;
3. receives its own reward and updates its own values.

Nobody knows what the others want, or even that they are learning.

## The formula, piece by piece

$$
Q_i(o_i,a_i) \leftarrow Q_i(o_i,a_i) + \alpha\,\big[r_i + \gamma \max_{a'} Q_i(o_i',a') - Q_i(o_i,a_i)\big]
$$

- It is Q-learning, with an $i$ everywhere: one table for each agent.
- $o_i$ is an **observation**, not the whole state: the agent sees only a part.
- $a_i$ is its own action. The actions of the others do not appear, and here is the problem.

## Watch it happen

```lab
w=switch&train=500
sliders: epsilon, alpha
chart: yes
caption: One corridor, a single cell wide. Press Watch it: somebody has to let the other pass.
```

## Where it goes wrong

The others are learning too, so the world of each agent **keeps changing**. An action that was good yesterday can be bad today because the other now behaves differently. The guarantees of Q-learning do not hold any more.

And if each one looks only at its own reward, nobody has a reason to make room for the good of the team.

## In short

Each one for itself, the others as part of the landscape. Simple, sometimes enough, never guaranteed.

<!-- To expand: non-stationarity with a small example; joint actions grow exponentially; cooperative, competitive and mixed games. -->
