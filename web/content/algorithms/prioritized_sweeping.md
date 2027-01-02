<!-- draft -->

## The idea

Dyna-Q replays memories at random, and most of them teach nothing: if the values around a step have not changed, repeating it changes nothing either. Prioritized sweeping asks **where the next update would matter most**, and starts there.

## How it works

1. After a real step, compute how much the value would change. If it is enough, put the pair in a queue, with that change as its priority.
2. Take the first of the queue and update it.
3. Its state has a new value, so look at all the pairs that **lead to it**: if they would change too, they go in the queue.
4. Repeat for a number of planning steps.

When the agent finds the goal, the news runs backwards along every road that leads there.

## The formula, piece by piece

$$
P = \big|\,r + \gamma \max_a Q(s',a) - Q(s,a)\,\big|
$$

- It is the size of the Q-learning error: how wrong the value is now.
- If $P > \theta$ the pair goes into the queue. $\theta$ says which changes are too small to bother with.
- The sign does not matter: bad news is as urgent as good news.

## Watch it happen

```lab
w=gridworld&vs=dyna_q&vs.alpha=0.5&train=10
sliders: planningSteps
chart: yes
caption: The same number of planning steps for both. Reset, then press Train and watch how the values run back from the goal.
```

In a world this small the two end up close. The larger the map, the more updates a random replay wastes.

## Where it goes wrong

It has to know which pairs lead to each state, and keep a sorted queue. In random worlds one remembered outcome is not enough. And when a path closes, the version in the book can get stuck.

## In short

Update first what is most wrong, then whatever depends on it.

<!-- To expand: the comparison of Example 8.4; expected updates for random worlds; prioritized replay in deep RL. -->
