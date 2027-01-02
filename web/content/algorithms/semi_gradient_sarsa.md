<!-- draft -->

## The idea

A table has one row for every state. But the position and the speed of a car are real numbers: no state ever comes back exactly, and a table would never learn anything.

So we give up the table and keep a **function** with some weights. What the agent learns in one state also changes its opinion of the similar ones. This is **generalization**.

## How it works

**Tile coding** lays several grids over the space of the states, each shifted a little. A state turns on one tile in every grid, and its value is the sum of the weights of those tiles.

Then it is SARSA: take a step, compute the error, and share the correction among the tiles that are on. Close states have tiles in common, so they learn together.

## The formula, piece by piece

$$
\mathbf{w} \leftarrow \mathbf{w} + \alpha\,\big[R + \gamma\,\hat q(S',A',\mathbf{w}) - \hat q(S,A,\mathbf{w})\big]\,\nabla \hat q(S,A,\mathbf{w})
$$

- $\mathbf{w}$ are the weights: they take the place of the table.
- The bracket is the error of SARSA.
- $\nabla \hat q$ says which weights were responsible. With tiles it is $1$ for those that are on, and $0$ for the others.

It is called *semi*-gradient because the target depends on $\mathbf{w}$ too, and we pretend that it does not.

## Watch it happen

```lab
w=mountaincar&train=200
sliders: tilings, bins
chart: yes
caption: The engine is too weak to climb. The car learns to go back first, to gain speed.
```

## Where it goes wrong

The size of the tiles is your choice. If they are large, learning spreads quickly but details are lost. If they are small, it is precise and slow. And with many dimensions the number of tiles explodes.

## In short

When there are too many states for a table, learn a function: what you learn in one place is useful nearby.

<!-- To expand: the gradient of a linear function; coarse coding; why alpha is divided by the number of tilings. -->
