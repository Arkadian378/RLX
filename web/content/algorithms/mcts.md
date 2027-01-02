<!-- draft -->

## The idea

All the methods so far learn values for the whole world. But to move now, you only need to know what to do **here**. Monte Carlo Tree Search thinks before every move: it imagines many futures from the present state, and spends more time on the promising ones.

It learns nothing in advance, but it needs a model in which to try moves.

## How it works

Each simulation has four phases:

1. **Selection**: go down the tree of the futures already seen, balancing good moves and rare ones.
2. **Expansion**: at a move never tried, add a new node.
3. **Simulation**: from there, play at random to the end.
4. **Backup**: send the result up to all the nodes on the way.

After all the simulations it takes the move it has looked at the most.

## The formula, piece by piece

$$
A = \arg\max_a \Big[\,Q(n,a) + c\,\sqrt{\tfrac{\ln N(n)}{N(n,a)}}\;\Big]
$$

- $Q(n,a)$ is the average result of a move from node $n$.
- $N(n,a)$ is how many times it was tried. The fewer, the larger the bonus.
- $c$ balances the two. It is the UCB of the bandits, used at every node of the tree.

## Watch it happen

```lab
w=gridworld&train=3
sliders: simulations, c
caption: Nothing is learned between one episode and the next. Bring the simulations down to 10 and it gets lost.
```

## Where it goes wrong

Every move costs hundreds of simulations, and the thinking is mostly thrown away at the end. It also needs the rules of the world: MuZero will remove this last limit.

## In short

Do not learn the whole world: think hard about the next move, and look more where it looks better.

<!-- To expand: one tree drawn by hand; the role of random rollouts; from here to AlphaGo and AlphaZero. -->
