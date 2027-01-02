<!-- draft -->

## The idea

Three good ideas, each met already in this course:

- **function approximation**: states share weights;
- **bootstrapping**: a guess is the target of another guess;
- **off-policy** training: one policy plays, and we learn about another.

Two of them together are fine. All three together can send the values to **infinity**, even in a tiny world where every reward is $0$.

## How it works

Baird's world has seven states. The target always goes to the seventh, the behaviour goes there only one time in seven.

1. In one of the first six states, the update raises the value to match the seventh.
2. The states share a weight, so the value of the seventh goes up too. And there are six states pushing it.
3. What would bring it down is learning in the seventh itself. But the behaviour rarely stays there.

So the guess runs after a target that runs away.

## The formula, piece by piece

$$
\mathbf{w} \leftarrow \mathbf{w} + \alpha\,\rho\,\big[R + \gamma\,\hat v(S',\mathbf{w}) - \hat v(S,\mathbf{w})\big]\,\nabla \hat v(S,\mathbf{w})
$$

- $\hat v(S',\mathbf{w})$ is the **bootstrapping**.
- $\nabla \hat v$ over shared weights is the **approximation**.
- $\rho$ is the **off-policy** correction: $7$ when the behaviour does what the target would, $0$ when it does not.

Each ingredient is one piece of the same line.

## Watch it happen

[Five thousand steps](#train=5000) with all three: every value should be $0$, and they explode. Now take one away: [a table](#table=1&train=5000), [real returns](#returns=1&train=5000), or [the same policy for both](#onpolicy=1&train=5000). Each time the values stay calm.

## Where it goes wrong

> [!MISTAKE]
> Blaming the step size. A smaller $\alpha$ makes the explosion slower, not impossible.

There are methods that follow the true gradient, like TDC. They hold, with small steps, but they are slow. DQN uses all three ingredients: its tricks exist to keep them under control.

## In short

Approximation, bootstrapping, off-policy: choose two with an easy mind, three with great care.

<!-- To expand: the eight weights and the seven values written out; the expected update as a matrix; why DQN usually survives. -->
