<!-- draft -->

## The idea

On the grids VDN and QMIX look alike. To see the difference we need a game so small that we can read **everything** they believe: a table with the payoff of every pair of actions.

The question is not who learns faster. It is which tables each method is *able* to draw.

## How it works

In the two-step game, the first agent picks a table, then both play on it.

- Table A always pays $7$.
- Table B pays $8$, but only if both choose the second action. Otherwise it pays $1$ or $0$.

The best is B, together. But whoever cannot describe B well will think it is worth less than $7$, and will choose A.

## The formula, piece by piece

$$
\underbrace{Q_{\text{tot}} = \sum_i Q_i}_{\text{VDN}} \;\subset\; \underbrace{\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0}_{\text{QMIX}} \;\subset\; \text{every } Q_{\text{tot}}
$$

- **VDN** can draw a table only if going from one row to another always changes the payoff by the same amount.
- **QMIX** can also draw tables where the change has a different *size*, but always the same *direction*.
- Outside there are all the other games, where even the direction changes.

Table B is of the second kind: the second action is always better, but how much depends on the other agent.

## Watch it happen

Give [a thousand games](#w=two_step&train=1000) to both. VDN settles for $7$, QMIX finds the $8$. On [a plain sum](#w=additive&train=1000) both are right. On [a table with a trap](#w=climb&train=1500) neither is safe.

## Where it goes wrong

> [!MISTAKE]
> Concluding that QMIX is always better. It can *represent* more, and that is useful only if the problem asks for it.

## In short

Before asking whether a method learns, ask whether it can even describe the answer.

<!-- To expand: table B as VDN sees it, with the numbers of the best sum; why uniform exploration is used here; methods that go past the monotonic limit. -->
