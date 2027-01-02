<!-- draft -->

## The idea

A bandit forgets everything after each pull. In most problems an action also changes **where you are**, and so what you can do next. A Markov decision process is the way to write this down: states, actions, rewards, and the rules that link them.

Its central question is: how good is it to be *here*?

## How it works

At every step the agent sees a state $s$, takes an action $a$, receives a reward $r$ and lands in a new state $s'$. The next state and the reward depend only on $s$ and $a$, not on the road taken to get there: this is the **Markov property**.

The agent wants the largest **return**, the sum of the rewards to come, each worth a little less the later it arrives. The **value** of a state is the return you can expect from it.

## The formula, piece by piece

$$
v_*(s) = \max_a \sum_{s',r} p(s',r\mid s,a)\,\big[r + \gamma v_*(s')\big]
$$

- $p(s',r\mid s,a)$ is how likely each outcome is.
- $r + \gamma v_*(s')$ is what an outcome is worth: the reward now, plus the discounted value of where you land.
- The sum is an average over the outcomes, and $\max_a$ keeps the best action.

The value of a state is written with the values next to it. This is the **Bellman equation**.

## Watch it happen

Start with [one sweep](#sweeps=1), then [five](#sweeps=5): value spreads out from the squares that pay. With [no future at all](#gamma=0&sweeps=5), only the squares next to a reward know about it.

## Where it goes wrong

> [!MISTAKE]
> Confusing reward and value. The reward is what you get now, the value is all you can expect from now on. A step can pay badly and still be the right one.

## In short

The value of a state is the best you can get now plus the discounted value of where you end up.

<!-- To expand: the difference between v_pi, v_* and q_*; why gamma below 1 keeps the sum finite; one backup worked out by hand. -->
