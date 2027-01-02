<!-- draft -->

## The idea

In the other lessons the world is given. Here the difficulty is **another agent that learns**. Two hunters chase a prey: when they get better, the prey has to find a new way out, and then it is their turn again.

Nobody writes the opponent. Each side is the teacher of the other, and the teacher is always at the right level.

## How it works

1. Hunters and prey each have their own Q-learning. The two hunters share a table.
2. What the hunters gain, the prey loses.
3. Every now and then, a copy of both sides is stored.
4. Some of the games are played against an **old version** of the opponent. In those, only the present side learns.

Step 4 is there so as not to forget: who trains only against the opponent of today can lose to the one of yesterday.

## The formula, piece by piece

$$
r_{\text{prey}} = -\,r_{\text{hunters}}
$$

- It is a **zero-sum** game: there is no outcome that is good for both.
- With probability $p$ the opponent is one of its past versions, otherwise it is the latest.
- With $p = 0$ everybody plays only against the present.

## Watch it happen

```lab
w=courtyard&train=2000
sliders: past
chart: yes
caption: The curve does not climb: when the hunters improve, so does the prey. Progress is hidden here.
```

To see the progress, open the **Tournament** in the lab below: every version of the hunters against every version of the prey.

## Where it goes wrong

> [!MISTAKE]
> Reading a flat curve as no learning. Both sides are improving, and the score measures only the difference.

It can also go round in circles: A beats B, B beats C, C beats A, and nobody really improves.

## In short

The best opponent is one that learns with you. But keep the old ones too, or you will forget how to beat them.

<!-- To expand: minimax and Nash equilibria; from TD-Gammon to AlphaZero; leagues of opponents. -->
