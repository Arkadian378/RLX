<!-- draft -->

## The idea

PPO throws its data away. DQN keeps them, but it needs a list of actions to take a maximum over. SAC works with continuous actions **and** learns from old experience.

It also changes the goal. The agent is paid for its rewards and for **staying random**: among the ways to do well, it keeps as many as it can.

## How it works

1. Every step goes into a replay buffer.
2. Two **critics** learn what a push is worth. For the target, the lower of the two counts: it is a cure for optimism.
3. The **actor** is a bell curve. It moves toward the pushes that the critics value, and is rewarded for staying wide.
4. Slow copies of the critics keep the targets still, like the target network of DQN.

## The formula, piece by piece

$$
y = r + \gamma\,\big(\min_{i=1,2} Q_{\theta_i^-}(s',a') - \alpha \ln \pi_\phi(a'\mid s')\big)
$$

- $\min_{i=1,2}$ takes the more cautious critic.
- $-\ln \pi_\phi(a'\mid s')$ is large when the action was unlikely, so it pays for being unpredictable.
- $\alpha$ is the **temperature**, the price of randomness. Here it is not the step size.

## Watch it happen

```lab
w=pendulum&train=30
sliders: temperature
chart: yes
caption: About thirty episodes are enough. PPO needs around a hundred for the same pendulum.
```

Then try [a high temperature](#w=pendulum&temperature=0.5&train=40): it is paid too much for moving at random.

## Where it goes wrong

Each step in the world costs more computation, because it learns at every step and has several networks. And it cannot learn from a reward it never meets: in Mountain Car, here, it does not find the top.

## In short

Learn from everything you have lived, trust the more cautious critic, and do not become sure before you have to.

<!-- To expand: maximum entropy RL; the reparameterisation trick and the tanh; tuning the temperature automatically. -->
