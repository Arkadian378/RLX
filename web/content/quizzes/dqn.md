## Why does DQN learn from a replay buffer and not from the last few steps?

- [ ] Old steps are worth more
- [x] Steps in a row look alike, and a network would forget the rest
- [ ] To avoid computing gradients

## What is the target network for?

- [ ] It explores while the other one learns
- [ ] It makes the network larger
- [x] It keeps the targets still for a while

Try: [Copied at every update](#targetEvery=1&train=100)

## The reward is $1$, $\gamma = 0.9$, and the best next action is worth $2$ for the target network. What is the target?

= 2.8

## The same step, but it ended the episode. What is the target?

= 1
