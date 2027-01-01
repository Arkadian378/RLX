## $Q(S,A) = -2$, the reward is $-1$, and the actions of the next state are worth $-4$, $-3$ and $-6$. With $\gamma = 1$ and $\alpha = 0.5$, what is the new $Q(S,A)$?

= -3

## The next action turns out to be a random one. How does the target of this update change?

- [x] It does not: the target uses the best action, taken or not
- [ ] It uses the value of the random action
- [ ] The update is skipped

## Both learn on the cliff with exploration at $0.1$. Who collects more reward while learning?

- [ ] Q-learning
- [x] SARSA
- [ ] The same: they update in the same way

Try: [Both, for 500 episodes](#vs=sarsa&train=500)

## And once exploration is off, who has the shorter path?

- [ ] SARSA
- [ ] Neither ever reaches the goal
- [x] Q-learning
