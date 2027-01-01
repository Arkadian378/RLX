## What does value iteration put in place of the average over the actions of a policy?

- [ ] A random action
- [x] The maximum over the actions
- [ ] The action taken last time

## Moves always go where you want. Entering the goal pays $1$, every other move $0$, and $\gamma = 0.9$. What is the optimal value of a square three moves from the goal?

= 0.81

## All values start at $0$, only the goal pays, and every sweep reads the values of the sweep before. After two sweeps, how far from the goal can a value have changed?

- [ ] Anywhere on the map
- [ ] One move
- [x] Two moves

Try: [The lake after three sweeps](#train=3)

## What happens to the number of sweeps when $\gamma$ gets close to $1$?

- [x] It grows: rewards far away still matter
- [ ] It does not change
- [ ] It shrinks: there is less to compute
