## The behaviour goes left half of the time, the target always. An episode goes left $3$ times and ends. What is its ratio $\rho$?

= 8

## Two episodes: one pays $1$ with $\rho = 8$, the other pays $0$ with $\rho = 0$. What is the ordinary estimate?

= 4

## And the weighted estimate, from the same two episodes?

= 1

## In the loop, with the behaviour at $0.5$, the ordinary estimate never settles. Why?

- [ ] It is wrong on average
- [x] Its variance is infinite: now and then an episode counts enormously
- [ ] The behaviour never goes left enough times to end

Try: [Five thousand episodes](#b=0.5&train=5000)

## Off-policy control reads each episode backwards. Where does it stop?

- [ ] At the first reward that is not zero
- [x] At the first action that the target would not have taken
- [ ] Only at the beginning of the episode
