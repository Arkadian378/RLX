## You raise the temperature. What happens to the policy?

- [x] It stays more random
- [ ] It becomes greedy sooner
- [ ] It pushes less

Try: [A high temperature](#w=pendulum&temperature=0.5&train=40)

## Why two critics, and the smaller of the two?

- [ ] One judges the pushes to the left, one those to the right
- [ ] To learn twice as fast
- [x] The values of a single one tend to be too high

## The reward is $1$, $\gamma = 0.5$, the two critics say $4$ and $6$, $\alpha = 0.1$ and $\ln\pi(a' \mid s') = -2$. What is the target?

= 3.1

## Why does it need fewer steps in the world than PPO?

- [ ] Its networks are larger
- [x] It learns from old steps many times, from a buffer
- [ ] It does not explore
