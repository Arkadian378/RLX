## When does REINFORCE learn?

- [ ] At every step
- [ ] When the buffer is full
- [x] At the end of the episode

## The return after an action is higher than the baseline. What happens to the probability of that action?

- [x] It goes up
- [ ] It goes down
- [ ] It becomes 1

## What does a baseline that depends only on the state do to the gradient?

- [ ] It changes its direction on average, toward safer actions
- [x] It makes it less noisy, and leaves it the same on average
- [ ] It makes it always positive

Try: [Without the baseline](#w=cartpole&baseline=0&train=150)
