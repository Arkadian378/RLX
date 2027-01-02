## Which three ingredients are dangerous together?

- [x] Function approximation, bootstrapping, off-policy training
- [ ] Function approximation, exploration, a discount below $1$
- [ ] Bootstrapping, large rewards, off-policy training

## The book starts from $w_7 = 10$ and $w_8 = 1$, and $v(7) = w_7 + 2 w_8$. What is the first value of the seventh state?

= 12

## The behaviour takes the solid action $1$ time in $7$, the target always. What is $\rho$ when it is taken?

= 7

## Every reward is $0$. What do the weights do with all three ingredients?

- [ ] They go to $0$, slowly
- [ ] They settle on a wrong value
- [x] They grow without end

Try: [Five thousand steps](#train=5000)

## Now each state has a weight of its own, and the rest stays the same. What happens?

- [x] The weights stay bounded
- [ ] They still grow without end, only slower
- [ ] Nothing is learned at all

Try: [The same steps, with a table](#table=1&train=5000)
