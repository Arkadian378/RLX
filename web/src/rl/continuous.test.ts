/** Agents whose action is a number: the worlds they push, the gradients of their policies, and that they learn. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GaussianPPO } from './algorithms/gaussian_ppo';
import { SAC } from './algorithms/sac';
import { ControlTrainer, makeControl, tryOut } from './control';
import { controlParams, getAlgorithm, livesIn, makeControlAgent } from './registry';

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

test('a full push is the same push in both kinds of world, and half a push is half', () => {
  for (const [id, acts] of [['mountaincar', [0, 1, 2]], ['pendulum', [0, 1, 2]], ['acrobot', [0, 1, 2]], ['cartpole', [0, 1]]] as const) {
    for (const a of acts) {
      const u = (2 * a) / (acts.length - 1) - 1;
      const [listed, free] = [makeControl(id, 3), makeControl(id, 3, true)];
      listed.reset();
      free.reset();
      assert.deepEqual(free.step(u), listed.step(a), id);
      assert.equal(free.nearest(u), a);
    }
  }
  const speed = (u: number) => {
    const car = makeControl('mountaincar', 0, true);
    car.reset([-0.5, 0]);
    return car.step(u).state[1];
  };
  assert.ok(Math.abs(speed(0.5) - (speed(0) + speed(1)) / 2) < 1e-12);
  assert.equal(speed(7), speed(1)); // no stronger than the motor
});

test('the rocket has no single push: those agents do not go there', () => {
  assert.throws(() => makeControl('rocket', 0, true));
  for (const id of ['gaussian_ppo', 'sac']) assert.ok(!livesIn(getAlgorithm(id)!, makeControl('rocket')));
  assert.ok(livesIn(getAlgorithm('ppo')!, makeControl('rocket')));
});

test('the bell curve: the gradient of ln pi matches finite differences', () => {
  const env = makeControl('pendulum', 0, true);
  const agent = new GaussianPPO(env, controlParams(getAlgorithm('gaussian_ppo')!, 'pendulum'), 0);
  const reach = agent as unknown as { chance(s: Float64Array, a: number): number; push(s: Float64Array, a: number, w: number, beta: number): void };
  const [s, a, beta] = [Float64Array.of(1, 0.5), 0.3, 0.2];
  // The loss: -2 ln pi(a|s) - beta H, and the entropy of a bell curve is ln sigma plus a constant.
  const loss = () => -2 * Math.log(reach.chance(s, a)) - beta * Math.log(agent.bell(s).sigma);
  agent.actor.grad.fill(0);
  reach.push(s, a, 2, beta);
  const { theta, grad } = agent.actor;
  for (let i = 0; i < theta.length; i += 7) {
    const old = theta[i];
    theta[i] = old + 1e-6;
    const up = loss();
    theta[i] = old - 1e-6;
    const down = loss();
    theta[i] = old;
    assert.ok(Math.abs((up - down) / 2e-6 - grad[i]) < 1e-5, `weight ${i}`);
  }
});

test('SAC stays inside its limits, and with a high temperature it stays random', () => {
  const spread = (temperature: number) => {
    const env = makeControl('pendulum', 0, true);
    const agent = new SAC(env, { gamma: 0.9, lr: 3e-3, temperature, batch: 16 }, 0);
    const trainer = new ControlTrainer(env, agent);
    while (trainer.totalSteps < 1500) trainer.step();
    const acts = Array.from({ length: 300 }, () => agent.act(Float64Array.of(0.1, 0)));
    assert.ok(acts.every((a) => a > -1 - 1e-9 && a < 1 + 1e-9));
    return Math.sqrt(mean(acts.map((a) => (a - mean(acts)) ** 2)));
  };
  assert.ok(spread(1) > 0.5);
  assert.ok(spread(0.001) < spread(1));
});

test('SAC and PPO with continuous actions swing the pendulum up', () => {
  for (const [id, steps] of [['sac', 9000], ['gaussian_ppo', 40_000]] as const) {
    const env = makeControl('pendulum', 0, true);
    const agent = makeControlAgent(id, env, {}, 0);
    const trainer = new ControlTrainer(env, agent);
    while (trainer.totalSteps < steps) trainer.step();
    const fresh = makeControl('pendulum', 99, true);
    const ret = mean(Array.from({ length: 10 }, () => tryOut(fresh, agent).ret));
    assert.ok(ret > -30, `${id}: ${ret}`);
  }
});
