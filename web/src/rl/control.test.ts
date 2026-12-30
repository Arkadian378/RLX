/** Continuous worlds: the physics, the networks on real numbers, and agents that learn there. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { CONTROL_PRESETS, ControlTrainer, Pendulum, Rocket, between, makeControl, tryOut } from './control';
import { TileCoder } from './algorithms/semi_gradient';
import { MLP } from './nn';
import { Rng } from './random';
import { ALGORITHMS, makeControlAgent } from './registry';

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

test('every world runs, stays finite, and its inputs match their names', () => {
  for (const { id } of CONTROL_PRESETS) {
    const env = makeControl(id, 0);
    const rng = new Rng(1);
    let s = env.reset();
    for (let i = 0; i < 3000; i++) {
      assert.equal(s.length, env.dims.length);
      const x = env.encode(s);
      assert.equal(x.length, env.inputs.length, id);
      assert.ok([...s, ...x].every(Number.isFinite), id);
      const res = env.step(rng.int(env.nActions));
      s = res.terminated || res.truncated ? env.reset() : res.state;
    }
  }
});

test('the same seed gives the same episode', () => {
  const run = () => {
    const env = makeControl('acrobot', 7);
    env.reset();
    for (let i = 0; i < 50; i++) env.step(i % 3);
    return [...env.state];
  };
  assert.deepEqual(run(), run());
});

test('Mountain Car: full throttle is not enough, going back and forth is', () => {
  const env = makeControl('mountaincar');
  env.reset([-0.5, 0]);
  for (let i = 0; i < 400; i++) assert.ok(!env.step(2).terminated);
  let s = env.reset([-0.5, 0]);
  let steps = 0;
  for (; steps < 300; steps++) {
    const res = env.step(s[1] >= 0 ? 2 : 0);
    s = res.state;
    if (res.terminated) break;
  }
  assert.ok(steps < 200);
});

test('a pendulum left alone falls away from the top, and stays put at the bottom', () => {
  const env = new Pendulum();
  env.reset([0.1, 0]);
  for (let i = 0; i < 20; i++) env.step(1);
  assert.ok(Math.abs(env.state[0]) > 1);
  env.reset([-Math.PI, 0]);
  for (let i = 0; i < 20; i++) env.step(1);
  assert.ok(Math.abs(Math.abs(env.state[0]) - Math.PI) < 1e-6);
});

test('the rocket falls without its engine and climbs with it', () => {
  const env = new Rocket();
  env.reset([0, 1, 0, 0, 0, 0]);
  env.step(0);
  assert.ok(env.state[3] < 0);
  env.reset([0, 1, 0, 0, 0, 0]);
  env.step(2);
  assert.ok(env.state[3] > 0);
  assert.ok(env.landed([0, 0, 0, -0.2, 0, 0]) && !env.landed([0, 0, 0, -1, 0, 0]));
});

test('between two angles, the short way round', () => {
  const env = new Pendulum();
  const [angle] = between(env, Float64Array.of(3.1, 0), Float64Array.of(-3.1, 0), 0.5);
  assert.ok(Math.abs(Math.abs(angle) - Math.PI) < 0.01);
});

test('networks on real numbers: gradients of weights and inputs match finite differences', () => {
  const net = new MLP([3, 6, 5, 2], new Rng(3));
  const x = Float64Array.of(0.4, -0.7, 0.2);
  const loss = () => {
    const y = net.forward(x);
    return 0.5 * (y[0] ** 2 + y[1] ** 2);
  };
  net.grad.fill(0);
  const dx = net.backward(Float64Array.from(net.forward(x)))!;
  const slope = (at: Float64Array, i: number) => {
    const old = at[i];
    const h = 1e-6;
    at[i] = old + h;
    const up = loss();
    at[i] = old - h;
    const down = loss();
    at[i] = old;
    return (up - down) / (2 * h);
  };
  for (let i = 0; i < x.length; i++) assert.ok(Math.abs(slope(x, i) - dx[i]) < 1e-6, `input ${i}`);
  for (let i = 0; i < net.theta.length; i++) assert.ok(Math.abs(slope(net.theta, i) - net.grad[i]) < 1e-6, `weight ${i}`);
});

test('tile coding: one tile per tiling, shared by neighbours and not by distant states', () => {
  const coder = new TileCoder(makeControl('mountaincar'), 8, 8);
  const [a, near, far] = [[-0.5, 0], [-0.48, 0.001], [0.3, 0.05]].map((s) => coder.tiles(s));
  assert.equal(new Set(a).size, 8);
  assert.ok([...a, ...far].every((i) => i >= 0 && i < coder.size));
  const shared = (b: number[]) => b.filter((i) => a.includes(i)).length;
  assert.ok(shared(near) >= 5);
  assert.equal(shared(far), 0);
});

test('semi-gradient SARSA learns Mountain Car', () => {
  const agent = makeControlAgent('semi_gradient_sarsa', makeControl('mountaincar', 0), {}, 0);
  const trainer = new ControlTrainer(makeControl('mountaincar', 0), agent);
  trainer.runEpisodes(400);
  const env = makeControl('mountaincar', 99);
  assert.ok(mean(Array.from({ length: 20 }, () => tryOut(env, agent).ret)) > -150);
});

test('REINFORCE learns to balance the pole', () => {
  const env = makeControl('cartpole', 0);
  const agent = makeControlAgent('reinforce', env, {}, 0);
  const trainer = new ControlTrainer(env, agent);
  while (trainer.totalSteps < 60_000) trainer.step();
  const fresh = makeControl('cartpole', 99);
  assert.ok(mean(Array.from({ length: 10 }, () => tryOut(fresh, agent).ret)) > 300);
});

test('every deep method runs in every continuous world without blowing up', () => {
  for (const info of ALGORITHMS.filter((a) => a.control)) {
    for (const { id } of CONTROL_PRESETS) {
      const env = makeControl(id, 1);
      const trainer = new ControlTrainer(env, makeControlAgent(info.id, env, {}, 1));
      for (let i = 0; i < 1500; i++) trainer.step();
      assert.ok(Number.isFinite(trainer.agent.valueAt(env.reset())), `${info.id} in ${id}`);
    }
  }
});
