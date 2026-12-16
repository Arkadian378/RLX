/**
 * The neural network and the methods built on it: gradients against finite
 * differences, targets and advantages by hand. That each method learns is in
 * learn.test.ts, with the tabular ones.
 */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { DQN, DoubleDQN } from './algorithms/dqn';
import { Mixer } from './algorithms/qmix';
import { clippedWeight } from './algorithms/ppo';
import { makeEnv } from './envs';
import { MLP, gae, largest, policyGradient, softmax } from './nn';
import { Rng } from './random';
import { defaultParams, getAlgorithm, makeAgent } from './registry';

const near = (got: number, want: number, tol: number, what: string) => assert.ok(Math.abs(got - want) <= tol, `${what}: got ${got}, want ${want}`);

/** Central differences of `loss` with respect to every weight of `net`, against `net.grad`. */
function checkGradient(net: MLP, loss: () => number) {
  const h = 1e-5;
  let checked = 0;
  for (let i = 0; i < net.theta.length; i++) {
    const w = net.theta[i];
    net.theta[i] = w + h;
    const up = loss();
    net.theta[i] = w - h;
    const down = loss();
    net.theta[i] = w;
    near(net.grad[i], (up - down) / (2 * h), 1e-6, `gradient of weight ${i}`);
    if (net.grad[i] !== 0) checked++;
  }
  assert.ok(checked > 10, 'almost every gradient is 0: the test checks nothing');
}

describe('gradients', () => {
  it('of the network are right', () => {
    const net = new MLP([6, 8, 7, 3], new Rng(1));
    const c = [0.3, -1.2, 0.7];
    const loss = () => net.forward([1, 4]).reduce((sum, y, j) => sum + c[j] * y, 0);
    loss();
    net.backward(c);
    checkGradient(net, loss);
  });

  it('of the policy loss are right, entropy included', () => {
    const net = new MLP([4, 8, 4], new Rng(2));
    const [a, weight, beta] = [2, -1.7, 0.3];
    const loss = () => {
      const pi = softmax(net.forward([0, 3]));
      const H = -pi.reduce((sum, p) => sum + p * Math.log(p), 0);
      return -weight * Math.log(pi[a]) - beta * H;
    };
    net.backward(policyGradient(softmax(net.forward([0, 3])), a, weight, beta));
    checkGradient(net, loss);
  });

  it('of the QMIX mixer are right, for its weights and for the agents', () => {
    const mixer = new Mixer(3, 5, new Rng(3));
    // Away from its orderly start, so that signs and both sides of the elu are covered.
    const rng = new Rng(4);
    for (let i = 0; i < mixer.hyper.theta.length; i++) mixer.hyper.theta[i] = rng.normal(0, 0.8);
    const qs = [0.4, -0.9, 1.3];
    const loss = () => mixer.forward(qs, [0, 3]);
    loss();
    const dq = mixer.backward(1);
    checkGradient(mixer.hyper, loss);
    dq.forEach((d, i) => {
      const at = (h: number) => mixer.forward(qs.map((q, j) => (j === i ? q + h : q)), [0, 3]);
      near(d, (at(1e-5) - at(-1e-5)) / 2e-5, 1e-6, `dQtot/dQ${i}`);
      assert.ok(d >= 0, 'a better Q_i must never make Q_tot worse');
    });
  });
});

describe('by hand', () => {
  it('generalised advantage estimation', () => {
    const steps = [
      { reward: 1, v: 2, vNext: 3, terminated: false, end: false },
      { reward: 2, v: 3, vNext: 5, terminated: false, end: true }, // cut by the step limit: bootstraps on 5
      { reward: 4, v: 1, vNext: 9, terminated: true, end: true }, // really over: the 9 must not count
    ];
    const td = [1 + 0.5 * 3 - 2, 2 + 0.5 * 5 - 3, 4 - 1];
    assert.deepEqual(Array.from(gae(steps, 0.5, 0)), td); // lambda = 0: one-step errors
    assert.deepEqual(Array.from(gae(steps, 0.5, 1)), [1 + 0.5 * (2 + 0.5 * 5) - 2, td[1], td[2]]); // lambda = 1: return - V
  });

  it('PPO stops pushing only outside the clip range, and only outwards', () => {
    assert.equal(clippedWeight(1, 2, 0.2), 2);
    assert.equal(clippedWeight(1.5, 2, 0.2), 0); // already likely enough
    assert.equal(clippedWeight(0.5, -2, 0.2), 0); // already unlikely enough
    assert.equal(clippedWeight(0.5, 2, 0.2), 1); // too unlikely, and it was good: still pushed
    assert.equal(clippedWeight(1.5, -2, 0.2), -3);
  });

  it('DQN bootstraps unless terminated; Double DQN is never more optimistic', () => {
    const params = defaultParams(getAlgorithm('dqn')!);
    const learnt = (terminated: boolean) => {
      // One transition, seen over and over: Q(s, a) has to become its target.
      const agent = new DQN(makeEnv('gridworld'), { ...params, gamma: 0.5, batch: 1, lr: 0.01, targetEvery: 1e9 }, 0);
      agent.target.theta[agent.target.theta.length - 1] = 10; // the old weights say Q(., left) = 10
      for (let i = 0; i < 2000; i++) agent.observe({ state: 0, action: 1, reward: 1, next: 1, terminated, truncated: !terminated });
      return agent.qValues()[0][1];
    };
    near(learnt(true), 1, 0.05, 'terminated');
    near(learnt(false), 1 + 0.5 * 10, 0.1, 'truncated');

    class Peek extends DoubleDQN {
      both(s: number) {
        return [this.future(s), largest(this.target.forward(this.x[s]))];
      }
    }
    const agent = new Peek(makeEnv('gridworld'), params, 0);
    const rng = new Rng(5);
    for (const net of [agent.net, agent.target]) net.theta.forEach((_, i) => (net.theta[i] = rng.normal()));
    const pairs = Array.from({ length: agent.nStates }, (_, s) => agent.both(s));
    assert.ok(pairs.every(([double, dqn]) => double <= dqn));
    assert.ok(pairs.some(([double, dqn]) => double < dqn), 'the two networks should disagree somewhere');
  });

  for (const [id, steps] of [['reinforce', 1], ['a2c', 1], ['ppo', 32]] as const) {
    it(`${id} makes a rewarded action more likely`, () => {
      const env = makeEnv('gridworld');
      const agent = makeAgent(id, env, { horizon: 32, entropy: 0 }, 0);
      const before = agent.policy()[0][1];
      agent.beginEpisode(0);
      // PPO compares the steps of a batch with each other, so it needs a bad action too.
      for (let i = 0; i < steps; i++) agent.observe({ state: 0, action: i % 2 ? 0 : 1, reward: i % 2 ? -5 : 5, next: 1, terminated: true, truncated: false });
      agent.endEpisode();
      assert.ok(agent.policy()[0][1] > before);
    });
  }
});
