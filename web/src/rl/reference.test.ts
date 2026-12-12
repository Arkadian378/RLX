/**
 * The TypeScript port against the Python reference (`python/scripts/export_reference.py`):
 * the same transition model, outcome for outcome, and the same values from
 * the three planning algorithms.
 */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import reference from './__fixtures__/reference.json' with { type: 'json' };
import { makeEnv } from './envs';
import { makeAgent } from './registry';
import { Trainer } from './trainer';

type Outcome = [number, number, number, boolean];
type Ref = { gamma: number; envs: Record<string, { layout: string[]; P: Outcome[][][]; V: Record<string, number[]> }> };
const ref = reference as unknown as Ref;

const sortOutcomes = (o: Outcome[]) => [...o].sort((a, b) => a[1] - b[1] || a[2] - b[2] || Number(a[3]) - Number(b[3]));
const close = (got: number, want: number, tol: number, what: string) =>
  assert.ok(Math.abs(got - want) <= tol, `${what}: got ${got}, want ${want}`);

for (const envId of Object.keys(ref.envs)) {
  const expected = ref.envs[envId];

  describe(envId, () => {
    it('has the same layout and transition model as Python', () => {
      const env = makeEnv(envId);
      assert.deepEqual(env.layout, expected.layout);
      env.P.forEach((row, s) =>
        row.forEach((outcomes, a) => {
          const got = sortOutcomes(outcomes.map((o) => [o.p, o.next, o.reward, o.done]));
          const want = sortOutcomes(expected.P[s][a]);
          assert.equal(got.length, want.length, `P[${s}][${a}]`);
          got.forEach((g, i) => {
            close(g[0], want[i][0], 1e-10, `p of P[${s}][${a}]`);
            assert.deepEqual(g.slice(1), want[i].slice(1));
          });
        }),
      );
    });

    for (const algo of ['value_iteration', 'policy_iteration', 'policy_evaluation']) {
      it(`${algo} finds the same values`, () => {
        const env = makeEnv(envId);
        const agent = makeAgent(algo, env, { gamma: ref.gamma, evalTol: 1e-12 });
        const trainer = new Trainer(env, agent, 0);
        Object.assign(trainer, { tol: 1e-12, maxIterations: 100_000, evalEpisodes: 0 });
        trainer.runEpisodes(Infinity);
        assert.ok(trainer.converged, 'did not converge');
        Array.from(agent.values()).forEach((v, s) => close(v, expected.V[algo][s], 1e-6, `V(${s})`));
      });
    }
  });
}
