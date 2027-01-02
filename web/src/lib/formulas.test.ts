/** The formula on screen gives what the agent stored, and the code on screen is the code that runs. */
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { describe, it } from 'node:test';
import type { TabularAgent, Update } from '@/rl/agent';
import { makeEnv } from '@/rl/envs';
import { ALGORITHMS, getAlgorithm, makeAgent } from '@/rl/registry';
import { Trainer } from '@/rl/trainer';
import { FORMULAS, type Piece } from './formulas';
import { LISTED, listingOf } from './listing';

const SIGNS: Record<string, string> = { '+': '+', '-': '-', '\\big[': '(', '\\big]': ')' };

/** Work a line out from its pieces, as a reader would: numbers side by side are multiplied. */
function work(line: Piece[], { n, rewards = [] }: Update): [number, number] {
  const [left, arrow, ...right] = line;
  assert.ok(['=', '\\leftarrow'].includes(arrow.tex));
  let text = '';
  for (const p of right) {
    const token = p.value ? `(${n[p.value]})` : p.sum ? `(${rewards.reduce((sum, r, i) => sum + n.gamma ** i * r, 0) + n.gamma ** rewards.length * (n.future ?? 0)})` : SIGNS[p.tex];
    assert.ok(token !== undefined && !token.includes('undefined'), p.tex);
    text += /[)\d]$/.test(text) && token.startsWith('(') ? `*${token}` : token;
  }
  return [n[left.value!], Number(new Function(`return ${text.replaceAll('--', '- -')}`)())];
}

describe('formulas with numbers', () => {
  for (const id of Object.keys(FORMULAS)) {
    it(id, () => {
      const info = getAlgorithm(id)!;
      const env = makeEnv('gridworld', 1);
      const agent = makeAgent(id, env, {}, 1) as TabularAgent;
      const trainer = new Trainer(env, agent, 1);
      agent.explain = true;
      let seen = 0;
      for (let i = 0; i < 3000; i++) {
        trainer.step();
        const u = agent.lastUpdate;
        if (!u) continue;
        seen++;
        for (const line of FORMULAS[id]) {
          const [shown, worked] = work(line, u);
          assert.ok(Math.abs(shown - worked) < 1e-9, `${id}: ${shown} is not ${worked}`);
        }
        // Where one pair learns once in a step, the number is the one in the table.
        if (['sarsa', 'q_learning', 'expected_sarsa', 'n_step_sarsa'].includes(id) && u.next !== null) assert.ok(Math.abs(agent.Q[u.state][u.action] - u.n.to) < 1e-12);
        if (id === 'double_q_learning') assert.ok([0, 1].includes(u.n.coin));
      }
      assert.ok(seen > 10, `${seen} updates`);
      for (const p of FORMULAS[id].flat()) if (p.param) assert.ok(info.params.some((s) => s.key === p.param), `${id} has no slider ${p.param}`);
    });
  }

  it('looking does not change what is learned', () => {
    for (const id of Object.keys(FORMULAS)) {
      const [a, b] = [false, true].map((explain) => {
        const env = makeEnv('gridworld', 3);
        const agent = makeAgent(id, env, {}, 3);
        agent.explain = explain;
        new Trainer(env, agent, 3).runEpisodes(30);
        return agent.qValues();
      });
      assert.deepEqual(a, b, id);
    }
  });
});

describe('the code on the page', () => {
  const read = (file: string) => readFile(path.join(process.cwd(), 'src', 'rl', file), 'utf8');
  for (const id of LISTED) {
    it(id, async () => {
      const listing = (await listingOf(id, read))!;
      assert.ok(listing.run.length >= 2);
      for (const l of listing.lines) assert.ok(!/note|explain|lastUpdate/.test(l), l);
    });
  }
  it('is there for every table and every planner', () => {
    const wanted = ALGORITHMS.filter((a) => a.make && a.id !== 'mcts' && a.family !== 'deep').map((a) => a.id);
    assert.deepEqual([...LISTED].sort(), wanted.sort());
  });
});
