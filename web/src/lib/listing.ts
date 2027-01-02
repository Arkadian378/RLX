/**
 * The code of an algorithm, cut out of its source file, with the lines that run at every
 * step and the numbers each one works with. It is read when the site is built, so what
 * the page shows is what the page runs; only the lines that keep the numbers for the
 * formula (`note`) are left out.
 */
export interface Listing {
  file: string;
  lines: string[];
  /** In the order they run: a line, and the name of the number it computes (Update.n). */
  run: { line: number; shows?: string }[];
}

interface Cut {
  /** In src/rl/algorithms/, or in src/rl/ when it starts with a slash. */
  file: string;
  cls: string;
  methods: string[];
}
interface Plan {
  cuts: Cut[];
  /** The start of each line that runs, in order, with what it computes. */
  run: [starts: string, shows?: string][];
}

const UPDATE: [string, string?][] = [['const future', 'future'], ['const target', 'target'], ['this.Q[s][a] +=', 'to']];
const qUpdate: Cut = { file: 'td.ts', cls: 'QLearning', methods: ['update'] };

const PLANS: Record<string, Plan> = {
  policy_evaluation: { cuts: [{ file: 'dp.ts', cls: 'PolicyEvaluation', methods: ['evaluationSweep'] }, { file: '/agent.ts', cls: 'PlanningAgent', methods: ['qFromV'] }], run: [['const Q'], ['for (const o of outcomes)'], ['const next'], ['this.V = next']] },
  policy_iteration: { cuts: [{ file: 'dp.ts', cls: 'PolicyIteration', methods: ['planStep'] }], run: [['delta = this.evaluationSweep()'], ['const next'], ['const stable'], ['this.pi = next']] },
  value_iteration: { cuts: [{ file: 'dp.ts', cls: 'ValueIteration', methods: ['planStep'] }, { file: '/agent.ts', cls: 'PlanningAgent', methods: ['qFromV'] }], run: [['const Q'], ['for (const o of outcomes)'], ['const next'], ['this.V = next'], ['this.pi = greedyPolicy']] },
  mc_control: { cuts: [{ file: 'mc.ts', cls: 'MonteCarloControl', methods: ['observe', 'endEpisode'] }], run: [['G = this.gamma', 'target'], ['this.Q[s][a] +=', 'to']] },
  off_policy_mc: { cuts: [{ file: 'off_policy.ts', cls: 'OffPolicyMC', methods: ['observe', 'endEpisode'] }], run: [['G = this.gamma', 'target'], ['this.C[s][a] += W', 'weight'], ['const step', 'alpha'], ['this.Q[s][a] +=', 'to'], ['if (a !== this.target(s))']] },
  sarsa: { cuts: [{ file: 'td.ts', cls: 'Sarsa', methods: ['observe', 'choose'] }], run: [['return (this.nextAction'], ...UPDATE] },
  q_learning: { cuts: [{ file: 'td.ts', cls: 'QLearning', methods: ['observe', 'update'] }], run: [['this.update('], ...UPDATE] },
  expected_sarsa: { cuts: [{ file: 'td.ts', cls: 'ExpectedSarsa', methods: ['observe'] }], run: [['const probs'], ['for (let b = 0', 'future'], ['const target', 'target'], ['this.Q[s][a] +=', 'to']] },
  double_q_learning: { cuts: [{ file: 'td.ts', cls: 'DoubleQLearning', methods: ['observe'] }], run: [['const coin', 'coin'], ['const best'], ['const future', 'future'], ['const target', 'target'], ['learner[s][a] +=', 'to'], ['this.Q[s][a] =']] },
  n_step_sarsa: { cuts: [{ file: 'nstep.ts', cls: 'NStepSarsa', methods: ['observe', 'updateOldest'] }], run: [['this.buffer.push'], ['while (this.buffer.length'], ['G += discount * t.reward'], ['const future', 'future'], ['G += discount * future', 'target'], ['this.Q[s][a] +=', 'to']] },
  dyna_q: { cuts: [{ file: 'dyna.ts', cls: 'DynaQ', methods: ['observe'] }, qUpdate], run: [['this.update(t.state'], ...UPDATE, ['this.remember(t)'], ['this.update(m.s']] },
  dyna_q_plus: { cuts: [{ file: 'dyna.ts', cls: 'DynaQ', methods: ['observe'] }, qUpdate, { file: 'dyna.ts', cls: 'DynaQPlus', methods: ['bonus'] }], run: [['this.update(t.state'], ...UPDATE, ['this.remember(t)'], ['this.update(m.s'], ['return this.params.kappa']] },
  prioritized_sweeping: { cuts: [{ file: 'sweeping.ts', cls: 'PrioritizedSweeping', methods: ['observe', 'consider'] }, qUpdate], run: [['const key = this.remember(t)'], ['const P'], ['const first'], ...UPDATE, ['for (const before of']] },
  sarsa_lambda: { cuts: [{ file: 'traces.ts', cls: 'SarsaLambda', methods: ['observe', 'learn'] }], run: [['const future', 'future'], ['const delta', 'delta'], ['E[s][a] = this.params.replacing', 'trace'], ['Q[si][ai] +=', 'to'], ['E[si][ai] *= fade']] },
  q_lambda: { cuts: [{ file: 'traces.ts', cls: 'SarsaLambda', methods: ['observe', 'learn'] }, { file: 'traces.ts', cls: 'WatkinsQ', methods: ['future', 'cuts'] }], run: [['const future', 'future'], ['return Math.max', 'future'], ['const delta', 'delta'], ['E[s][a] = this.params.replacing', 'trace'], ['Q[si][ai] +=', 'to'], ['E[si][ai] *= fade'], ['return this.Q[s2][a2] <'], ['if (a2 !== null && this.cuts']] },
};

export const LISTED = Object.keys(PLANS);

/** The lines of a method, from its comment to its closing brace. */
function cut(source: string, cls: string, method: string): string[] {
  const all = source.split('\n');
  const start = all.findIndex((l) => new RegExp(`class ${cls}\\b`).test(l));
  const head = all.findIndex((l, i) => i > start && new RegExp(`^  (?:(?:protected|private|public) )?${method}\\(`).test(l));
  const end = all.findIndex((l, i) => i > head && l === '  }');
  if (start < 0 || head < 0 || end < 0) throw new Error(`listing: ${cls}.${method} is not there`);
  const lines = all.slice(head, end + 1);
  return lines.filter((l) => !/this\.note\(|this\.before = /.test(l)).map((l) => l.slice(2));
}

/** `read` gives the text of a file of src/rl. */
export async function listingOf(id: string, read: (file: string) => Promise<string>): Promise<Listing | null> {
  const plan = PLANS[id];
  if (!plan) return null;
  const pathOf = (file: string) => (file.startsWith('/') ? file.slice(1) : `algorithms/${file}`);
  const lines: string[] = [];
  for (const { file, cls, methods } of plan.cuts) {
    const source = await read(pathOf(file));
    if (lines.length) lines.push('');
    lines.push(`class ${cls}`);
    for (const m of methods) lines.push(...cut(source, cls, m).map((l) => `  ${l}`));
  }
  const run = plan.run.map(([starts, shows]) => {
    const line = lines.findIndex((l) => l.trim().startsWith(starts));
    if (line < 0) throw new Error(`listing of ${id}: no line starts with "${starts}"`);
    return { line, shows };
  });
  return { file: `web/src/rl/${pathOf(plan.cuts[0].file)}`, lines, run };
}
