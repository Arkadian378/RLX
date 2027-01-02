/**
 * The update rules written as pieces, so that the lab can put under each piece the
 * number it has in the last step. formulas.test.ts computes every rule from its pieces
 * and checks that it gives what the agent really stored.
 */
export interface Piece {
  tex: string;
  /** Its name among the numbers of an update (Update.n). Without one it is only a sign. */
  value?: string;
  /** The slider that sets it. */
  param?: string;
  /** The cell it speaks of. */
  cell?: 'state' | 'next';
  /** The rewards of the update, one by one, discounted and summed. */
  sum?: boolean;
}

const sign = (tex: string): Piece => ({ tex });
const ALPHA: Piece = { tex: '\\alpha', value: 'alpha', param: 'alpha' };
const GAMMA: Piece = { tex: '\\gamma', value: 'gamma', param: 'gamma' };
const R: Piece = { tex: 'R', value: 'reward' };
const open = sign('\\big[');
const close = sign('\\big]');

/** Q <- Q + alpha [R + gamma * future - Q], with the guess of the future that each method makes. */
const oneStep = (future: string, q = 'Q(S,A)'): Piece[] => [
  { tex: q, value: 'to', cell: 'state' }, sign('\\leftarrow'), { tex: q, value: 'from', cell: 'state' }, sign('+'), ALPHA,
  open, R, sign('+'), GAMMA, { tex: future, value: 'future', cell: 'next' }, sign('-'), { tex: q, value: 'from', cell: 'state' }, close,
];
/** The same, toward a return that is already summed. */
const toward = (G: string, step: Piece = ALPHA): Piece[] => [
  { tex: 'Q(S_t,A_t)', value: 'to', cell: 'state' }, sign('\\leftarrow'), { tex: 'Q(S_t,A_t)', value: 'from', cell: 'state' }, sign('+'), step,
  open, { tex: G, value: 'target' }, sign('-'), { tex: 'Q(S_t,A_t)', value: 'from', cell: 'state' }, close,
];
const traced = (future: string): Piece[][] => [
  [{ tex: '\\delta', value: 'delta' }, sign('='), R, sign('+'), GAMMA, { tex: future, value: 'future', cell: 'next' }, sign('-'), { tex: 'Q(S,A)', value: 'from', cell: 'state' }],
  [{ tex: 'Q(S,A)', value: 'to', cell: 'state' }, sign('\\leftarrow'), { tex: 'Q(S,A)', value: 'from', cell: 'state' }, sign('+'), ALPHA, { tex: '\\delta', value: 'delta' }, { tex: 'E(S,A)', value: 'trace' }],
];
const MAX = "\\max_a Q(S',a)";

/** One or two lines for each method that learns a table. */
export const FORMULAS: Record<string, Piece[][]> = {
  mc_control: [[{ tex: 'G_t', value: 'target' }, sign('='), { tex: '', sum: true }], toward('G_t')],
  off_policy_mc: [[{ tex: 'G_t', value: 'target' }, sign('='), { tex: '', sum: true }], toward('G_t', { tex: '\\tfrac{W}{C(S_t,A_t)}', value: 'alpha' })],
  sarsa: [oneStep("Q(S',A')")],
  q_learning: [oneStep(MAX)],
  expected_sarsa: [oneStep("\\textstyle\\sum_a \\pi(a\\mid S')\\,Q(S',a)")],
  double_q_learning: [oneStep("Q_2\\big(S',\\arg\\max_a Q_1(S',a)\\big)", 'Q_1(S,A)')],
  n_step_sarsa: [[{ tex: 'G', value: 'target' }, sign('='), { tex: '', sum: true }], toward('G')],
  dyna_q: [oneStep(MAX)],
  dyna_q_plus: [oneStep(MAX)],
  prioritized_sweeping: [oneStep(MAX)],
  sarsa_lambda: traced("Q(S',A')"),
  q_lambda: traced(MAX),
};

/** What the formula does not say about a step, in a few words. */
export function aside(id: string, n: Record<string, number>, params: Record<string, number>): string | null {
  if (id === 'double_q_learning') return n.coin === 0 ? 'The coin chose the first table to learn: Q₁ is the first, Q₂ the second.' : 'The coin chose the second table to learn: here Q₁ is the second, Q₂ the first.';
  if (id === 'dyna_q' || id === 'dyna_q_plus') return `This is the real step. Then the same rule on ${Math.round(params.planningSteps)} remembered ones.`;
  if (id === 'prioritized_sweeping') return 'The first pair out of the queue: it may not be the one just taken.';
  if (id === 'sarsa_lambda' || id === 'q_lambda') return `The same δ teaches every pair with a trace: ${n.pairs} in this step.`;
  if (id === 'mc_control') return 'The last pair of the episode that has just ended. The others are updated in the same way, going backwards.';
  if (id === 'off_policy_mc') return `The last pair of the episode, with weight ${n.weight}. Going backwards, the update stops at the first action the target would not take.`;
  return null;
}

/** What to wait for, when a step has no update. */
export const waiting = (id: string): string =>
  id === 'mc_control' || id === 'off_policy_mc' ? 'No update yet: it waits for the end of the episode.' : id === 'n_step_sarsa' ? 'No update yet: it waits for n rewards.' : id === 'prioritized_sweeping' ? 'Nothing was wrong enough to be updated in this step.' : 'No update in this step.';
