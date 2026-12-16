/**
 * Every algorithm the site knows, with what the UI needs to show it:
 * where it sits in the book, its hyperparameters (and slider ranges), and the
 * update rule. To add an algorithm: write the class, then add one entry here.
 * Lessons that wait for their class are in UPCOMING.
 */
import type { Agent, Params } from './agent';
import type { GridEnv } from './grid';
import { DynaQ } from './algorithms/dyna';
import { PolicyEvaluation, PolicyIteration, ValueIteration } from './algorithms/dp';
import { MonteCarloControl } from './algorithms/mc';
import { NStepSarsa } from './algorithms/nstep';
import { RandomAgent } from './algorithms/random';
import { ExpectedSarsa, QLearning, Sarsa } from './algorithms/td';

export type Kind = 'online' | 'planning' | 'bandit';

export interface ParamSpec {
  key: string;
  label: string;
  /** TeX symbol, e.g. \alpha. */
  symbol: string;
  min: number;
  max: number;
  step: number;
  default: number;
  hint: string;
  /** Logarithmic slider (tolerances). */
  log?: boolean;
}

export interface FamilyInfo {
  id: string;
  label: string;
  chapter: string;
  /** Its lessons have a page, but no algorithm to run yet (see UPCOMING). */
  soon?: boolean;
}

export const FAMILIES: FamilyInfo[] = [
  { id: 'bandits', label: 'Multi-armed bandits', chapter: 'S&B ch. 2' },
  { id: 'dp', label: 'Dynamic programming', chapter: 'S&B ch. 4' },
  { id: 'mc', label: 'Monte Carlo methods', chapter: 'S&B ch. 5' },
  { id: 'td', label: 'Temporal-difference learning', chapter: 'S&B ch. 6' },
  { id: 'nstep', label: 'n-step bootstrapping', chapter: 'S&B ch. 7' },
  { id: 'planning', label: 'Planning and learning', chapter: 'S&B ch. 8' },
  { id: 'deep', label: 'Deep reinforcement learning', chapter: 'S&B ch. 13 and research papers', soon: true },
  { id: 'marl', label: 'Multi-agent reinforcement learning', chapter: 'Research papers', soon: true },
];

/** What every lesson has, whether or not its algorithm runs yet. */
export interface LessonInfo {
  id: string;
  name: string;
  family: string;
  reference: string;
  /** One line under the name: what it is, not how to understand it (that is the card). */
  summary: string;
  /** The update rule, in TeX. */
  rule: string;
}

export interface AlgorithmInfo extends LessonInfo {
  kind: Kind;
  /** What one training step is called. */
  unit: string;
  params: ParamSpec[];
  /** Environment the page opens on. */
  defaultEnv: string;
  make?: (env: GridEnv, params: Params, seed?: number) => Agent;
}

const gamma = (d = 0.99): ParamSpec => ({
  key: 'gamma', label: 'discount', symbol: '\\gamma', min: 0, max: 1, step: 0.01, default: d,
  hint: 'How much a reward one step later is worth. Near 0: only the next reward matters.',
});
const alpha = (d = 0.1): ParamSpec => ({
  key: 'alpha', label: 'step size', symbol: '\\alpha', min: 0.01, max: 1, step: 0.01, default: d,
  hint: 'How far each update moves the estimate toward its target.',
});
const epsilon = (d = 0.1): ParamSpec => ({
  key: 'epsilon', label: 'exploration', symbol: '\\varepsilon', min: 0, max: 1, step: 0.01, default: d,
  hint: 'Probability of a random action instead of the best known one.',
});

const tabular =
  <T extends Agent>(Cls: new (nS: number, nA: number, p: Params, seed?: number) => T) =>
  (env: GridEnv, params: Params, seed?: number) =>
    new Cls(env.nStates, env.nActions, params, seed);
const planning =
  <T extends Agent>(Cls: new (env: GridEnv, p: Params, seed?: number) => T) =>
  (env: GridEnv, params: Params, seed?: number) =>
    new Cls(env, params, seed);

export const ALGORITHMS: AlgorithmInfo[] = [
  {
    id: 'bandits',
    name: 'k-armed bandits',
    family: 'bandits',
    reference: 'S&B 2.1-2.8',
    kind: 'bandit',
    unit: 'pull',
    summary: 'Ten slot machines, unknown payouts: epsilon-greedy, UCB and the gradient bandit.',
    rule: 'Q_{n+1} = Q_n + \\tfrac{1}{n}\\,\\big(R_n - Q_n\\big)',
    params: [],
    defaultEnv: '',
  },
  {
    id: 'policy_evaluation',
    name: 'Policy Evaluation',
    family: 'dp',
    reference: 'S&B 4.1',
    kind: 'planning',
    unit: 'sweep',
    summary: 'The value of every state under a fixed policy (here, moving at random), computed from the model.',
    rule: 'V(s) \\leftarrow \\sum_a \\pi(a\\mid s) \\sum_{s\',r} p(s\',r\\mid s,a)\\,\\big[r + \\gamma V(s\')\\big]',
    params: [gamma()],
    defaultEnv: 'gridworld',
    make: planning(PolicyEvaluation),
  },
  {
    id: 'policy_iteration',
    name: 'Policy Iteration',
    family: 'dp',
    reference: 'S&B 4.3',
    kind: 'planning',
    unit: 'iteration',
    summary: 'Evaluate the policy, make it greedy, repeat until it stops changing.',
    rule: '\\pi\'(s) = \\arg\\max_a \\sum_{s\',r} p(s\',r\\mid s,a)\\,\\big[r + \\gamma V_\\pi(s\')\\big]',
    params: [
      gamma(),
      {
        key: 'evalTol', label: 'evaluation tolerance', symbol: '\\theta', min: 1e-8, max: 1e-1, step: 1e-8, default: 1e-6,
        hint: 'Evaluation stops when no value changes by more than this.', log: true,
      },
    ],
    defaultEnv: 'frozenlake8',
    make: planning(PolicyIteration),
  },
  {
    id: 'value_iteration',
    name: 'Value Iteration',
    family: 'dp',
    reference: 'S&B 4.4',
    kind: 'planning',
    unit: 'sweep',
    summary: 'Apply the Bellman optimality backup to every state until the values stop moving.',
    rule: 'V(s) \\leftarrow \\max_a \\sum_{s\',r} p(s\',r\\mid s,a)\\,\\big[r + \\gamma V(s\')\\big]',
    params: [gamma()],
    defaultEnv: 'frozenlake8',
    make: planning(ValueIteration),
  },
  {
    id: 'mc_control',
    name: 'Monte Carlo Control',
    family: 'mc',
    reference: 'S&B 5.4',
    kind: 'online',
    unit: 'episode',
    summary: 'Play whole episodes, then move each value toward the return that really followed it.',
    rule: 'Q(S_t,A_t) \\leftarrow Q(S_t,A_t) + \\alpha\\,\\big[G_t - Q(S_t,A_t)\\big]',
    params: [gamma(), alpha(), epsilon()],
    defaultEnv: 'gridworld',
    make: tabular(MonteCarloControl),
  },
  {
    id: 'sarsa',
    name: 'SARSA',
    family: 'td',
    reference: 'S&B 6.4',
    kind: 'online',
    unit: 'episode',
    summary: 'On-policy TD control: learn from the action you will really take next.',
    rule: 'Q(S,A) \\leftarrow Q(S,A) + \\alpha\\,\\big[R + \\gamma Q(S\',A\') - Q(S,A)\\big]',
    params: [gamma(), alpha(0.5), epsilon()],
    defaultEnv: 'cliffwalking',
    make: tabular(Sarsa),
  },
  {
    id: 'q_learning',
    name: 'Q-learning',
    family: 'td',
    reference: 'S&B 6.5',
    kind: 'online',
    unit: 'episode',
    summary: 'Off-policy TD control: learn about the greedy policy while exploring.',
    rule: 'Q(S,A) \\leftarrow Q(S,A) + \\alpha\\,\\big[R + \\gamma \\max_a Q(S\',a) - Q(S,A)\\big]',
    params: [gamma(), alpha(0.5), epsilon()],
    defaultEnv: 'cliffwalking',
    make: tabular(QLearning),
  },
  {
    id: 'expected_sarsa',
    name: 'Expected SARSA',
    family: 'td',
    reference: 'S&B 6.6',
    kind: 'online',
    unit: 'episode',
    summary: 'Like SARSA, but averages over the next action instead of sampling it.',
    rule: 'Q(S,A) \\leftarrow Q(S,A) + \\alpha\\,\\Big[R + \\gamma \\sum_a \\pi(a\\mid S\')\\,Q(S\',a) - Q(S,A)\\Big]',
    params: [gamma(), alpha(0.5), epsilon()],
    defaultEnv: 'cliffwalking',
    make: tabular(ExpectedSarsa),
  },
  {
    id: 'n_step_sarsa',
    name: 'n-step SARSA',
    family: 'nstep',
    reference: 'S&B 7.2',
    kind: 'online',
    unit: 'episode',
    summary: 'Look n rewards ahead before trusting the estimate: between SARSA and Monte Carlo.',
    rule: 'G_{t:t+n} = \\sum_{i=1}^{n} \\gamma^{i-1} R_{t+i} + \\gamma^n Q(S_{t+n},A_{t+n})',
    params: [
      gamma(),
      alpha(),
      epsilon(),
      { key: 'n', label: 'steps', symbol: 'n', min: 1, max: 32, step: 1, default: 4, hint: 'Rewards summed before bootstrapping. n = 1 is SARSA.' },
    ],
    defaultEnv: 'gridworld',
    make: tabular(NStepSarsa),
  },
  {
    id: 'dyna_q',
    name: 'Dyna-Q',
    family: 'planning',
    reference: 'S&B 8.2',
    kind: 'online',
    unit: 'episode',
    summary: 'Q-learning that remembers what happened and replays it to learn more from each step.',
    rule: '\\text{real step} \\to \\text{model}(S,A) \\leftarrow (R,S\') \\to n \\times \\text{replayed Q-learning updates}',
    params: [
      gamma(0.95),
      alpha(),
      epsilon(),
      {
        key: 'planningSteps', label: 'planning steps', symbol: 'n', min: 0, max: 100, step: 1, default: 10,
        hint: 'Replayed updates per real step. 0 is plain Q-learning.',
      },
    ],
    defaultEnv: 'gridworld',
    make: tabular(DynaQ),
  },
];

/**
 * Lessons whose algorithm is not written yet: the page shows the rule and the
 * explanation, without a lab. Once the class exists, move the entry to
 * ALGORITHMS (and drop `soon` from the family when it is the last one).
 */
export const UPCOMING: LessonInfo[] = [
  {
    id: 'dqn',
    name: 'DQN',
    family: 'deep',
    reference: 'Mnih et al. 2015',
    summary: 'Q-learning with a neural network, a replay buffer and a target network.',
    rule: '\\mathcal{L}(\\theta) = \\mathbb{E}_{(s,a,r,s\')\\sim\\mathcal{D}}\\Big[\\big(r + \\gamma \\max_{a\'} Q(s\',a\';\\theta^-) - Q(s,a;\\theta)\\big)^2\\Big]',
  },
  {
    id: 'reinforce',
    name: 'REINFORCE',
    family: 'deep',
    reference: 'S&B 13.3',
    summary: 'Monte Carlo policy gradient: make the actions of good episodes more likely.',
    rule: '\\theta \\leftarrow \\theta + \\alpha\\,\\gamma^t\\, G_t\\, \\nabla_\\theta \\ln \\pi(A_t\\mid S_t,\\theta)',
  },
  {
    id: 'a2c',
    name: 'A2C',
    family: 'deep',
    reference: 'Mnih et al. 2016',
    summary: 'Advantage actor-critic: a learned value function judges the actions of the policy.',
    rule: '\\begin{aligned}\\hat{A}_t &= R_{t+1} + \\gamma V(S_{t+1};w) - V(S_t;w) \\\\ \\theta &\\leftarrow \\theta + \\alpha\\, \\hat{A}_t\\, \\nabla_\\theta \\ln \\pi(A_t\\mid S_t,\\theta)\\end{aligned}',
  },
  {
    id: 'ppo',
    name: 'PPO',
    family: 'deep',
    reference: 'Schulman et al. 2017',
    summary: 'Policy gradient that reuses each batch, with a clip on how far the policy can move.',
    rule: '\\begin{aligned}L(\\theta) &= \\mathbb{E}_t\\Big[\\min\\big(\\rho_t \\hat{A}_t,\\ \\text{clip}(\\rho_t, 1-\\epsilon, 1+\\epsilon)\\,\\hat{A}_t\\big)\\Big] \\\\ \\rho_t &= \\tfrac{\\pi_\\theta(a_t\\mid s_t)}{\\pi_{\\text{old}}(a_t\\mid s_t)}\\end{aligned}',
  },
  {
    id: 'independent_learners',
    name: 'Independent learners',
    family: 'marl',
    reference: 'Tan 1993',
    summary: 'Every agent runs its own Q-learning and treats the others as part of the world.',
    rule: '\\begin{aligned}Q_i(o_i,a_i) &\\leftarrow Q_i(o_i,a_i) \\\\ &+ \\alpha\\,\\big[r_i + \\gamma \\max_{a\'} Q_i(o_i\',a\') - Q_i(o_i,a_i)\\big]\\end{aligned}',
  },
  {
    id: 'centralised_critics',
    name: 'Centralised critics',
    family: 'marl',
    reference: 'Lowe et al. 2017',
    summary: 'Critics that see every agent while training; policies that act on their own observation.',
    rule: '\\nabla_{\\theta_i} J = \\mathbb{E}\\big[\\nabla_{\\theta_i} \\log \\pi_i(a_i\\mid o_i)\\, Q_i^{\\pi}(\\mathbf{x}, a_1, \\dots, a_N)\\big]',
  },
  {
    id: 'value_decomposition',
    name: 'Value decomposition',
    family: 'marl',
    reference: 'Sunehag et al. 2018',
    summary: 'One value for the team, learned as the sum of one value per agent.',
    rule: '\\begin{aligned}\\mathcal{L} &= \\big(r + \\gamma \\max_{\\mathbf{a}\'} Q_{\\text{tot}}(\\boldsymbol{\\tau}\',\\mathbf{a}\') - Q_{\\text{tot}}(\\boldsymbol{\\tau},\\mathbf{a})\\big)^2 \\\\ Q_{\\text{tot}} &= \\textstyle\\sum_i Q_i(\\tau_i,a_i)\\end{aligned}',
  },
];

/** Every page of the course, in order. */
export const LESSONS: LessonInfo[] = [...ALGORITHMS, ...UPCOMING];

/** Not a lesson of its own: the baseline you can compare any agent with. */
export const RANDOM_BASELINE: AlgorithmInfo = {
  id: 'random',
  name: 'Random',
  family: 'baseline',
  reference: 'baseline',
  kind: 'online',
  unit: 'episode',
  summary: 'Moves at random. Every learning curve should beat it.',
  rule: 'A \\sim \\text{Uniform}(\\mathcal{A})',
  params: [],
  defaultEnv: 'gridworld',
  make: tabular(RandomAgent),
};

export const getAlgorithm = (id: string) => ALGORITHMS.find((a) => a.id === id) ?? (id === 'random' ? RANDOM_BASELINE : undefined);

export const defaultParams = (info: AlgorithmInfo): Params =>
  Object.fromEntries(info.params.map((p) => [p.key, p.default]));

export function makeAgent(id: string, env: GridEnv, params?: Params, seed?: number): Agent {
  const info = getAlgorithm(id);
  if (!info?.make) throw new Error(`'${id}' is not a grid algorithm.`);
  return info.make(env, { ...defaultParams(info), ...params }, seed);
}
