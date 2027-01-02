/**
 * Every algorithm the site knows, with what the UI needs to show it:
 * where it sits in the book, its hyperparameters (and slider ranges), and the
 * update rule. To add an algorithm: write the class, then add one entry here.
 * Lessons that wait for their class are in UPCOMING.
 */
import type { Agent, Params } from './agent';
import type { ControlAgent, ControlEnv } from './control';
import type { GridEnv } from './grid';
import type { TeamAgent, TeamEnv } from './team';
import { A2C } from './algorithms/a2c';
import { DQN, DoubleDQN } from './algorithms/dqn';
import { DynaQ, DynaQPlus } from './algorithms/dyna';
import { PolicyEvaluation, PolicyIteration, ValueIteration } from './algorithms/dp';
import { GaussianPPO } from './algorithms/gaussian_ppo';
import { IndependentQLearning } from './algorithms/iql';
import { MAPPO } from './algorithms/mappo';
import { MonteCarloControl } from './algorithms/mc';
import { MCTS } from './algorithms/mcts';
import { NStepSarsa } from './algorithms/nstep';
import { OffPolicyMC } from './algorithms/off_policy';
import { MuZero } from './algorithms/muzero';
import { PPO } from './algorithms/ppo';
import { QMIX } from './algorithms/qmix';
import { SemiGradientSarsa } from './algorithms/semi_gradient';
import { PrioritizedSweeping } from './algorithms/sweeping';
import { RandomAgent } from './algorithms/random';
import { Reinforce } from './algorithms/reinforce';
import { SAC } from './algorithms/sac';
import { SelfPlay } from './algorithms/self_play';
import { DoubleQLearning, ExpectedSarsa, QLearning, Sarsa } from './algorithms/td';
import { SarsaLambda, WatkinsQ } from './algorithms/traces';
import { VDN } from './algorithms/vdn';

/** `team`: several agents learning in the same world (see team.ts). `control`: only for continuous worlds (control.ts). `matrix`: a duel over tables of payoffs (matrix.ts). `mdp`, `prediction` and `triad`: lessons with a lab of their own, and no control. */
export type Kind = 'online' | 'planning' | 'bandit' | 'team' | 'control' | 'matrix' | 'mdp' | 'prediction' | 'triad';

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
  /** Logarithmic slider (tolerances, learning rates). */
  log?: boolean;
  /** The agent has to be built again when it changes: it decides the shape of what it learns with. */
  rebuild?: boolean;
  /** Step of a logarithmic slider, in powers of ten (1 by default). */
  logStep?: number;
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
  { id: 'mdp', label: 'Markov decision processes', chapter: 'S&B ch. 3' },
  { id: 'dp', label: 'Dynamic programming', chapter: 'S&B ch. 4' },
  { id: 'mc', label: 'Monte Carlo methods', chapter: 'S&B ch. 5' },
  { id: 'td', label: 'Temporal-difference learning', chapter: 'S&B ch. 6' },
  { id: 'nstep', label: 'n-step bootstrapping', chapter: 'S&B ch. 7' },
  { id: 'planning', label: 'Planning and learning', chapter: 'S&B ch. 8' },
  { id: 'approx', label: 'Function approximation', chapter: 'S&B ch. 9 to 11' },
  { id: 'traces', label: 'Eligibility traces', chapter: 'S&B ch. 12' },
  { id: 'deep', label: 'Deep reinforcement learning', chapter: 'S&B ch. 13 and research papers' },
  { id: 'marl', label: 'Multi-agent reinforcement learning', chapter: 'Research papers' },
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
  /** For continuous worlds: how to make it, and the parameters that suit them better than the usual ones. */
  control?: {
    make: (env: ControlEnv, params: Params, seed?: number) => ControlAgent;
    params?: Params;
    /** For some worlds in particular. */
    worlds?: Record<string, Params>;
    defaultEnv: string;
    /** Its actions are numbers, how hard to push: it lives only where there is one push (ControlEnv.steers). */
    continuous?: boolean;
  };
  /** For the `team` kind, instead of `make`. */
  makeTeam?: (env: TeamEnv, params: Params, seed?: number) => TeamAgent;
  /** Whether it can be among hunters and prey (chase.ts), where there is no common reward: `only` there, or there `too`. */
  chase?: 'only' | 'too';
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

const traceParams = (a: number): ParamSpec[] => [
  gamma(),
  alpha(a),
  epsilon(),
  { key: 'lambda', label: 'trace decay', symbol: '\\lambda', min: 0, max: 1, step: 0.01, default: 0.9, hint: 'How slowly the trace fades. 0: only the last action learns. 1: the whole episode does.' },
  { key: 'replacing', label: 'replacing traces', symbol: 'E', min: 0, max: 1, step: 1, default: 1, hint: '1: taking an action again sets its trace back to 1. 0: it adds up.' },
];
const planningSteps = (d: number): ParamSpec => ({
  key: 'planningSteps', label: 'planning steps', symbol: 'n', min: 0, max: 100, step: 1, default: d,
  hint: 'Replayed updates per real step. 0 is plain Q-learning.',
});

const lr = (d = 1e-3): ParamSpec => ({
  key: 'lr', label: 'learning rate', symbol: '\\alpha', min: 1e-5, max: 1e-1, step: 1e-5, default: d, log: true, logStep: 0.25,
  hint: 'Size of each step of gradient descent on the network weights.',
});
const batch: ParamSpec = {
  key: 'batch', label: 'batch size', symbol: '|\\mathcal{B}|', min: 4, max: 64, step: 4, default: 32,
  hint: 'Past steps drawn from the replay buffer for every update.',
};
const targetEvery = (d: number): ParamSpec => ({
  key: 'targetEvery', label: 'target update', symbol: 'C', min: 1, max: 1000, step: 1, default: d,
  hint: 'Updates between two copies of the weights into the target network. 1: practically no target network.',
});
const entropy = (d = 0.01): ParamSpec => ({
  key: 'entropy', label: 'entropy bonus', symbol: '\\beta', min: 0, max: 0.2, step: 0.005, default: d,
  hint: 'Reward for staying random. Higher: explores longer, settles later.',
});
const ppoParams = (d: { lr: number; horizon: number; entropy: number; gamma: number }): ParamSpec[] => [
  gamma(d.gamma),
  lr(d.lr),
  {
    key: 'clip', label: 'clip range', symbol: '\\epsilon', min: 0.05, max: 1, step: 0.05, default: 0.2,
    hint: 'How far the new policy may move from the one that collected the batch.',
  },
  {
    key: 'lambda', label: 'GAE', symbol: '\\lambda', min: 0, max: 1, step: 0.01, default: 0.95,
    hint: '0 trusts the critic after one step; 1 waits for the real return.',
  },
  { key: 'epochs', label: 'epochs', symbol: 'K', min: 1, max: 12, step: 1, default: 4, hint: 'Times each batch is reused before it is thrown away.' },
  { key: 'horizon', label: 'batch length', symbol: 'T', min: 32, max: 1024, step: 32, default: d.horizon, hint: 'Steps collected before every update.' },
  entropy(d.entropy),
];

const tabular =
  <T extends Agent>(Cls: new (nS: number, nA: number, p: Params, seed?: number) => T) =>
  (env: GridEnv, params: Params, seed?: number) =>
    new Cls(env.nStates, env.nActions, params, seed);
/** For the agents that need the world itself: planners read its model, networks only its size. */
const onGrid =
  <T extends Agent>(Cls: new (env: GridEnv, p: Params, seed?: number) => T) =>
  (env: GridEnv, params: Params, seed?: number) =>
    new Cls(env, params, seed);

/** The deep agents live on a grid and in continuous worlds alike. */
const inControl =
  <T extends ControlAgent>(Cls: new (env: ControlEnv, p: Params, seed?: number) => T) =>
  (env: ControlEnv, params: Params, seed?: number) =>
    new Cls(env, params, seed);

const team =
  <T extends TeamAgent>(Cls: new (env: TeamEnv, p: Params, seed?: number) => T) =>
  (env: TeamEnv, params: Params, seed?: number) =>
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
    id: 'mdp',
    name: 'Values and the Bellman equation',
    family: 'mdp',
    reference: 'S&B 3.1-3.8',
    kind: 'mdp',
    unit: 'sweep',
    summary: 'States, actions, rewards, and the one equation that ties the value of a state to the values next to it.',
    rule: 'v_*(s) = \\max_a \\sum_{s\',r} p(s\',r\\mid s,a)\\,\\big[r + \\gamma v_*(s\')\\big]',
    params: [{ ...gamma(0.9) }],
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
    make: onGrid(PolicyEvaluation),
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
    make: onGrid(PolicyIteration),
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
    make: onGrid(ValueIteration),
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
    id: 'off_policy_mc',
    name: 'Off-policy Monte Carlo',
    family: 'mc',
    reference: 'S&B 5.5-5.7',
    kind: 'online',
    unit: 'episode',
    summary: 'Learn about one policy from the episodes of another, by weighing how likely each one was.',
    rule: '\\begin{aligned}\\rho &= \\prod_{k=t}^{T-1} \\frac{\\pi(A_k\\mid S_k)}{b(A_k\\mid S_k)} \\\\ \\underbrace{V = \\frac{\\sum \\rho\\,G}{n}}_{\\text{ordinary}} &\\qquad \\underbrace{V = \\frac{\\sum \\rho\\,G}{\\sum \\rho}}_{\\text{weighted}}\\end{aligned}',
    params: [gamma(), { ...epsilon(0.3), min: 0.01, hint: 'Probability of a random action of the behaviour. The target never explores.' }],
    defaultEnv: 'gridworld',
    make: tabular(OffPolicyMC),
  },
  {
    id: 'td_prediction',
    name: 'TD(0) against Monte Carlo',
    family: 'td',
    reference: 'S&B 6.1-6.3',
    kind: 'prediction',
    unit: 'episode',
    summary: 'Two ways to learn the value of a state from experience: wait for the end, or learn from the next guess.',
    rule: '\\begin{aligned}\\text{TD(0)}\\quad & V(S_t) \\leftarrow V(S_t) + \\alpha\\,\\big[R_{t+1} + \\gamma V(S_{t+1}) - V(S_t)\\big] \\\\ \\text{MC}\\quad & V(S_t) \\leftarrow V(S_t) + \\alpha\\,\\big[G_t - V(S_t)\\big]\\end{aligned}',
    params: [],
    defaultEnv: '',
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
    id: 'double_q_learning',
    name: 'Double Q-learning',
    family: 'td',
    reference: 'S&B 6.7',
    kind: 'online',
    unit: 'episode',
    summary: 'Two tables that check each other: one picks the best action, the other says what it is worth.',
    rule: '\\begin{aligned}y &= R + \\gamma\\, Q_2\\big(S\', \\arg\\max_a Q_1(S\',a)\\big) \\\\ Q_1(S,A) &\\leftarrow Q_1(S,A) + \\alpha\\,\\big[y - Q_1(S,A)\\big]\\end{aligned}',
    params: [gamma(), alpha(0.5), epsilon()],
    defaultEnv: 'cliffwalking',
    make: tabular(DoubleQLearning),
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
      planningSteps(10),
    ],
    defaultEnv: 'gridworld',
    make: tabular(DynaQ),
  },
  {
    id: 'dyna_q_plus',
    name: 'Dyna-Q+',
    family: 'planning',
    reference: 'S&B 8.3',
    kind: 'online',
    unit: 'episode',
    summary: 'Dyna-Q with curiosity: what has not been tried for a long time is worth trying again.',
    rule: '\\text{replayed reward} = r + \\kappa\\sqrt{\\tau(s,a)}',
    params: [
      gamma(0.95),
      alpha(0.5),
      epsilon(),
      planningSteps(20),
      { key: 'kappa', label: 'curiosity', symbol: '\\kappa', min: 0, max: 0.01, step: 0.0001, default: 0.0005, hint: 'Bonus for the time since a pair was last tried. 0 is Dyna-Q.' },
    ],
    defaultEnv: 'shortcut',
    make: tabular(DynaQPlus),
  },
  {
    id: 'prioritized_sweeping',
    name: 'Prioritized sweeping',
    family: 'planning',
    reference: 'S&B 8.4',
    kind: 'online',
    unit: 'episode',
    summary: 'Replay first what is most wrong, then whatever leads to it: good news runs backwards.',
    rule: 'P = \\big|\\,r + \\gamma \\max_a Q(s\',a) - Q(s,a)\\,\\big| > \\theta \\;\\Rightarrow\\; \\text{queue } (s,a) \\text{ with priority } P',
    params: [
      gamma(0.95),
      alpha(0.5),
      epsilon(),
      planningSteps(10),
      { key: 'theta', label: 'threshold', symbol: '\\theta', min: 1e-5, max: 1, step: 1e-5, default: 1e-3, log: true, hint: 'Errors smaller than this are not worth an update.' },
    ],
    defaultEnv: 'gridworld',
    make: tabular(PrioritizedSweeping),
  },
  {
    id: 'mcts',
    name: 'Monte Carlo Tree Search',
    family: 'planning',
    reference: 'S&B 8.11',
    kind: 'online',
    unit: 'episode',
    summary: 'No learning in advance: before every move, imagine many futures and grow a tree of the best ones.',
    rule: 'A = \\arg\\max_a \\Big[\\,Q(n,a) + c\\,\\sqrt{\\tfrac{\\ln N(n)}{N(n,a)}}\\;\\Big]',
    params: [
      gamma(0.95),
      { key: 'simulations', label: 'simulations', symbol: 'n', min: 1, max: 1000, step: 1, default: 200, hint: 'Futures imagined before every move.' },
      { key: 'c', label: 'exploration', symbol: 'c', min: 0, max: 3, step: 0.05, default: 0.7, hint: 'Weight of the bonus for branches looked at little. 0: only follow what looks good now.' },
    ],
    defaultEnv: 'gridworld',
    make: onGrid(MCTS),
  },
  {
    id: 'semi_gradient_sarsa',
    name: 'Semi-gradient SARSA',
    family: 'approx',
    reference: 'S&B 10.1',
    kind: 'control',
    unit: 'episode',
    summary: 'SARSA where no table fits: overlapping grids of tiles share what they learn between similar states.',
    rule: '\\mathbf{w} \\leftarrow \\mathbf{w} + \\alpha\\,\\big[R + \\gamma\\,\\hat q(S\',A\',\\mathbf{w}) - \\hat q(S,A,\\mathbf{w})\\big]\\,\\nabla \\hat q(S,A,\\mathbf{w})',
    params: [
      gamma(1),
      alpha(0.3),
      { ...epsilon(0), max: 0.5 },
      { key: 'lambda', label: 'trace decay', symbol: '\\lambda', min: 0, max: 1, step: 0.01, default: 0, hint: 'Above 0, the tiles seen lately learn from every step too.' },
      { key: 'tilings', label: 'tilings', symbol: 'm', min: 1, max: 16, step: 1, default: 8, rebuild: true, hint: 'Grids laid over each other. More: finer differences between states.' },
      { key: 'bins', label: 'tiles per side', symbol: 'b', min: 2, max: 12, step: 1, default: 8, rebuild: true, hint: 'Size of the tiles. Fewer, larger tiles: learning spreads further, details are lost.' },
    ],
    defaultEnv: 'mountaincar',
    control: {
      make: inControl(SemiGradientSarsa),
      defaultEnv: 'mountaincar',
      worlds: { cartpole: { epsilon: 0.05, bins: 6 }, pendulum: { gamma: 0.98, epsilon: 0.05 }, acrobot: { bins: 6 }, rocket: { bins: 4, gamma: 0.99, epsilon: 0.05 } },
    },
  },
  {
    id: 'deadly_triad',
    name: 'The deadly triad',
    family: 'approx',
    reference: 'S&B 11.2-11.7',
    kind: 'triad',
    unit: 'step',
    summary: 'Approximation, bootstrapping, off-policy: fine in pairs, together they send the values to infinity.',
    rule: '\\mathbf{w} \\leftarrow \\mathbf{w} + \\alpha\\,\\rho\\,\\big[R + \\gamma\\,\\hat v(S\',\\mathbf{w}) - \\hat v(S,\\mathbf{w})\\big]\\,\\nabla \\hat v(S,\\mathbf{w})',
    params: [
      { ...gamma(0.99), min: 0.5, hint: 'How much the next guess weighs in the target. The lower, the weaker the loop.' },
      { ...alpha(0.01), min: 0.001, max: 0.03, step: 0.001, hint: 'How far each step moves the weights.' },
      { key: 'beta', label: 'step size of the correction', symbol: '\\beta', min: 0.005, max: 0.1, step: 0.005, default: 0.05, hint: 'For TDC: how fast the second weights learn.' },
    ],
    defaultEnv: '',
  },
  {
    id: 'sarsa_lambda',
    name: 'SARSA(λ)',
    family: 'traces',
    reference: 'S&B 12.7',
    kind: 'online',
    unit: 'episode',
    summary: 'Every step leaves a fading trace, and each new reward teaches the whole trail behind the agent.',
    rule: '\\begin{aligned}\\delta &= R + \\gamma Q(S\',A\') - Q(S,A) \\\\ Q(s,a) &\\leftarrow Q(s,a) + \\alpha\\,\\delta\\,E(s,a) \\quad E(s,a) \\leftarrow \\gamma\\lambda\\,E(s,a)\\end{aligned}',
    params: traceParams(0.2),
    defaultEnv: 'gridworld',
    make: tabular(SarsaLambda),
  },
  {
    id: 'q_lambda',
    name: 'Q(λ)',
    family: 'traces',
    reference: 'S&B 12.10',
    kind: 'online',
    unit: 'episode',
    summary: 'Watkins: traces for Q-learning, cut every time the agent explores.',
    rule: '\\begin{aligned}\\delta &= R + \\gamma \\max_a Q(S\',a) - Q(S,A) \\\\ E(s,a) &\\leftarrow \\begin{cases}\\gamma\\lambda\\,E(s,a) & \\text{if } A\' \\text{ is greedy} \\\\ 0 & \\text{otherwise}\\end{cases}\\end{aligned}',
    params: traceParams(0.2),
    defaultEnv: 'gridworld',
    make: tabular(WatkinsQ),
  },
  {
    id: 'dqn',
    name: 'DQN',
    family: 'deep',
    reference: 'Mnih et al. 2015',
    kind: 'online',
    unit: 'episode',
    summary: 'Q-learning with a neural network, a replay buffer and a target network.',
    rule: '\\mathcal{L}(\\theta) = \\mathbb{E}_{(s,a,r,s\')\\sim\\mathcal{D}}\\Big[\\big(r + \\gamma \\max_{a\'} Q(s\',a\';\\theta^-) - Q(s,a;\\theta)\\big)^2\\Big]',
    params: [gamma(), lr(), epsilon(), batch, targetEvery(100)],
    defaultEnv: 'gridworld',
    make: onGrid(DQN),
    control: { make: inControl(DQN), params: { targetEvery: 200 }, defaultEnv: 'cartpole' },
  },
  {
    id: 'double_dqn',
    name: 'Double DQN',
    family: 'deep',
    reference: 'van Hasselt et al. 2016',
    kind: 'online',
    unit: 'episode',
    summary: 'DQN that picks the best next action with one network and values it with the other.',
    rule: '\\begin{aligned}y &= r + \\gamma\\, Q\\big(s\', \\arg\\max_{a\'} Q(s\',a\';\\theta);\\, \\theta^-\\big) \\\\ \\mathcal{L}(\\theta) &= \\mathbb{E}_{(s,a,r,s\')\\sim\\mathcal{D}}\\Big[\\big(y - Q(s,a;\\theta)\\big)^2\\Big]\\end{aligned}',
    params: [gamma(), lr(), epsilon(), batch, targetEvery(100)],
    defaultEnv: 'gridworld',
    make: onGrid(DoubleDQN),
    control: { make: inControl(DoubleDQN), params: { targetEvery: 200 }, defaultEnv: 'cartpole' },
  },
  {
    id: 'reinforce',
    name: 'REINFORCE',
    family: 'deep',
    reference: 'S&B 13.3-13.4',
    kind: 'online',
    unit: 'episode',
    summary: 'Monte Carlo policy gradient: make the actions of good episodes more likely.',
    rule: '\\theta \\leftarrow \\theta + \\alpha\\,\\gamma^t \\big(G_t - b(S_t)\\big)\\, \\nabla_\\theta \\ln \\pi(A_t\\mid S_t,\\theta)',
    params: [
      gamma(),
      lr(10 ** -2.5),
      {
        key: 'baseline', label: 'learned baseline', symbol: 'b', min: 0, max: 1, step: 1, default: 1,
        hint: '1: compare each return with V(s), learned on the side. 0: plain REINFORCE, b = 0.',
      },
    ],
    defaultEnv: 'gridworld',
    make: onGrid(Reinforce),
    control: { make: inControl(Reinforce), defaultEnv: 'cartpole' },
  },
  {
    id: 'a2c',
    name: 'A2C',
    family: 'deep',
    reference: 'Mnih et al. 2016',
    kind: 'online',
    unit: 'episode',
    summary: 'Advantage actor-critic: a learned value function judges the actions of the policy.',
    rule: '\\begin{aligned}\\hat{A}_t &= \\textstyle\\sum_{i=0}^{k-1} \\gamma^i R_{t+i+1} + \\gamma^k V(S_{t+k};w) - V(S_t;w) \\\\ \\theta &\\leftarrow \\theta + \\alpha\\, \\nabla_\\theta \\big[\\hat{A}_t \\ln \\pi(A_t\\mid S_t,\\theta) + \\beta\\, \\mathcal{H}(\\pi)\\big]\\end{aligned}',
    params: [
      gamma(),
      lr(),
      { key: 'n', label: 'steps', symbol: 'n', min: 1, max: 32, step: 1, default: 5, hint: 'Steps played before each update; the critic guesses the rest.' },
      entropy(),
    ],
    defaultEnv: 'gridworld',
    make: onGrid(A2C),
    control: { make: inControl(A2C), params: { n: 32, lr: 10 ** -2.5, entropy: 0 }, defaultEnv: 'cartpole' },
  },
  {
    id: 'ppo',
    name: 'PPO',
    family: 'deep',
    reference: 'Schulman et al. 2017',
    kind: 'online',
    unit: 'episode',
    summary: 'Policy gradient that reuses each batch, with a clip on how far the policy can move.',
    rule: '\\begin{aligned}L(\\theta) &= \\mathbb{E}_t\\Big[\\min\\big(\\rho_t \\hat{A}_t,\\ \\text{clip}(\\rho_t, 1-\\epsilon, 1+\\epsilon)\\,\\hat{A}_t\\big)\\Big] \\\\ \\rho_t &= \\tfrac{\\pi_\\theta(a_t\\mid s_t)}{\\pi_{\\text{old}}(a_t\\mid s_t)}\\end{aligned}',
    params: ppoParams({ gamma: 0.99, lr: 1e-3, horizon: 128, entropy: 0.01 }),
    defaultEnv: 'gridworld',
    make: onGrid(PPO),
    control: { make: inControl(PPO), params: { lr: 10 ** -3.25, horizon: 1024, epochs: 6 }, worlds: { pendulum: { gamma: 0.95 }, acrobot: { lr: 1e-3 } }, defaultEnv: 'rocket' },
  },
  {
    id: 'gaussian_ppo',
    name: 'PPO with continuous actions',
    family: 'deep',
    reference: 'Schulman et al. 2017',
    kind: 'control',
    unit: 'episode',
    summary: 'Not which button, but how hard: the policy becomes a bell curve over every possible push.',
    rule: '\\begin{aligned}a &\\sim \\mathcal{N}\\big(\\mu_\\theta(s),\\, \\sigma_\\theta(s)^2\\big) \\\\ L(\\theta) &= \\mathbb{E}_t\\Big[\\min\\big(\\rho_t \\hat{A}_t,\\ \\text{clip}(\\rho_t, 1-\\epsilon, 1+\\epsilon)\\,\\hat{A}_t\\big)\\Big]\\end{aligned}',
    params: ppoParams({ gamma: 0.99, lr: 10 ** -3.25, horizon: 1024, entropy: 0 }).map((p) => (p.key === 'epochs' ? { ...p, default: 6 } : p)),
    defaultEnv: 'pendulum',
    control: { make: inControl(GaussianPPO), worlds: { pendulum: { gamma: 0.95, lr: 10 ** -2.75, epochs: 8 }, acrobot: { lr: 1e-3 } }, defaultEnv: 'pendulum', continuous: true },
  },
  {
    id: 'sac',
    name: 'SAC',
    family: 'deep',
    reference: 'Haarnoja et al. 2018',
    kind: 'control',
    unit: 'episode',
    summary: 'Soft Actor-Critic: learns from old experience, and is paid for keeping its options open.',
    rule: '\\begin{aligned}y &= r + \\gamma\\,\\big(\\min_{i=1,2} Q_{\\theta_i^-}(s\',a\') - \\alpha \\ln \\pi_\\phi(a\'\\mid s\')\\big) \\\\ J(\\phi) &= \\mathbb{E}\\big[\\min_{i=1,2} Q_{\\theta_i}(s,a) - \\alpha \\ln \\pi_\\phi(a\\mid s)\\big]\\end{aligned}',
    params: [
      gamma(),
      lr(),
      {
        key: 'temperature', label: 'temperature', symbol: '\\alpha', min: 0.001, max: 1, step: 0.001, default: 0.1, log: true, logStep: 0.1,
        hint: 'What staying random is worth, in reward. Near 0: it settles at once.',
      },
      batch,
    ],
    defaultEnv: 'pendulum',
    control: { make: inControl(SAC), worlds: { pendulum: { gamma: 0.98, lr: 10 ** -2.5, temperature: 0.02 }, cartpole: { temperature: 0.5 } }, defaultEnv: 'pendulum', continuous: true },
  },
  {
    id: 'muzero',
    name: 'MuZero',
    family: 'deep',
    reference: 'Schrittwieser et al. 2020',
    kind: 'online',
    unit: 'episode',
    summary: 'Tree search without being told the rules: it learns a model of its own, and imagines inside it.',
    rule: '\\begin{aligned} z^0 &= h_\\theta(o) \\qquad r^k, z^k = g_\\theta(z^{k-1}, a^k) \\qquad \\mathbf{p}^k, v^k = f_\\theta(z^k) \\\\ \\mathcal{L} &= \\textstyle\\sum_{k=0}^{K} \\ell^r(u_{t+k}, r^k) + \\ell^v(G_{t+k}, v^k) + \\ell^p(\\boldsymbol{\\pi}_{t+k}, \\mathbf{p}^k)\\end{aligned}',
    params: [
      gamma(0.95),
      lr(),
      { key: 'simulations', label: 'simulations', symbol: 'n', min: 2, max: 100, step: 1, default: 20, hint: 'Moves imagined before every real one, all inside its own model.' },
      { key: 'c', label: 'trust in the policy', symbol: 'c', min: 0.1, max: 4, step: 0.05, default: 1.25, hint: 'Weight of the bonus for moves the network likes and the search has seen little.' },
      { key: 'noise', label: 'noise', symbol: '\\epsilon', min: 0, max: 1, step: 0.05, default: 0.5, hint: 'Randomness added to the first move of every search, so that it keeps trying.' },
      batch,
    ],
    defaultEnv: 'gridworld',
    make: onGrid(MuZero),
  },
  {
    id: 'independent_learners',
    name: 'Independent learners',
    family: 'marl',
    reference: 'Tan 1993',
    kind: 'team',
    unit: 'episode',
    summary: 'Every agent runs its own Q-learning and treats the others as part of the world.',
    rule: '\\begin{aligned}Q_i(o_i,a_i) &\\leftarrow Q_i(o_i,a_i) \\\\ &+ \\alpha\\,\\big[r_i + \\gamma \\max_{a\'} Q_i(o_i\',a\') - Q_i(o_i,a_i)\\big]\\end{aligned}',
    params: [gamma(0.95), alpha(0.2), epsilon()],
    defaultEnv: 'switch',
    makeTeam: team(IndependentQLearning),
    chase: 'too',
  },
  {
    id: 'centralised_critics',
    name: 'Centralised critics',
    family: 'marl',
    reference: 'Yu et al. 2022',
    kind: 'team',
    unit: 'episode',
    summary: 'MAPPO: one critic sees the whole team while training; each policy acts on its own observation.',
    rule: '\\begin{aligned}L(\\theta_i) &= \\mathbb{E}_t\\Big[\\min\\big(\\rho_t^i \\hat{A}_t,\\ \\text{clip}(\\rho_t^i, 1-\\epsilon, 1+\\epsilon)\\,\\hat{A}_t\\big)\\Big] \\\\ \\hat{A}_t &= \\textstyle\\sum_l (\\gamma\\lambda)^l \\big[r_{t+l} + \\gamma V(\\mathbf{s}_{t+l+1}) - V(\\mathbf{s}_{t+l})\\big]\\end{aligned}',
    params: ppoParams({ gamma: 0.95, lr: 10 ** -2.5, horizon: 256, entropy: 0.05 }),
    defaultEnv: 'switch',
    makeTeam: team(MAPPO),
  },
  {
    id: 'value_decomposition',
    name: 'Value decomposition',
    family: 'marl',
    reference: 'Sunehag et al. 2018',
    kind: 'team',
    unit: 'episode',
    summary: 'VDN: one value for the team, learned as the sum of one value per agent.',
    rule: '\\begin{aligned}\\mathcal{L} &= \\big(r + \\gamma \\max_{\\mathbf{a}\'} Q_{\\text{tot}}(\\boldsymbol{\\tau}\',\\mathbf{a}\') - Q_{\\text{tot}}(\\boldsymbol{\\tau},\\mathbf{a})\\big)^2 \\\\ Q_{\\text{tot}} &= \\textstyle\\sum_i Q_i(\\tau_i,a_i)\\end{aligned}',
    params: [gamma(0.95), lr(), epsilon(), batch, targetEvery(50)],
    defaultEnv: 'switch',
    makeTeam: team(VDN),
  },
  {
    id: 'qmix',
    name: 'QMIX',
    family: 'marl',
    reference: 'Rashid et al. 2018',
    kind: 'team',
    unit: 'episode',
    summary: 'Value decomposition with a learned mix: the state decides how much each agent counts.',
    rule: '\\begin{aligned}Q_{\\text{tot}}(\\boldsymbol{\\tau},\\mathbf{a}) &= f_{\\text{mix}}\\big(Q_1(\\tau_1,a_1), \\dots, Q_n(\\tau_n,a_n);\\, \\mathbf{s}\\big) \\\\ \\tfrac{\\partial Q_{\\text{tot}}}{\\partial Q_i} &\\ge 0 \\quad \\text{for every } i\\end{aligned}',
    params: [gamma(0.95), lr(), epsilon(), batch, targetEvery(50)],
    defaultEnv: 'switch',
    makeTeam: team(QMIX),
  },
  {
    id: 'vdn_vs_qmix',
    name: 'QMIX against VDN',
    family: 'marl',
    reference: 'Rashid et al. 2018',
    kind: 'matrix',
    unit: 'game',
    summary: 'What can a team value express? Two small games, solved by one method and missed by the other.',
    rule: '\\underbrace{Q_{\\text{tot}} = \\textstyle\\sum_i Q_i}_{\\text{VDN}} \\;\\subset\\; \\underbrace{\\tfrac{\\partial Q_{\\text{tot}}}{\\partial Q_i} \\ge 0}_{\\text{QMIX}} \\;\\subset\\; \\text{every } Q_{\\text{tot}}(\\mathbf{s},\\mathbf{a})',
    params: [{ ...gamma(1) }, { ...lr() }, { ...epsilon(1), hint: 'Probability of a random action. At 1 the team tries every joint action equally often, as in the paper.' }],
    defaultEnv: 'two_step',
  },
  {
    id: 'self_play',
    name: 'Self-play',
    family: 'marl',
    reference: 'Bansal et al. 2018',
    kind: 'team',
    unit: 'episode',
    summary: 'Hunters and a prey teach each other: every time one side gets better, the other has to.',
    rule: '\\begin{aligned}r_{\\text{prey}} &= -\\,r_{\\text{hunters}} \\\\ \\text{opponent} &\\sim \\begin{cases}\\text{one of its past versions} & \\text{with probability } p \\\\ \\text{the latest} & \\text{otherwise}\\end{cases}\\end{aligned}',
    params: [
      gamma(0.95),
      alpha(0.2),
      epsilon(),
      { key: 'past', label: 'games against the past', symbol: 'p', min: 0, max: 1, step: 0.05, default: 0.3, hint: 'Probability that one side plays as it was some time ago, and only the other learns. 0: always the latest.' },
    ],
    defaultEnv: 'courtyard',
    makeTeam: team(SelfPlay),
    chase: 'only',
  },
];

/**
 * Lessons whose algorithm is not written yet: the page shows the rule and the
 * explanation, without a lab. Once the class exists, move the entry to
 * ALGORITHMS (and drop `soon` from the family when it is the last one).
 */
export const UPCOMING: LessonInfo[] = [];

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

/** The default parameters of an algorithm in a continuous world. */
export const controlParams = (info: AlgorithmInfo, world: string): Params => ({ ...defaultParams(info), ...info.control?.params, ...info.control?.worlds?.[world] });

/** Whether an algorithm can live in a continuous world: one that gives a push needs a world with one push. */
export const livesIn = (info: AlgorithmInfo, env: ControlEnv): boolean => !!info.control && (!info.control.continuous || env.steers);

/** Whether a multi-agent algorithm can live in a world: a chase has no team to share a reward with. */
export const fitsChase = (info: AlgorithmInfo | undefined, chase = false): boolean => !!info?.makeTeam && (chase ? !!info.chase : info.chase !== 'only');

export function makeControlAgent(id: string, env: ControlEnv, params?: Params, seed?: number): ControlAgent {
  const info = getAlgorithm(id);
  if (!info?.control) throw new Error(`'${id}' does not live in continuous worlds.`);
  return info.control.make(env, { ...controlParams(info, env.id), ...params }, seed);
}

export function makeAgent(id: string, env: GridEnv, params?: Params, seed?: number): Agent {
  const info = getAlgorithm(id);
  if (!info?.make) throw new Error(`'${id}' is not a grid algorithm.`);
  return info.make(env, { ...defaultParams(info), ...params }, seed);
}

export function makeTeamAgent(id: string, env: TeamEnv, params?: Params, seed?: number): TeamAgent {
  const info = getAlgorithm(id);
  if (!info?.makeTeam) throw new Error(`'${id}' is not a team algorithm.`);
  return info.makeTeam(env, { ...defaultParams(info), ...params }, seed);
}
