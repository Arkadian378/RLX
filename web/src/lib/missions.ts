/**
 * One thing to reach in the lab of every lesson. The lab checks it by itself, on the
 * real training (rl/milestone.ts). The numbers were measured on six seeds: each one can
 * be reached, and where it says so, not with the sliders where they start.
 * missions.test.ts reaches them all again.
 */
import type { Goal } from '@/rl/milestone';

interface Base {
  text: string;
  /** For whoever is stuck: where to look, not what to do. */
  hint?: string;
}
/** Checked by the engine of the grid and continuous labs, in one world. */
export interface LabMission extends Base {
  world: string;
  goal: Goal;
}
/** Checked by a lab of its own. */
export type OwnMission = Base;
export type LessonMission = LabMission | OwnMission;

export const inLab = (m: LessonMission | undefined): m is LabMission => !!m && 'goal' in m;

export const MISSIONS: Record<string, LessonMission> = {
  bandits: {
    text: 'Make one of the three pull the best arm more than 90% of the time by the end. Move the sliders, then average 200 runs to see if it does.',
    hint: 'One of them explores where it is least sure. How sure does it need to be?',
  },
  mdp: {
    text: 'Work out three updates yourself: press “Work it out yourself”, pick a square, and write its new value.',
    hint: 'Each row already has the numbers. The value is the largest of the four results.',
  },
  policy_evaluation: {
    text: 'Make the evaluation settle within 30 sweeps. With the sliders where they start, it needs more than 800.',
    hint: 'How far does a reward have to travel back?',
    world: 'gridworld',
    goal: { within: 30 },
  },
  policy_iteration: {
    text: 'Solve the large lake: iterate until the policy stops changing.',
    world: 'frozenlake8',
    goal: {},
  },
  value_iteration: {
    text: 'Make the values settle within 100 sweeps. With the sliders where they start, they need 370.',
    hint: 'The farther ahead it looks, the longer it takes.',
    world: 'frozenlake8',
    goal: { within: 100 },
  },
  mc_control: {
    text: 'Reach a mean return of 2 in GridWorld. The shortest path is worth 3.',
    world: 'gridworld',
    goal: { mean: 2 },
  },
  off_policy_mc: {
    text: 'In the loop, find a behaviour with which the ordinary estimate is off by less than 0.1 after 1000 episodes, on average.',
    hint: 'Its variance is infinite when the ratio grows faster than long episodes get rare. They go on 9 times in 10.',
  },
  td_prediction: {
    text: 'Find a step size that brings the average error of TD(0) under 0.04 after 100 episodes.',
    hint: 'Large steps learn fast and never settle. Small ones settle, if they have the time.',
  },
  sarsa: {
    text: 'Reach a mean return of -20 on the cliff, without lowering the exploration below 0.1.',
    hint: 'It takes a few hundred episodes. Watch which path it prefers.',
    world: 'cliffwalking',
    goal: { mean: -20, keep: { epsilon: 0.1 } },
  },
  q_learning: {
    text: 'Reach a mean return of -14 on the cliff while it learns. The shortest path is worth -13.',
    hint: 'It knows the best path early on. What keeps throwing it off the edge?',
    world: 'cliffwalking',
    goal: { mean: -14 },
  },
  expected_sarsa: {
    text: 'Reach a mean return of -25 on the cliff with the step size at 1. Then try the same with SARSA beside it.',
    hint: 'Set the step size before you train.',
    world: 'cliffwalking',
    goal: { mean: -25, keep: { alpha: 1 } },
  },
  double_q_learning: {
    text: 'Fool Q-learning and not its double: in the last episodes, the first goes left at least half of the time, the second at most 15%.',
    hint: 'The max of many noisy numbers is larger than the max of a few.',
  },
  n_step_sarsa: {
    text: 'Reach a mean return of 2 in GridWorld within the first 30 episodes.',
    hint: 'If it is too late, press Reset, change something and try again.',
    world: 'gridworld',
    goal: { mean: 2, within: 30 },
  },
  dyna_q: {
    text: 'Reach a mean return of 2 in GridWorld within the first 25 episodes.',
    hint: 'It can think more between one step and the next. And once it knows the way, random steps only cost.',
    world: 'gridworld',
    goal: { mean: 2, within: 25 },
  },
  dyna_q_plus: {
    text: 'Find the shortcut. After 3000 steps a shorter way opens on the right: get down to 13 steps per episode. Then see if Dyna-Q ever does.',
    hint: 'Train at full speed: it takes a few hundred episodes.',
    world: 'shortcut',
    goal: { steps: 13 },
  },
  prioritized_sweeping: {
    text: 'Reach a mean return of 2 in GridWorld within the first 25 episodes.',
    world: 'gridworld',
    goal: { mean: 2, within: 25 },
  },
  mcts: {
    text: 'Reach a mean return of 2 over 5 episodes in GridWorld. It never learns: it only thinks before every move.',
    hint: 'More simulations, better moves.',
    world: 'gridworld',
    goal: { mean: 2, over: 5 },
  },
  semi_gradient_sarsa: {
    text: 'Get the car up the hill in 160 steps on average. Every step costs 1, so that is a mean return of -160.',
    world: 'mountaincar',
    goal: { mean: -160 },
  },
  deadly_triad: {
    text: 'Make the values explode: a weight beyond 1000. Then take away one of the three ingredients, and watch 2000 steps in which they never do.',
  },
  sarsa_lambda: {
    text: 'Reach a mean return of 2 in GridWorld within the first 30 episodes. Without traces it takes more than 50.',
    world: 'gridworld',
    goal: { mean: 2, within: 30 },
  },
  q_lambda: {
    text: 'Reach a mean return of 2 in GridWorld within the first 30 episodes.',
    hint: 'Every random move cuts the trace.',
    world: 'gridworld',
    goal: { mean: 2, within: 30 },
  },
  dqn: {
    text: 'Train a network to cross GridWorld: a mean return of 1.',
    world: 'gridworld',
    goal: { mean: 1 },
  },
  double_dqn: {
    text: 'Train it to cross GridWorld: a mean return of 1. Put DQN beside it and compare the heights of the values.',
    world: 'gridworld',
    goal: { mean: 1 },
  },
  reinforce: {
    text: 'Keep the pole up for 200 steps on average.',
    world: 'cartpole',
    goal: { mean: 200 },
  },
  a2c: {
    text: 'Reach a mean return of 1 in GridWorld.',
    world: 'gridworld',
    goal: { mean: 1 },
  },
  ppo: {
    text: 'Teach the rocket to land: a mean return of 5. A good landing is worth 10.',
    hint: 'It takes a few hundred episodes at full speed. When it does, challenge it.',
    world: 'rocket',
    goal: { mean: 5 },
  },
  gaussian_ppo: {
    text: 'Swing the pendulum up and hold it there: a mean return of -25.',
    world: 'pendulum',
    goal: { mean: -25 },
  },
  sac: {
    text: 'Reach a mean return of -20 with the pendulum within 50 episodes. PPO needs about twice as many to reach -25.',
    world: 'pendulum',
    goal: { mean: -20, within: 50 },
  },
  muzero: {
    text: 'Reach a mean return of -20 over 10 episodes in GridWorld, without ever being told its rules.',
    hint: 'Give it a minute: it plans before every move, in a model it is still learning.',
    world: 'gridworld',
    goal: { mean: -20, over: 10 },
  },
  independent_learners: {
    text: 'Get both agents home through the corridor of Switch: a mean team return of -2.',
    world: 'switch',
    goal: { mean: -2 },
  },
  centralised_critics: {
    text: 'Get both agents home through the corridor of Switch: a mean team return of -1.',
    world: 'switch',
    goal: { mean: -1 },
  },
  value_decomposition: {
    text: 'Teach two agents to share the crossing: a mean team return of 0.5.',
    world: 'crossing',
    goal: { mean: 0.5 },
  },
  qmix: {
    text: 'Teach two agents to share the crossing: a mean team return of 0.5.',
    world: 'crossing',
    goal: { mean: 0.5 },
  },
  vdn_vs_qmix: {
    text: 'Train both on the two-step game until QMIX gets the most the game can pay, and VDN does not.',
    hint: 'Leave the sliders where they are and give them a thousand games.',
  },
  self_play: {
    text: 'Reach a mean return of 0.3 for the hunters in the courtyard: quick catches, against a prey that is learning to run.',
    hint: 'It goes up and down: each side is waiting for the other to make a mistake. Thousands of episodes at full speed.',
    world: 'courtyard',
    goal: { mean: 0.3 },
  },
};
