/**
 * What every lab engine does, whatever the world: train a little every frame,
 * at the speed of the slider, and go back in time over the film of the training.
 *
 * It owns one or two panes (an agent each). The views read it directly on every
 * frame; React components subscribe to `version`, which moves at most ~20 times
 * a second, so the page re-renders only as often as text and charts need.
 */
import type { Params } from '@/rl/agent';
import type { AlgorithmInfo } from '@/rl/registry';
import { Milestone, type Goal } from '@/rl/milestone';
import type { TrainLoop } from '@/rl/trainer';
import type { Film } from './film';

const NOTIFY_MS = 50;
/** How long the film of a whole training lasts when it is played back. */
const REPLAY_MS = 9000;
/** Training time allowed in one frame, whatever the speed: networks are slower than tables. */
const FRAME_MS = 10;
/** The same for "+100 episodes, fast": there the visitor is waiting for the result, not watching. */
const FAST_FRAME_MS = 30;

/** Training speeds: what one notch of the speed slider means. */
export const SPEEDS = [
  { label: 'step by step', online: 3, planning: 1.5 }, // per second
  { label: 'slow', online: 12, planning: 4 },
  { label: 'normal', online: 60, planning: 12 },
  { label: 'fast', online: 1500, planning: 60 },
  { label: 'max', online: Infinity, planning: Infinity },
] as const;

export interface BasePane {
  info: AlgorithmInfo;
  params: Params;
  trainer: TrainLoop;
  /** What it believed along the way. */
  film: Film<{ count: number }>;
  /** What the mission of the lesson asks, when this is its world. */
  milestone?: Milestone;
}

/** Something to reach in one world. */
export interface Mission {
  world: string;
  goal: Goal;
}

export abstract class Player<P extends BasePane = BasePane> {
  panes: P[] = [];
  abstract worldId: string;
  protected mission: Mission | null = null;
  seed = 0;

  running = false;
  speed = 2;
  /** The frame of the main pane's film on screen; null for now, live. */
  rewind: number | null = null;
  private replayStart: number | null = null;

  version = 0;
  private listeners = new Set<() => void>();
  private raf = 0;
  private lastFrame = 0;
  private carry = 0;
  private lastNotify = 0;
  /** Episodes each pane has to reach before training stops by itself ("+100 episodes"). */
  private target: number[] | null = null;

  /** Somebody can follow the next steps one by one, or they are too fast for that. */
  protected follow(_closely: boolean): void {}

  /** The visitor in the agent's place, alone or against it. */
  abstract play: { rival: unknown } | null;
  abstract startPlay(versus?: boolean): void;
  abstract stopPlay(): void;
  /** One episode with exploration off. */
  abstract watch(): void;
  /** Many of them at once. */
  abstract crowd(): void;
  abstract readonly crowdLabel: string;
  get canPlay(): boolean {
    return true;
  }

  /** The same pane, untrained: same algorithm, same parameters. */
  protected abstract again(pane: P): P;
  /** Whatever moves besides the training (an episode played back, the visitor playing). True while something does. */
  protected abstract show(now: number, dt: number): boolean;

  /** Give a new pane the mission, if it is about this world. */
  protected challenge(pane: P): P {
    if (this.mission?.world !== this.worldId) return pane;
    const milestone = (pane.milestone = new Milestone(this.mission.goal));
    const then = pane.trainer.onEpisode;
    pane.trainer.onEpisode = () => {
      milestone.check(pane.trainer, pane.params);
      then?.();
    };
    return pane;
  }

  get main(): P {
    return this.panes[this.panes.length - 1];
  }

  // ------------------------------------------------------------ subscriptions
  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  };
  getVersion = () => this.version;

  /** Tell React something changed: now, or within NOTIFY_MS when it changes every frame. */
  notify(now = performance.now(), force = true) {
    if (!force && now - this.lastNotify < NOTIFY_MS) return;
    this.lastNotify = now;
    this.version++;
    for (const fn of this.listeners) fn();
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.raf = 0; // React may mount the same engine again
    this.listeners.clear();
  }

  /** Start every pane from scratch, keeping algorithms and parameters. */
  reset() {
    this.pause();
    this.live();
    this.panes = this.panes.map((p) => this.again(p));
    this.notify();
  }

  /** Another run of the same experiment: other luck, other initial weights. */
  setSeed(seed: number) {
    this.seed = seed;
    this.reset();
  }

  /** Change a hyperparameter. It takes effect on the next update, even mid-training. */
  setParam(index: number, key: string, value: number) {
    this.panes[index].params[key] = value;
    this.notify();
  }

  /** Why the agents cannot be watched yet, or null. */
  get notReady(): string | null {
    if (!this.trained) return 'Train the agent first.';
    return null;
  }

  // ------------------------------------------------------------ training
  get trained(): boolean {
    return this.panes.every((p) => p.trainer.count > 0);
  }

  get allDone(): boolean {
    return this.panes.every((p) => p.trainer.done);
  }

  start() {
    if (this.allDone) return;
    this.target = null;
    this.running = true;
    this.live();
    this.wake();
    this.notify();
  }

  pause() {
    this.running = false;
    this.target = null;
    this.notify();
  }

  toggle() {
    if (this.running) this.pause();
    else this.start();
  }

  setSpeed(i: number) {
    this.speed = i;
    this.carry = 0;
    this.notify();
  }

  /** One step of every pane (one move, or one sweep), whatever the speed. */
  stepOnce() {
    this.pause();
    this.live();
    this.follow(true);
    for (const p of this.panes) p.trainer.step();
    this.notify();
  }

  /** Finish the episode in progress (or one planning step) on every pane. */
  episodeOnce() {
    this.pause();
    this.live();
    this.follow(true);
    for (const p of this.panes) p.trainer.runEpisodes(1);
    this.notify();
  }

  /** Train `n` more episodes as fast as possible, a little every frame so the page stays alive. */
  trainEpisodes(n: number) {
    const target = this.panes.map((p) => p.trainer.count + n);
    this.start();
    this.target = target;
  }

  protected wake() {
    if (this.raf) return;
    this.lastFrame = performance.now();
    this.raf = requestAnimationFrame(this.frame);
  }

  private frame = (now: number) => {
    this.raf = 0;
    const dt = Math.min(now - this.lastFrame, 100);
    this.lastFrame = now;

    if (this.running) this.advance(dt);
    if (this.replayStart !== null) this.advanceReplay(now);
    const showing = this.show(now, dt);
    const animating = this.running || showing || this.replayStart !== null;
    this.notify(now, false);
    if (animating) this.wake();
    else this.notify();
  };

  private advance(dt: number) {
    const { target } = this;
    const planning = this.panes.some((p) => p.trainer.planning);
    const rate = target ? Infinity : planning ? SPEEDS[this.speed].planning : SPEEDS[this.speed].online;
    this.follow(!target && SPEEDS[this.speed].online <= 60);
    if (rate === Infinity) {
      // Max speed: share a fixed budget of the frame between the panes.
      const budget = target ? FAST_FRAME_MS : FRAME_MS;
      const missing = this.panes.map((p, i) => (target ? Math.max(0, target[i] - p.trainer.count) : Infinity));
      const busy = missing.filter((m) => m > 0).length;
      this.panes.forEach((p, i) => missing[i] > 0 && p.trainer.runFor(budget / busy, missing[i]));
      if (target && this.panes.every((p, i) => p.trainer.count >= target[i] || p.trainer.done)) this.pause();
    } else {
      const end = performance.now() + FRAME_MS;
      this.carry += (rate * dt) / 1000;
      const steps = Math.floor(this.carry);
      this.carry -= steps;
      // When the steps do not fit in the frame, the rest is dropped: slower than asked, but the page never freezes.
      for (let i = 0; i < steps && performance.now() < end; i++) for (const p of this.panes) p.trainer.step();
    }
    if (this.allDone) this.running = false;
  }

  /** Training slowly enough to follow the agent move by move. */
  get stepping(): boolean {
    return this.running && !this.target && SPEEDS[this.speed].online <= 60;
  }

  // ------------------------------------------------------------ the time machine
  /** Frames recorded so far, for the main agent. */
  get frames(): P['film']['frames'] {
    return this.panes[this.panes.length - 1].film.frames;
  }

  /** Back to the present, with nothing playing. */
  protected live() {
    this.rewind = this.replayStart = null;
  }

  /** Show the agents as they were at a frame of the film; null to come back. */
  rewindTo(frame: number | null) {
    this.pause();
    this.live();
    this.rewind = frame === null || frame >= this.frames.length - 1 ? null : Math.max(0, frame);
    this.notify();
  }

  get replaying(): boolean {
    return this.replayStart !== null;
  }

  /** Play the film of the training from where it is (or from the start). */
  replay() {
    const from = this.rewind ?? 0;
    this.rewindTo(from);
    this.replayStart = performance.now() - (REPLAY_MS * from) / Math.max(1, this.frames.length - 1);
    this.wake();
    this.notify();
  }

  private advanceReplay(now: number) {
    const last = this.frames.length - 1;
    // The clock of a frame can be a little behind: the first one may come before the start.
    const at = Math.max(0, Math.floor(((now - this.replayStart!) / REPLAY_MS) * last));
    if (at >= last) this.live();
    else this.rewind = at;
  }

  /** The frame a pane shows while rewound: two agents are compared at the same episode. */
  past(index: number): P['film']['frames'][number] | null {
    return this.rewind === null ? null : this.panes[index].film.at(this.frames[this.rewind].count);
  }

  /** Episodes behind what is on screen. */
  countShown(index: number): number {
    return this.past(index)?.count ?? this.panes[index].trainer.count;
  }
}
