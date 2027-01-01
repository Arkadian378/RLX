'use client';

/**
 * How far the visitor is along the course. It lives in this browser only (localStorage):
 * the site has no server and no accounts.
 *
 * A lesson has two things to do: the mission of its lab and its quiz. Questions come
 * back in the review after longer and longer pauses, as in Leitner's boxes: a right answer
 * moves a question one box up, a wrong one sends it back to the first.
 */
import { useSyncExternalStore } from 'react';
import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { LESSONS } from '@/rl/registry';

export interface LessonProgress {
  /** When it was done, in milliseconds. */
  mission?: number;
  quiz?: number;
  /** Questions right at the first try, the best time. */
  best?: number;
}

/** A question waiting in its box. */
export interface Card {
  box: number;
  /** When to ask it again. */
  due: number;
}

const DAY = 24 * 60 * 60 * 1000;
/** Days of rest in each box. */
export const RESTS = [0, 1, 3, 7, 16, 35];

export function nextCard(card: Card | undefined, right: boolean, now: number): Card {
  const box = right ? Math.min((card?.box ?? 0) + 1, RESTS.length - 1) : 0;
  return { box, due: now + RESTS[box] * DAY };
}

interface State {
  lessons: Record<string, LessonProgress>;
  cards: Record<string, Card>;
  /** The last lesson opened: where to go on from. */
  last: string | null;
  visit: (lesson: string) => void;
  finishMission: (lesson: string) => void;
  finishQuiz: (lesson: string, firstTry: number) => void;
  answer: (question: string, right: boolean) => void;
  reset: () => void;
}

const EMPTY = { lessons: {}, cards: {}, last: null };

export const useProgress = create<State>()(
  persist(
    (set) => ({
      ...EMPTY,
      visit: (lesson) => set({ last: lesson }),
      finishMission: (lesson) =>
        set((s) => (s.lessons[lesson]?.mission ? s : { lessons: { ...s.lessons, [lesson]: { ...s.lessons[lesson], mission: Date.now() } } })),
      finishQuiz: (lesson, firstTry) =>
        set((s) => {
          const old = s.lessons[lesson];
          return { lessons: { ...s.lessons, [lesson]: { ...old, quiz: old?.quiz ?? Date.now(), best: Math.max(old?.best ?? 0, firstTry) } } };
        }),
      answer: (question, right) => set((s) => ({ cards: { ...s.cards, [question]: nextCard(s.cards[question], right, Date.now()) } })),
      reset: () => set(EMPTY),
    }),
    { name: 'rlx-progress', version: 1 },
  ),
);

// ------------------------------------------------------------ reading it
type Lessons = State['lessons'];

/** Things done in a lesson, out of 2. */
export const doneIn = (lessons: Lessons, id: string): number => (lessons[id]?.mission ? 1 : 0) + (lessons[id]?.quiz ? 1 : 0);
export const isComplete = (lessons: Lessons, id: string): boolean => doneIn(lessons, id) === 2;

/** Part of the course done, from 0 to 1. Half a lesson counts half. */
export function courseDone(lessons: Lessons, ids: readonly string[] = LESSONS.map((l) => l.id)): number {
  return ids.reduce((sum, id) => sum + doneIn(lessons, id), 0) / (2 * ids.length);
}

/** Where to go on: the last lesson opened if something is left in it, or the first one after it that is not complete. */
export function nextLesson(lessons: Lessons, last: string | null): string | null {
  const ids = LESSONS.map((l) => l.id);
  const from = Math.max(0, ids.indexOf(last ?? ''));
  return [...ids.slice(from), ...ids.slice(0, from)].find((id) => !isComplete(lessons, id)) ?? null;
}

/** Questions to ask again by now, of those that still exist. */
export const dueCards = (cards: Record<string, Card>, now: number): string[] => Object.keys(cards).filter((id) => cards[id].due <= now);

const MINUTE = 60 * 1000;
const everyMinute = (tell: () => void) => {
  const t = setInterval(tell, MINUTE);
  return () => clearInterval(t);
};
/** The time, rounded up to a minute. 0 until the page is alive: the HTML is built long before. */
export const useNow = (): number => useSyncExternalStore(everyMinute, () => Math.ceil(Date.now() / MINUTE) * MINUTE, () => 0);
