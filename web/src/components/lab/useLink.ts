'use client';

/**
 * Links to an experiment for the small labs (bandits, predictions, payoff tables),
 * which have a few numbers and no engine: `#alpha=0.1&seed=3&train=500`.
 * The grid and the continuous labs read theirs with share.ts.
 */
import { useEffect, useEffectEvent, useRef } from 'react';
import { paramsIn, type Values } from './link-values';

/** Calls `open` on arrival and whenever a link on the page changes what follows the #. Returns what to scroll to. */
export function useLink<T extends HTMLElement>(ranges: Record<string, readonly [number, number]>, open: (values: Values, query: URLSearchParams) => void) {
  const root = useRef<T>(null);
  const read = useEffectEvent(() => {
    const query = new URLSearchParams(window.location.hash.slice(1));
    const values = paramsIn(query, ranges);
    if (!Object.keys(values).length && !query.has('w')) return;
    open(values, query);
    root.current?.scrollIntoView({ behavior: 'smooth' });
  });
  useEffect(() => {
    const go = () => read();
    go();
    window.addEventListener('hashchange', go);
    return () => window.removeEventListener('hashchange', go);
  }, []);
  return root;
}
