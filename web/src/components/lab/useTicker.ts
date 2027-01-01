'use client';

import { useEffect, useEffectEvent } from 'react';

/** Calls `step` at `rate` times a second while `running`, in step with the screen, then `drawn` once per frame. */
export function useTicker(running: boolean, rate: number, step: () => void, drawn: () => void) {
  const onStep = useEffectEvent(step);
  const onDrawn = useEffectEvent(drawn);
  useEffect(() => {
    if (!running) return;
    let raf = 0;
    let last = performance.now();
    let carry = 0;
    const frame = (now: number) => {
      carry += (Math.min(now - last, 100) / 1000) * rate;
      last = now;
      for (; carry >= 1; carry--) onStep();
      onDrawn();
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [running, rate]);
}
