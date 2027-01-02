'use client';

import { useEffect, useRef } from 'react';

/** Smaller than this a formula cannot be read: then it scrolls. */
const SMALLEST = 0.5;

/** Shrinks a formula until it fits its box, on a phone for example. */
export default function FitTex({ children }: { children: React.ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const fit = () => {
      el.style.fontSize = '';
      const k = el.clientWidth / el.scrollWidth;
      if (k < 1) el.style.fontSize = `${Math.max(SMALLEST, k * 0.985)}em`;
    };
    const ro = new ResizeObserver(fit);
    ro.observe(el.parentElement!);
    document.fonts?.ready.then(fit);
    return () => ro.disconnect();
  }, []);
  return (
    <div ref={box} className="overflow-x-auto overflow-y-hidden">
      {children}
    </div>
  );
}
