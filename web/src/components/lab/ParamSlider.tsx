'use client';

import type { ParamSpec } from '@/rl/registry';
import { useId } from 'react';

const fmtParam = (spec: ParamSpec, v: number) =>
  spec.log ? v.toExponential(0) : spec.step >= 1 ? String(Math.round(v)) : String(Number(v.toFixed(3)));

/** A hyperparameter slider. Logarithmic for tolerances, linear otherwise. */
export default function ParamSlider({ spec, value, onChange }: { spec: ParamSpec; value: number; onChange: (v: number) => void }) {
  const id = useId();
  const toSlider = (v: number) => (spec.log ? Math.log10(v) : v);
  const fromSlider = (x: number) => (spec.log ? 10 ** x : x);
  const min = toSlider(spec.min);
  const max = toSlider(spec.max);
  const x = toSlider(value);
  const fill = `${(100 * (x - min)) / (max - min)}%`;
  return (
    <div className="space-y-1.5" title={spec.hint}>
      <label htmlFor={id} className="flex items-baseline justify-between font-mono text-xs">
        <span className="text-mist">{spec.label}</span>
        <span className="text-rose">{fmtParam(spec, value)}</span>
      </label>
      <input
        id={id}
        type="range"
        className="slider"
        min={min}
        max={max}
        step={spec.log ? 1 : spec.step}
        value={x}
        style={{ ['--fill' as string]: fill }}
        onChange={(e) => onChange(fromSlider(Number(e.target.value)))}
      />
      <p className="text-[11px] leading-snug text-mist/70">{spec.hint}</p>
    </div>
  );
}
