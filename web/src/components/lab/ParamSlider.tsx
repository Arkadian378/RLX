'use client';

import type { ParamSpec } from '@/rl/registry';
import { useId } from 'react';

const fmtParam = (spec: ParamSpec, v: number) =>
  spec.log ? (spec.logStep ? String(Number(v.toPrecision(2))) : v.toExponential(0)) : spec.step >= 1 ? String(Math.round(v)) : String(Number(v.toFixed(3)));

interface Props {
  spec: ParamSpec;
  value: number;
  onChange: (v: number) => void;
  /** Somebody is pointing at its symbol in the formula. */
  lit?: boolean;
  /** Somebody is pointing here: light its symbol up. */
  onPoint?: (on: boolean) => void;
}

/** A hyperparameter slider. Logarithmic for tolerances, linear otherwise. */
export default function ParamSlider({ spec, value, onChange, lit, onPoint }: Props) {
  const id = useId();
  const toSlider = (v: number) => (spec.log ? Math.log10(v) : v);
  const fromSlider = (x: number) => (spec.log ? 10 ** x : x);
  const min = toSlider(spec.min);
  const max = toSlider(spec.max);
  const x = toSlider(value);
  const fill = `${(100 * (x - min)) / (max - min)}%`;
  return (
    <div
      className={`-mx-2 space-y-1.5 rounded-md px-2 py-1 transition-colors ${lit ? 'bg-crimson/20' : ''}`}
      title={spec.hint}
      onPointerEnter={onPoint && (() => onPoint(true))}
      onPointerLeave={onPoint && (() => onPoint(false))}
    >
      <label htmlFor={id} className="flex items-baseline justify-between text-[13px]">
        <span className="text-frost">{spec.label}</span>
        <span className="font-mono text-xs text-blush">{fmtParam(spec, value)}</span>
      </label>
      <input
        id={id}
        type="range"
        className="slider"
        min={min}
        max={max}
        step={spec.log ? (spec.logStep ?? 1) : spec.step}
        value={x}
        style={{ ['--fill' as string]: fill }}
        onChange={(e) => onChange(fromSlider(Number(e.target.value)))}
      />
      <p className="text-[11px] leading-snug text-steel">{spec.hint}</p>
    </div>
  );
}
