'use client';

/**
 * Learning curves: the return of every episode (faint) and its moving average
 * (bright). With two agents both curves share the vertical scale, so their
 * heights can be compared directly.
 */
import { css, fmt, type RGB } from './colors';

export interface Series {
  label: string;
  color: RGB;
  values: number[];
}

const W = 640;
const H = 220;
const PAD = { l: 52, r: 12, t: 12, b: 26 };
const MAX_POINTS = 320;

/** Mean of each bucket, so thousands of episodes still draw as a few hundred points. */
function downsample(values: number[]): { x: number; y: number }[] {
  const n = values.length;
  if (n <= MAX_POINTS) return values.map((y, i) => ({ x: i, y }));
  const size = n / MAX_POINTS;
  const out = [];
  for (let b = 0; b < MAX_POINTS; b++) {
    const lo = Math.floor(b * size);
    const hi = Math.max(lo + 1, Math.floor((b + 1) * size));
    let sum = 0;
    for (let i = lo; i < hi; i++) sum += values[i];
    out.push({ x: (lo + hi - 1) / 2, y: sum / (hi - lo) });
  }
  return out;
}

function movingAverage(values: number[], window: number): number[] {
  const out: number[] = [];
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
    if (i >= window) sum -= values[i - window];
    out.push(sum / Math.min(i + 1, window));
  }
  return out;
}

export default function Chart({ series, unit, title }: { series: Series[]; unit: string; title: string }) {
  const n = Math.max(1, ...series.map((s) => s.values.length));
  const all = series.flatMap((s) => s.values);
  let lo = all.length ? Math.min(...all) : 0;
  let hi = all.length ? Math.max(...all) : 1;
  if (hi - lo < 1e-9) {
    lo -= 1;
    hi += 1;
  }
  const X = (i: number) => PAD.l + ((W - PAD.l - PAD.r) * i) / Math.max(1, n - 1);
  const Y = (v: number) => PAD.t + ((H - PAD.t - PAD.b) * (hi - v)) / (hi - lo);
  const window = Math.max(1, Math.round(n / 25));
  const path = (pts: { x: number; y: number }[]) => pts.map((p, i) => `${i ? 'L' : 'M'}${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join('');

  return (
    <figure className="w-full">
      <figcaption className="eyebrow mb-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-steel">
        <span>{title}</span>
        {series.length > 1 &&
          series.map((s) => (
            <span key={s.label} className="flex items-center gap-1.5 normal-case tracking-normal">
              <span className="inline-block h-0.5 w-4" style={{ background: css(s.color) }} />
              {s.label}
            </span>
          ))}
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label={title}>
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const v = lo + (hi - lo) * f;
          return (
            <g key={f}>
              <line x1={PAD.l} x2={W - PAD.r} y1={Y(v)} y2={Y(v)} stroke="var(--color-line)" />
              <text x={PAD.l - 8} y={Y(v) + 4} textAnchor="end" className="fill-steel font-mono" fontSize={10}>
                {fmt(v)}
              </text>
            </g>
          );
        })}
        <text x={(W + PAD.l) / 2} y={H - 6} textAnchor="middle" className="fill-steel font-mono" fontSize={10}>
          {all.length ? `${n} ${unit}${n === 1 ? '' : 's'}` : `no ${unit}s yet`}
        </text>
        {series.map((s) =>
          s.values.length ? (
            <g key={s.label}>
              <path d={path(downsample(s.values))} fill="none" stroke={css(s.color, 0.22)} strokeWidth={1} />
              <path
                d={path(downsample(movingAverage(s.values, window)))}
                fill="none"
                stroke={css(s.color)}
                strokeWidth={2}
                style={{ filter: `drop-shadow(0 0 5px ${css(s.color, 0.35)})` }}
              />
            </g>
          ) : null,
        )}
      </svg>
    </figure>
  );
}
