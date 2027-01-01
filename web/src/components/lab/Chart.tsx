'use client';

/**
 * Learning curves: the return of every episode (faint) and its moving average
 * (bright). With two agents both curves share the vertical scale, so their
 * heights can be compared directly.
 */
import { Curve } from '@/rl/curve';
import { C, css, fmt, type RGB } from './colors';

export interface Series {
  label: string;
  color: RGB;
  values: Curve | readonly number[];
}

const W = 640;
const H = 220;
const PAD = { l: 52, r: 12, t: 12, b: 26 };

type Point = { x: number; y: number };

/** Mean of the last `window` points, for each point. */
function movingAverage(points: Point[], window: number): Point[] {
  let sum = 0;
  return points.map(({ x, y }, i) => {
    sum += y;
    if (i >= window) sum -= points[i - window].y;
    return { x, y: sum / Math.min(i + 1, window) };
  });
}

interface Props {
  series: Series[];
  unit: string;
  title: string;
  /** An episode to mark with a vertical line: where the time machine is. */
  cursor?: number | null;
  /** The values are already averages: one line each, as they are. */
  raw?: boolean;
}

export default function Chart({ series, unit, title, cursor = null, raw = false }: Props) {
  const curves = series.map((s) => ({ ...s, points: (s.values instanceof Curve ? s.values : Curve.of(s.values)).points() }));
  const n = Math.max(1, ...series.map((s) => s.values.length));
  // A few hundred points per curve, however long the training: safe to spread.
  const all = curves.flatMap((s) => s.points.map((p) => p.y));
  let lo = all.length ? Math.min(...all) : 0;
  let hi = all.length ? Math.max(...all) : 1;
  if (hi - lo < 1e-9) {
    lo -= 1;
    hi += 1;
  }
  const X = (i: number) => PAD.l + ((W - PAD.l - PAD.r) * i) / Math.max(1, n - 1);
  const Y = (v: number) => PAD.t + ((H - PAD.t - PAD.b) * (hi - v)) / (hi - lo);
  const path = (pts: Point[]) => pts.map((p, i) => `${i ? 'L' : 'M'}${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join('');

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
        {curves.map((s) =>
          s.points.length ? (
            <g key={s.label}>
              {!raw && <path d={path(s.points)} fill="none" stroke={css(s.color, 0.22)} strokeWidth={1} />}
              <path
                d={path(raw ? s.points : movingAverage(s.points, Math.max(1, Math.round(s.points.length / 25))))}
                fill="none"
                stroke={css(s.color)}
                strokeWidth={2}
                style={{ filter: `drop-shadow(0 0 5px ${css(s.color, 0.35)})` }}
              />
            </g>
          ) : null,
        )}
        {cursor !== null && (
          <g>
            <line x1={X(Math.max(0, cursor - 1))} x2={X(Math.max(0, cursor - 1))} y1={PAD.t} y2={H - PAD.b} stroke={css(C.frost, 0.8)} strokeWidth={1.5} />
            <circle cx={X(Math.max(0, cursor - 1))} cy={PAD.t} r={3.5} fill={css(C.frost)} />
          </g>
        )}
      </svg>
    </figure>
  );
}
