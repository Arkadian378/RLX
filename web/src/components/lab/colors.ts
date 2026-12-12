/**
 * Colours shared by the 2D and 3D views, so both tell the same story.
 *
 * Values are coloured relative to the others on the grid:
 *  - when some are negative and some positive, magenta is bad, cyan is good,
 *    and 0 is dark (each side scaled by the largest magnitude);
 *  - when all have the same sign, the range is stretched from violet (worst)
 *    to cyan (best), so differences stay visible even if every value is small.
 */
export type RGB = [number, number, number];

export const C = {
  ink: [5, 5, 10] as RGB,
  tile: [20, 20, 38] as RGB,
  wall: [44, 44, 74] as RGB,
  cyan: [0, 240, 255] as RGB,
  magenta: [255, 0, 85] as RGB,
  violet: [112, 0, 255] as RGB,
  gold: [255, 200, 61] as RGB,
  white: [235, 240, 255] as RGB,
  mist: [139, 139, 167] as RGB,
};

export const css = ([r, g, b]: RGB, a = 1) => `rgba(${r | 0}, ${g | 0}, ${b | 0}, ${a})`;
export const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

/** Lowest stretch position: the worst value is violet, not black. */
const LOW = 0.2;

export interface ValueScale {
  /** In [-1, 1] when signs are mixed, in [LOW, 1] otherwise. 0 means "no information". */
  t: (v: number) => number;
  color: (v: number) => RGB;
  /** Height for the 3D view, in [0, 1]. */
  height: (v: number) => number;
  min: number;
  max: number;
  mixed: boolean;
}

export function valueScale(values: ArrayLike<number>, include: (s: number) => boolean): ValueScale {
  let min = Infinity;
  let max = -Infinity;
  for (let s = 0; s < values.length; s++) {
    if (!include(s)) continue;
    min = Math.min(min, values[s]);
    max = Math.max(max, values[s]);
  }
  if (!Number.isFinite(min)) min = max = 0;
  const mixed = min < 0 && max > 0;
  const flat = Math.abs(max - min) < 1e-12;
  const span = Math.max(Math.abs(min), Math.abs(max)) || 1;

  const t = (v: number) => {
    if (flat) return min === 0 ? 0 : LOW + (1 - LOW) * 0.5;
    if (mixed) return v / span;
    return LOW + ((1 - LOW) * (v - min)) / (max - min);
  };
  const color = (v: number): RGB => {
    const x = t(v);
    if (x === 0) return C.tile;
    if (mixed) return x < 0 ? mix(C.tile, C.magenta, Math.min(1, -x) * 0.9) : mix(C.tile, C.cyan, Math.min(1, x) * 0.9);
    // violet -> blue -> cyan
    return x < 0.6 ? mix(C.violet, [40, 110, 255], (x - LOW) / (0.6 - LOW)) : mix([40, 110, 255], C.cyan, (x - 0.6) / 0.4);
  };
  const height = (v: number) => {
    if (flat) return min === 0 ? 0 : 0.5;
    return (v - min) / (max - min);
  };
  return { t, color, height, min, max, mixed };
}

/** Format a value for labels: short, but never misleading. */
export function fmt(v: number): string {
  if (!Number.isFinite(v)) return '–';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toFixed(2);
}
