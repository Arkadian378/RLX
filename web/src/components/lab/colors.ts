/**
 * Colours shared by the 2D and 3D views, so both tell the same story.
 *
 * Values are coloured relative to the others on the grid:
 *  - when some are negative and some positive, cold cyan is bad, crimson is
 *    good, and 0 is dark (each side scaled by the largest magnitude);
 *  - when all have the same sign, the range is stretched from deep violet
 *    (worst) through crimson to ember (best), so differences stay visible even if
 *    every value is small.
 */
export type RGB = [number, number, number];

export const C = {
  ink: [0, 0, 0] as RGB,
  tile: [16, 8, 20] as RGB,
  wall: [44, 18, 52] as RGB,
  crimson: [220, 20, 60] as RGB,
  ember: [255, 138, 61] as RGB,
  wine: [70, 24, 140] as RGB,
  gold: [245, 197, 66] as RGB,
  /** The second voice, from the portfolio: the rival learner. */
  violet: [169, 112, 255] as RGB,
  /** The cold counterpart: negative values, the random baseline, ice, holes and the cliff. */
  cyan: [63, 230, 242] as RGB,
  white: [248, 238, 240] as RGB,
  mist: [156, 152, 168] as RGB,
};

export const css = ([r, g, b]: RGB, a = 1) => `rgba(${r | 0}, ${g | 0}, ${b | 0}, ${a})`;
export const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

/** Lowest stretch position: the worst value is wine, not black. */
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
    if (mixed) {
      if (x < 0) return mix(C.tile, C.cyan, Math.min(1, -x) * 0.85);
      return x < 0.55 ? mix(C.tile, C.crimson, x / 0.55) : mix(C.crimson, C.ember, (x - 0.55) / 0.45);
    }
    // wine -> crimson -> ember
    return x < 0.6 ? mix(C.wine, C.crimson, (x - LOW) / (0.6 - LOW)) : mix(C.crimson, C.ember, (x - 0.6) / 0.4);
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
