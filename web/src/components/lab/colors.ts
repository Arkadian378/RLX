/**
 * The colours of everything that is data, shared by the 2D and 3D views so both
 * tell the same story. The interface tokens are in app/globals.css.
 *
 * Slate is matter (tiles, walls), crimson is signal (the agent, its path, what
 * it values). Values are coloured relative to the others on the grid:
 *  - when some are negative and some positive, cold ice is bad, crimson is
 *    good, and 0 is the bare tile (each side scaled by the largest magnitude);
 *  - when all have the same sign, the range is stretched from slate (worst)
 *    through crimson to blush (best), so differences stay visible even if
 *    every value is small. It gets lighter all the way, so it also reads
 *    without telling the hues apart.
 */
export type RGB = [number, number, number];

export const C = {
  ink: [15, 18, 25] as RGB,
  tile: [29, 34, 45] as RGB,
  wall: [66, 75, 92] as RGB,
  slate: [46, 52, 64] as RGB,
  crimson: [193, 18, 63] as RGB,
  /** Crimson as light: thin lines and small marks, where the plain one is too dark. */
  flare: [240, 58, 104] as RGB,
  blush: [246, 194, 207] as RGB,
  gold: [255, 207, 107] as RGB,
  /** The rival learner: the one clear voice next to crimson. */
  frost: [238, 241, 245] as RGB,
  /** Cold: negative values, ice, holes and the cliff. */
  ice: [116, 196, 232] as RGB,
  /** Neutral: the random baseline, agents that ran out of steps. */
  steel: [139, 151, 166] as RGB,
};

/** The agents of a team, in order: their marker, their path, and the mark on their start and their goal. */
export const TEAM: RGB[] = [C.flare, C.frost, C.ice];

/** The colour of a learner: steel for the random baseline, frost for the one compared with, flare for the main one. */
export const accentOf = (algoId: string, rival: boolean): RGB => (algoId === 'random' ? C.steel : rival ? C.frost : C.flare);

export const css = ([r, g, b]: RGB, a = 1) => `rgba(${r | 0}, ${g | 0}, ${b | 0}, ${a})`;
export const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

const linear = (v: number) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
/** A colour as light for three.js materials, in linear space: k above 1 makes it bloom. */
export const light = (rgb: RGB, k = 1): RGB => [linear(rgb[0] / 255) * k, linear(rgb[1] / 255) * k, linear(rgb[2] / 255) * k];

/** Perceived brightness, 0 to 1. */
const luma = ([r, g, b]: RGB) => (0.299 * r + 0.587 * g + 0.114 * b) / 255;
/** The colour for arrows and numbers on a tile: light on dark tiles, dark on light ones. */
export const inkOn = (tile: RGB): RGB => (luma(tile) > 0.5 ? C.ink : C.frost);

/** Lowest stretch position: the worst value is still lighter than an empty tile. */
const LOW = 0.12;
const PEAK = 0.62;

/** A value's place in [0, 1], worst to best, as a colour: slate, crimson, blush. */
export function ramp(x: number): RGB {
  const t = Math.max(0, Math.min(1, x));
  return t < PEAK ? mix([58, 66, 84], C.crimson, t / PEAK) : mix(C.crimson, C.blush, (t - PEAK) / (1 - PEAK));
}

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
      if (x < 0) return mix(C.tile, C.ice, Math.min(1, -x) * 0.85);
      return x < PEAK ? mix(C.tile, C.crimson, x / PEAK) : mix(C.crimson, C.blush, (x - PEAK) / (1 - PEAK));
    }
    return ramp((x - LOW) / (1 - LOW));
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
