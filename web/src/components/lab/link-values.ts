/** The numbers of a link, and back. Links are typed by people too: what is unknown or not a number is dropped, the rest is kept in range. */
export type Values = Record<string, number>;

export function paramsIn(query: URLSearchParams, ranges: Record<string, readonly [number, number]>): Values {
  const out: Values = {};
  for (const [key, [min, max]] of Object.entries(ranges)) {
    const raw = query.get(key);
    const v = Number(raw);
    if (raw !== null && raw !== '' && Number.isFinite(v)) out[key] = Math.max(min, Math.min(max, v));
  }
  return out;
}

/** Only what differs from the defaults. */
export function linkOf(values: Record<string, number | string | undefined>, defaults: Record<string, number | string> = {}): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(values)) if (v !== undefined && v !== defaults[k]) q.set(k, typeof v === 'number' ? String(Number(v.toPrecision(6))) : v);
  return q.toString();
}
