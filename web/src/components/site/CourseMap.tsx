'use client';

/**
 * The course as a graph: the families of methods in the order of the book, each
 * with its algorithms around it. Pointing at a node keeps it and its neighbours
 * lit and dims the rest. Wide screens only: the page shows a list on small ones.
 */
import { useState } from 'react';
import Link from 'next/link';
import { FAMILIES, LESSONS } from '@/rl/registry';

const W = 1200;
const H = 600;

/** Where things sit, by hand: each family, then the algorithms around it in registry order. */
const PLACE: Record<string, { hub: [number, number]; around: [number, number][] }> = {
  bandits: { hub: [80, 330], around: [[62, 205]] },
  dp: { hub: [215, 215], around: [[125, 95], [250, 62], [335, 130]] },
  mc: { hub: [330, 385], around: [[225, 470]] },
  td: { hub: [465, 240], around: [[405, 105], [515, 72], [585, 150]] },
  nstep: { hub: [565, 400], around: [[455, 480]] },
  planning: { hub: [700, 225], around: [[655, 75], [760, 62], [850, 105], [825, 185]] },
  approx: { hub: [705, 430], around: [[600, 545]] },
  traces: { hub: [820, 335], around: [[765, 525], [860, 560]] },
  deep: { hub: [965, 415], around: [[935, 520], [1010, 548], [1080, 515], [1140, 440], [1090, 365], [925, 305]] },
  marl: { hub: [1035, 215], around: [[935, 135], [975, 55], [1085, 45], [1160, 120], [1125, 268]] },
};

interface Node {
  id: string;
  family: string;
  label: string;
  x: number;
  y: number;
  href?: string;
  /** Place in the book, for a family. */
  order?: number;
  /** A lesson without its lab yet: drawn hollow, but it opens. */
  soon?: boolean;
}

const NODES: Node[] = FAMILIES.flatMap((f, i) => {
  const { hub, around } = PLACE[f.id];
  const items = LESSONS.filter((a) => a.family === f.id).map((a) => ({ id: a.id, label: a.name, href: `/learn/${a.id}` }));
  return [
    { id: f.id, family: f.id, label: f.label, x: hub[0], y: hub[1], order: i + 1, soon: f.soon },
    ...items.map((item, k) => ({ ...item, id: `${f.id}/${item.id}`, family: f.id, x: around[k][0], y: around[k][1], soon: f.soon })),
  ];
});
const HUBS = NODES.filter((n) => n.order);
const EDGES = [
  ...HUBS.slice(1).map((n, i) => ({ a: HUBS[i], b: n, spine: true })),
  ...NODES.filter((n) => !n.order).map((n) => ({ a: HUBS.find((h) => h.family === n.family)!, b: n, spine: false })),
];

/** Two lines for long names, split at the space nearest the middle. */
function lines(label: string): string[] {
  if (label.length < 17) return [label];
  const spaces = [...label.matchAll(/ /g)].map((m) => m.index);
  const cut = spaces.sort((a, b) => Math.abs(a - label.length / 2) - Math.abs(b - label.length / 2))[0];
  return cut === undefined ? [label] : [label.slice(0, cut), label.slice(cut + 1)];
}

export default function CourseMap() {
  const [over, setOver] = useState<string | null>(null);
  const lit = new Set<string>();
  if (over) {
    lit.add(over);
    for (const { a, b } of EDGES) {
      if (a.id === over) lit.add(b.id);
      if (b.id === over) lit.add(a.id);
    }
  }
  const dim = (on: boolean) => ({ opacity: over && !on ? 0.22 : 1, transition: 'opacity 0.25s' });

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="group" aria-label="Map of the course">
      {EDGES.map(({ a, b, spine }) => {
        const on = over === a.id || over === b.id;
        return (
          <line
            key={`${a.id}>${b.id}`}
            x1={a.x}
            y1={a.y}
            x2={b.x}
            y2={b.y}
            className={on ? 'stroke-flare' : spine && !b.soon ? 'stroke-crimson' : 'stroke-[#414B5C]'}
            strokeWidth={spine ? 2 : 1.25}
            strokeDasharray={b.soon ? '3 6' : undefined}
            style={dim(on)}
          />
        );
      })}
      {NODES.map((n) => {
        const r = n.order ? 17 : 6.5;
        const text = lines(n.label);
        const body = (
          <g
            style={dim(lit.has(n.id))}
            onPointerEnter={() => setOver(n.id)}
            onPointerLeave={() => setOver(null)}
            className={n.href ? 'group cursor-pointer' : undefined}
          >
            {/* A generous target around a small dot. */}
            <circle cx={n.x} cy={n.y} r={r + 14} fill="transparent" />
            <circle
              cx={n.x}
              cy={n.y}
              r={r}
              strokeWidth={1.5}
              className={
                n.soon
                  ? `fill-ink stroke-[#566175] ${n.order ? '' : 'transition-colors group-hover:fill-flare group-hover:stroke-flare'}`
                  : n.order
                    ? 'fill-crimson stroke-crimson'
                    : 'fill-frost stroke-frost transition-colors group-hover:fill-flare group-hover:stroke-flare'
              }
            />
            {n.order && (
              <text x={n.x} y={n.y + 5} textAnchor="middle" fontSize={14} fontWeight={650} className={n.soon ? 'fill-steel' : 'fill-frost'}>
                {n.order}
              </text>
            )}
            <text
              x={n.x}
              textAnchor="middle"
              fontSize={n.order ? 15 : 14}
              fontWeight={n.order ? 600 : 450}
              stroke="var(--color-ink)"
              strokeWidth={5}
              paintOrder="stroke"
              className={n.soon ? `fill-steel ${n.order ? '' : 'group-hover:fill-blush'}` : n.order ? 'fill-frost' : 'fill-blush'}
            >
              {text.map((line, i) => (
                <tspan key={line} x={n.x} y={n.y + r + 19 + i * 17}>
                  {line}
                </tspan>
              ))}
            </text>
          </g>
        );
        return n.href ? (
          <Link key={n.id} href={n.href} onFocus={() => setOver(n.id)} onBlur={() => setOver(null)}>
            {body}
          </Link>
        ) : (
          <g key={n.id}>{body}</g>
        );
      })}
    </svg>
  );
}
