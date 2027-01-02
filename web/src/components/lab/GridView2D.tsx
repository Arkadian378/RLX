'use client';

/**
 * The grid seen from above, drawn on a canvas. It reads the engine on every
 * animation frame while something moves, and once per change otherwise.
 */
import { useEffect, useRef } from 'react';
import { MOVES, type Tile } from '@/rl/grid';
import { C, TEAM, css, fmt, inkOn, mix, valueScale, type RGB } from './colors';
import type { LabEngine } from './engine';
import type { ViewOptions } from './view';

interface Props {
  engine: LabEngine;
  index: number;
  options: ViewOptions;
  accent: RGB;
  /** Tile to paint with, when the world is being edited. */
  brush: Tile | null;
  onHover: (state: number | null) => void;
}

export default function GridView2D({ engine, index, options, accent, brush, onHover }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const propsRef = useRef({ options, accent, brush });

  useEffect(() => {
    const canvas = canvasRef.current!;
    const wrap = wrapRef.current!;
    const ctx = canvas.getContext('2d')!;
    let raf = 0;
    let size = { w: 0, h: 0, dpr: 1 };

    /** Match the canvas to its box and to the shape of the world (it changes when edited). */
    const fit = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = wrap.clientWidth;
      const layout = engine.world.layout;
      // As tall as the board asks for, but never taller than what fits on the screen with the controls.
      const h = Math.round(Math.min((w * layout.length) / layout[0].length, Math.max(320, window.innerHeight * 0.6)));
      if (w === size.w && h === size.h && dpr === size.dpr) return;
      size = { w, h, dpr };
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      canvas.style.height = `${h}px`;
    };

    const draw = () => {
      raf = 0;
      fit();
      const { w, h, dpr } = size;
      if (!w || index >= engine.panes.length) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      drawGrid(ctx, w, h, engine, index, propsRef.current);
      if (engine.running || engine.playback || engine.replaying || engine.play) raf = requestAnimationFrame(draw);
    };
    const request = () => {
      if (!raf) raf = requestAnimationFrame(draw);
    };

    const ro = new ResizeObserver(request);
    ro.observe(wrap);
    const unsub = engine.subscribe(request);
    request();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      unsub();
    };
  }, [engine, index]);

  // Redraw when display options change.
  useEffect(() => {
    propsRef.current = { options, accent, brush };
    engine.notify();
  }, [engine, options, accent, brush]);

  /** The state under the pointer. */
  const stateAt = (e: React.PointerEvent) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    const { layout } = engine.world;
    const g = geometry(rect.width, rect.height, layout.length, layout[0].length);
    const col = Math.floor((e.clientX - rect.left - g.x0) / g.cell);
    const row = Math.floor((e.clientY - rect.top - g.y0) / g.cell);
    if (row < 0 || col < 0 || row >= layout.length || col >= layout[0].length) return null;
    return row * layout[0].length + col;
  };

  const paint = (e: React.PointerEvent) => {
    const s = stateAt(e);
    onHover(s);
    if (brush && s !== null && e.buttons === 1) engine.paint(s, brush);
  };

  return (
    <div ref={wrapRef} className="relative w-full">
      <canvas
        ref={canvasRef}
        className={`block w-full ${brush ? 'cursor-crosshair touch-none' : ''}`}
        onPointerDown={paint}
        onPointerMove={paint}
        onPointerLeave={() => onHover(null)}
        role="img"
        aria-label="The grid world: values, policy and agent"
      />
    </div>
  );
}

function geometry(w: number, h: number, rows: number, cols: number) {
  const pad = 6;
  const cell = Math.min((w - 2 * pad) / cols, (h - 2 * pad) / rows);
  return { cell, x0: (w - cell * cols) / 2, y0: (h - cell * rows) / 2 };
}

function drawGrid(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  engine: LabEngine,
  index: number,
  { options, accent, brush }: { options: ViewOptions; accent: RGB; brush: Tile | null },
) {
  const pane = engine.panes[index];
  const env = pane.env;
  const { rows, cols } = env;
  const { cell, x0, y0 } = geometry(w, h, rows, cols);
  const crowd = engine.playback?.kind === 'crowd';
  const bare = engine.hidesValues(brush);
  const agent = engine.beliefs(index);
  const V = (options.layer === 'trace' && agent.traces?.()) || agent.values();
  const Q = options.layer === 'q' ? agent.qValues() : null;
  const pi = agent.policy();
  const live = (s: number) => !'#GH'.includes(env.tile(s));
  const vs = valueScale(V, live);
  const qs = Q ? valueScale(Q.flatMap((q, s) => (live(s) ? Array.from(q) : [])), () => true) : null;
  const trained = engine.countShown(index) > 0;
  const gap = Math.max(1, cell * 0.06);
  const k = cell / 60;
  // A canvas does not resolve CSS variables in a font.
  const colorOf = (i: number): RGB => (engine.team ? TEAM[i % TEAM.length] : accent);
  const order = { S: 0, G: 0 }; // in a team, the first S and the first G belong to agent 1, and so on
  const mono = getComputedStyle(document.documentElement).getPropertyValue('--font-jetbrains') || 'monospace';

  for (let s = 0; s < env.nStates; s++) {
    const [r, c] = env.toCell(s);
    const x = x0 + c * cell;
    const y = y0 + r * cell;
    const t = env.tile(s);
    const inner = { x: x + gap / 2, y: y + gap / 2, w: cell - gap, h: cell - gap };

    // Base tile
    let base: RGB = C.tile;
    // A wall is not a state: a hole in the board, so it never looks like a low value.
    if (t === '#') base = C.ink;
    else if (t === 'C') base = [34, 56, 70];
    else if (!crowd && !bare && options.layer !== 'q' && options.layer !== 'plain' && live(s)) base = vs.color(V[s]);
    ctx.fillStyle = css(base);
    roundRect(ctx, inner.x, inner.y, inner.w, inner.h, cell * 0.08);
    ctx.fill();

    if (t === '#') {
      ctx.strokeStyle = css(C.steel, 0.4);
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    if (t === 'C') hatch(ctx, inner, cell);

    // Q triangles
    if (Q && qs && live(s) && !crowd && !bare) {
      const cx = x + cell / 2;
      const cy = y + cell / 2;
      const corners = [
        [inner.x, inner.y, inner.x + inner.w, inner.y],
        [inner.x + inner.w, inner.y, inner.x + inner.w, inner.y + inner.h],
        [inner.x + inner.w, inner.y + inner.h, inner.x, inner.y + inner.h],
        [inner.x, inner.y + inner.h, inner.x, inner.y],
      ];
      for (let a = 0; a < 4; a++) {
        const [ax, ay, bx, by] = corners[a];
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.closePath();
        ctx.fillStyle = css(qs.color(Q[s][a]));
        ctx.fill();
        ctx.strokeStyle = css(C.ink, 0.6);
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    // Special tiles
    const cx = x + cell / 2;
    const cy = y + cell / 2;
    if (t === 'G') {
      ctx.save();
      ctx.shadowColor = css(C.gold);
      ctx.shadowBlur = 18 * k;
      ctx.fillStyle = css(C.gold);
      const d = cell * 0.26;
      ctx.beginPath();
      ctx.moveTo(cx, cy - d);
      ctx.lineTo(cx + d, cy);
      ctx.lineTo(cx, cy + d);
      ctx.lineTo(cx - d, cy);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
      if (engine.team) {
        ctx.strokeStyle = css(colorOf(order.G++));
        ctx.lineWidth = Math.max(1.5, 3 * k);
        roundRect(ctx, inner.x + 1, inner.y + 1, inner.w - 2, inner.h - 2, cell * 0.08);
        ctx.stroke();
      }
    } else if (t === 'H') {
      ctx.save();
      ctx.shadowColor = css(C.ice);
      ctx.shadowBlur = 14 * k;
      ctx.strokeStyle = css(C.ice);
      ctx.lineWidth = Math.max(2, 4 * k);
      ctx.beginPath();
      ctx.arc(cx, cy, cell * 0.28, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    } else if (t === 'S') {
      ctx.strokeStyle = engine.team ? css(colorOf(order.S++), 0.9) : css(C.frost, 0.9);
      ctx.lineWidth = Math.max(1.5, 2.5 * k);
      roundRect(ctx, inner.x + 1, inner.y + 1, inner.w - 2, inner.h - 2, cell * 0.08);
      ctx.stroke();
    }

    // Value label, in the corner: paths and arrows run through the middle.
    if (options.labels && !crowd && !bare && live(s) && cell >= 38 && options.layer === 'values') {
      const size = Math.round(Math.min(15, Math.max(9, 11 * k)));
      ctx.fillStyle = css(inkOn(base), 0.8);
      ctx.font = `${size}px ${mono}`;
      ctx.textAlign = 'left';
      ctx.fillText(fmt(V[s]), inner.x + size * 0.6, inner.y + size * 1.4);
    }

    // Policy arrows: the greedy actions
    if (options.arrows && !crowd && !bare && live(s) && trained && pane.info.id !== 'random') {
      const p = pi[s];
      const best = Math.max(...p);
      if (best > Math.min(...p) + 1e-9) {
        for (let a = 0; a < 4; a++) if (p[a] >= best - 1e-9) arrow(ctx, cx, cy, a, cell, inkOn(Q && qs ? qs.color(Q[s][a]) : base));
        // "Stay", for the agents that can wait: a dot.
        if (p.length > 4 && p[4] >= best - 1e-9) {
          ctx.fillStyle = css(inkOn(base), 0.92);
          ctx.beginPath();
          ctx.arc(cx, cy, cell * 0.08, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  }

  // The cell that the formula is speaking of
  if (engine.spot !== null && engine.spot < env.nStates) {
    const [r, c] = env.toCell(engine.spot);
    ctx.strokeStyle = css(C.blush);
    ctx.lineWidth = Math.max(2, 4 * k);
    roundRect(ctx, x0 + c * cell + gap / 2, y0 + r * cell + gap / 2, cell - gap, cell - gap, cell * 0.08);
    ctx.stroke();
  }

  // Trail of the last episode, one per agent
  const trails = crowd || bare || !options.trail ? [] : engine.trails(index);
  trails.forEach((trail, i) => {
    if (trail.length < 2) return;
    // Side by side in the corridors a team shares, instead of one on top of the other.
    const side = (i - (trails.length - 1) / 2) * cell * 0.12;
    ctx.save();
    ctx.translate(side, side);
    ctx.strokeStyle = engine.team || i ? css(colorOf(i), 0.85) : css(C.frost, 0.85);
    ctx.shadowColor = css(C.ink);
    ctx.shadowBlur = 8 * k;
    ctx.lineWidth = Math.max(1.5, 3 * k);
    ctx.lineJoin = 'round';
    ctx.beginPath();
    let prev = -1;
    for (const s of trail) {
      const [r, c] = env.toCell(s);
      const px = x0 + (c + 0.5) * cell;
      const py = y0 + (r + 0.5) * cell;
      const [pr, pc] = prev >= 0 ? env.toCell(prev) : [r, c];
      if (prev < 0 || Math.abs(pr - r) + Math.abs(pc - c) > 1) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
      prev = s;
    }
    ctx.stroke();
    ctx.restore();
  });

  // Agents
  const markers = bare ? [] : engine.markers(index);
  const many = crowd;
  markers.forEach((m, i) => {
    // Spread a crowd inside the cell so a hundred agents do not hide each other.
    const jx = many ? (hash(i * 2 + 1) - 0.5) * 0.62 : 0;
    const jy = many ? (hash(i * 2 + 7) - 0.5) * 0.62 : 0;
    const apart = engine.play?.rival ? (m.you ? -0.12 : 0.12) : 0;
    const px = x0 + (m.col + 0.5 + jx + apart) * cell;
    const py = y0 + (m.row + 0.5 + jy + apart) * cell;
    const color = m.fate === 'goal' ? C.gold : m.fate === 'hole' ? mix(C.ice, C.ink, 0.4) : m.you ? C.frost : colorOf(m.agent);
    const rad = many ? Math.max(2.2, cell * 0.075) : cell * 0.2;
    // A dark ring keeps the agent visible on tiles of its own colour.
    ctx.fillStyle = css(C.ink, many ? 0.55 : 0.75);
    ctx.beginPath();
    ctx.arc(px, py, rad * 1.45, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = css(color);
    ctx.beginPath();
    ctx.arc(px, py, rad, 0, Math.PI * 2);
    ctx.fill();
  });
}

function arrow(ctx: CanvasRenderingContext2D, cx: number, cy: number, a: number, cell: number, color: RGB) {
  const [dr, dc] = MOVES[a];
  const len = cell * 0.3;
  const ex = cx + dc * len;
  const ey = cy + dr * len;
  const sx = cx - dc * len * 0.35;
  const sy = cy - dr * len * 0.35;
  ctx.strokeStyle = css(color, 0.92);
  ctx.fillStyle = css(color, 0.92);
  ctx.lineWidth = Math.max(1.5, cell * 0.045);
  ctx.beginPath();
  ctx.moveTo(sx, sy);
  ctx.lineTo(ex - dc * cell * 0.06, ey - dr * cell * 0.06);
  ctx.stroke();
  const hw = cell * 0.09;
  ctx.beginPath();
  ctx.moveTo(ex + dc * cell * 0.03, ey + dr * cell * 0.03);
  ctx.lineTo(ex - dc * hw * 1.4 - dr * hw, ey - dr * hw * 1.4 + dc * hw);
  ctx.lineTo(ex - dc * hw * 1.4 + dr * hw, ey - dr * hw * 1.4 - dc * hw);
  ctx.closePath();
  ctx.fill();
}

function hatch(ctx: CanvasRenderingContext2D, r: { x: number; y: number; w: number; h: number }, cell: number) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(r.x, r.y, r.w, r.h);
  ctx.clip();
  ctx.strokeStyle = css(C.ice, 0.6);
  ctx.lineWidth = Math.max(1, cell * 0.03);
  const step = cell * 0.18;
  for (let d = -r.h; d < r.w; d += step) {
    ctx.beginPath();
    ctx.moveTo(r.x + d, r.y + r.h);
    ctx.lineTo(r.x + d + r.h, r.y);
    ctx.stroke();
  }
  ctx.restore();
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

/** A fixed pseudo-random number in [0, 1) for each integer: stable jitter. */
function hash(i: number) {
  const x = Math.sin(i * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}
