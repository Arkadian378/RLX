'use client';

/**
 * Inside the network: every unit is a light, brighter the more it is on;
 * threads are the strongest weights, and signals run along those in use. It
 * thinks about what the agent is looking at, step by step. Point at a unit to
 * see its neighbours, and where in the world it switches on.
 */
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { Bloom, EffectComposer } from '@react-three/postprocessing';
import type { NetworkInfo } from '@/rl/agent';
import { MLP } from '@/rl/nn';
import { Rng } from '@/rl/random';
import { GROUND } from '@/components/scene/look';
import { C, css, light, mix, ramp, type RGB } from './colors';
import { Constellation, type Shape } from './constellation';
import type { LabEngine } from './engine';
import { Segmented } from './ui';

/** Frames between two looks at which weights are the strongest. */
const RELINK = 30;
/** How close the pointer has to be to a unit, in pixels. */
const REACH = 22;

const nodeVertex = /* glsl */ `
  attribute vec3 tint;
  attribute vec2 look; // size, brightness
  uniform float uPixels;
  varying vec3 vTint;
  varying float vOn;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = max(2.0, look.x * uPixels / -mv.z);
    vTint = tint;
    vOn = look.y;
  }
`;
const nodeFragment = /* glsl */ `
  varying vec3 vTint;
  varying float vOn;
  void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    if (d > 1.0) discard;
    float core = smoothstep(0.42, 0.34, d);
    float halo = pow(1.0 - d, 2.6) * 0.55;
    gl_FragColor = vec4(vTint * (core * (0.3 + 1.3 * vOn) + halo * vOn), core * (0.35 + 0.65 * vOn) + halo * vOn);
    #include <colorspace_fragment>
  }
`;
const edgeVertex = /* glsl */ `
  attribute vec3 tint;
  attribute vec3 flow; // 0 to 1 along the edge, phase, strength
  varying vec3 vTint;
  varying vec3 vFlow;
  void main() {
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    vTint = tint;
    vFlow = flow;
  }
`;
const edgeFragment = /* glsl */ `
  uniform float uTime;
  varying vec3 vTint;
  varying vec3 vFlow;
  void main() {
    // A signal from the input side to the output side, as strong as what the edge carries.
    float d = fract(vFlow.x * 0.8 - uTime * 0.55 + vFlow.y);
    float signal = smoothstep(0.82, 1.0, d) * vFlow.z;
    gl_FragColor = vec4(vTint * (1.0 + 3.0 * signal), 0.07 + 0.4 * vFlow.z + 0.5 * signal);
    #include <colorspace_fragment>
  }
`;

interface Props {
  engine: LabEngine;
  /** Which pane. */
  index: number;
}

const noSubscription = () => () => {};

export default function NetworkView({ engine, index }: Props) {
  const [which, setWhich] = useState(0);
  const [shape, setShape] = useState<Shape>('layers');
  const [unit, setUnit] = useState<number | null>(null);
  const [visible, setVisible] = useState(false);
  const wrap = useRef<HTMLDivElement>(null);
  const names = useRef<HTMLDivElement>(null);
  const calm = useSyncExternalStore(noSubscription, () => window.matchMedia('(prefers-reduced-motion: reduce)').matches, () => true);
  const infos = engine.networks(index);
  const network = Math.min(which, infos.length - 1);
  const info = infos[network];

  // Draws all the time, but only while somebody can see it.
  useEffect(() => {
    const io = new IntersectionObserver(([e]) => setVisible(e.isIntersecting));
    io.observe(wrap.current!);
    return () => io.disconnect();
  }, []);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <Segmented
          value={String(network)}
          options={infos.map((n, i) => [String(i), n.name] as const)}
          onChange={(i) => {
            setWhich(Number(i));
            setUnit(null);
          }}
        />
        <Segmented
          value={shape}
          options={[
            ['layers', 'layers'],
            ['free', 'free graph'],
          ]}
          onChange={setShape}
        />
        <span className="flex items-center gap-3 text-xs text-steel">
          <Key color={C.flare}>excites</Key>
          <Key color={C.ice}>inhibits</Key>
          <span className="hidden sm:inline">drag a unit, or the background to orbit</span>
        </span>
      </div>
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_250px]">
        <div ref={wrap} className="viewport h-[clamp(320px,58vh,600px)] overflow-hidden rounded-lg bg-ink" data-live={engine.running}>
          <Canvas frameloop={visible ? 'always' : 'never'} dpr={[1, 2]} camera={{ position: [2.8, 2.9, 11.4], fov: 42 }} gl={{ antialias: true, powerPreference: 'high-performance' }}>
            <color attach="background" args={[GROUND]} />
            {/* A different network is a different graph. */}
            <Graph key={`${info.name}/${info.net.sizes.join('-')}`} engine={engine} index={index} network={network} info={info} shape={shape} unit={unit} onUnit={setUnit} names={names} />
            <OrbitControls makeDefault enablePan={false} autoRotate={!calm && unit === null} autoRotateSpeed={0.5} minDistance={3} maxDistance={24} />
            <EffectComposer>
              <Bloom mipmapBlur intensity={0.9} luminanceThreshold={0.25} luminanceSmoothing={0.4} />
            </EffectComposer>
          </Canvas>
          <div ref={names} className="pointer-events-none absolute inset-0 overflow-hidden font-mono text-xs text-frost [text-shadow:0_0_6px_var(--color-ink)]">
            {/* The hypernetwork of QMIX has dozens of outputs: their names would hide the graph. */}
            {(info.outputs.length <= 6 ? info.outputs : []).map((name) => (
              <span key={name} className="absolute top-0 left-0">
                {name}
              </span>
            ))}
          </div>
        </div>
        <Inspector engine={engine} index={index} network={network} info={info} unit={unit} />
      </div>
    </div>
  );
}

function Key({ color, children }: { color: RGB; children: React.ReactNode }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className="h-0.5 w-4 rounded" style={{ background: css(color) }} /> {children}
    </span>
  );
}

/** A copy of the network to think with, so looking never disturbs the learning. */
function useCopy(info: NetworkInfo): MLP {
  const sizes = info.net.sizes.join('-');
  return useMemo(() => new MLP(sizes.split('-').map(Number), new Rng(0)), [sizes]);
}

/** Layer and place of a unit, and what to call it. */
function nameOf(info: NetworkInfo, unit: number): { layer: number; k: number; name: string } {
  const { sizes } = info.net;
  let k = unit;
  let layer = 0;
  while (k >= sizes[layer]) k -= sizes[layer++];
  const name = layer === 0 ? info.inputs[k] : layer === sizes.length - 1 ? info.outputs[k] : `hidden ${layer}, unit ${k + 1}`;
  return { layer, k, name };
}

const _p = new THREE.Vector3();

interface GraphProps extends Props {
  /** One label for each output, moved here and drawn by the page. */
  names: React.RefObject<HTMLDivElement | null>;
  network: number;
  info: NetworkInfo;
  shape: Shape;
  unit: number | null;
  onUnit: (unit: number | null) => void;
}

function Graph({ engine, index, network, info, shape, unit, onUnit, names }: GraphProps) {
  const copy = useCopy(info);
  const [graph] = useState(() => new Constellation(info.net.sizes));
  const { camera, gl, size, viewport } = useThree();
  const controls = useThree((s) => s.controls) as { enabled: boolean } | null;
  const still = useMemo(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches, []);
  const nodes = useRef<THREE.Points>(null);
  const threads = useRef<THREE.LineSegments>(null);
  const frame = useRef(0);
  const lit = useRef(new Float32Array(graph.n));
  const focus = useRef(new Float32Array(graph.n).fill(1));

  const maxEdges = 3 * info.net.sizes.slice(1).reduce((a, b) => a + b, 0);
  const geometry = useMemo(() => {
    const make = (n: number, extra: string, k: number) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
      g.setAttribute('tint', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
      g.setAttribute(extra, new THREE.BufferAttribute(new Float32Array(k * n), k));
      return g;
    };
    return { nodes: make(graph.n, 'look', 2), edges: make(2 * maxEdges, 'flow', 3) };
  }, [graph, maxEdges]);
  const uniforms = useMemo(() => ({ nodes: { uPixels: { value: 1 } }, edges: { uTime: { value: 0 } } }), []);

  useEffect(() => {
    graph.warm(1); // the shape changed: let everything find its new place
  }, [graph, shape]);

  // Pointing and dragging, by the distance on screen: a unit is a small target.
  useEffect(() => {
    const el = gl.domElement;
    const v = new THREE.Vector3();
    const plane = new THREE.Plane();
    const ray = new THREE.Raycaster();
    const nearest = (e: PointerEvent) => {
      const box = el.getBoundingClientRect();
      let best = -1;
      let reach = REACH;
      for (let i = 0; i < graph.n; i++) {
        v.fromArray(graph.at, 3 * i).project(camera);
        const d = Math.hypot(((v.x + 1) / 2) * box.width - (e.clientX - box.left), ((1 - v.y) / 2) * box.height - (e.clientY - box.top));
        if (v.z < 1 && d < reach) [best, reach] = [i, d];
      }
      return best;
    };
    const move = (e: PointerEvent) => {
      if (graph.held >= 0) {
        const box = el.getBoundingClientRect();
        ray.setFromCamera(new THREE.Vector2(((e.clientX - box.left) / box.width) * 2 - 1, 1 - ((e.clientY - box.top) / box.height) * 2), camera);
        if (ray.ray.intersectPlane(plane, v)) graph.drag(v.x, v.y, v.z);
        return;
      }
      if (e.buttons) return; // orbiting
      const i = nearest(e);
      el.style.cursor = i >= 0 ? 'grab' : '';
      onUnit(i >= 0 ? i : null);
    };
    const down = (e: PointerEvent) => {
      const i = nearest(e);
      if (i < 0) return;
      graph.hold(i);
      onUnit(i);
      plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()), v.fromArray(graph.at, 3 * i));
      if (controls) controls.enabled = false;
      el.setPointerCapture(e.pointerId);
    };
    const up = () => {
      graph.hold(-1);
      if (controls) controls.enabled = true;
    };
    const leave = () => graph.held < 0 && onUnit(null);
    el.addEventListener('pointermove', move);
    el.addEventListener('pointerdown', down, { capture: true });
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
    el.addEventListener('pointerleave', leave);
    return () => {
      el.removeEventListener('pointermove', move);
      el.removeEventListener('pointerdown', down, { capture: true });
      el.removeEventListener('pointerup', up);
      el.removeEventListener('pointercancel', up);
      el.removeEventListener('pointerleave', leave);
    };
  }, [camera, gl, graph, controls, onUnit]);

  useFrame((_, delta) => {
    if (!nodes.current || !threads.current) return;
    copy.theta.set(engine.weights(index, network));
    const { theta } = copy;
    if (frame.current++ % RELINK === 0) {
      graph.link(copy, theta);
      if (engine.running) graph.warm(0.35);
    }
    graph.step(theta, shape);

    const x = engine.inputOf(index, info, engine.attention(index));
    copy.forward(x);
    const on = activations(copy, x);

    // Around the unit pointed at, everything else goes dark.
    const near = new Set<number>();
    if (unit !== null) {
      near.add(unit);
      for (const e of graph.edges) {
        if (e.a === unit) near.add(e.b);
        if (e.b === unit) near.add(e.a);
      }
    }
    const ease = 1 - Math.exp(-delta * 9);
    const lights = lit.current;
    const shown = focus.current;
    const last = graph.first.length - 1;
    const { position, tint, look } = nodes.current.geometry.attributes as Record<string, THREE.BufferAttribute>;
    (position.array as Float32Array).set(graph.at);
    for (let i = 0; i < graph.n; i++) {
      lights[i] += (on[i] - lights[i]) * ease;
      shown[i] += ((unit === null || near.has(i) ? 1 : 0.12) - shown[i]) * ease;
      const l = graph.layer[i];
      const a = Math.abs(lights[i]);
      const color = lights[i] < 0 ? mix(C.steel, C.ice, Math.min(1, 2 * a)) : l === 0 ? mix(C.steel, C.frost, a) : l === last ? mix(C.steel, C.gold, a) : ramp(0.25 + 0.75 * a);
      const [r, g, b] = light(color, 1);
      tint.setXYZ(i, r * shown[i], g * shown[i], b * shown[i]);
      look.setXY(i, (l === last ? 0.95 : l === 0 ? 0.6 : 0.52) * (0.6 + 0.8 * a), (0.22 + 1.05 * a) * shown[i]);
    }
    for (const attr of [position, tint, look]) attr.needsUpdate = true;

    const edge = threads.current.geometry.attributes as Record<string, THREE.BufferAttribute>;
    let strongest = 1e-9;
    for (const e of graph.edges) strongest = Math.max(strongest, Math.abs(theta[e.w]));
    graph.edges.forEach(({ a, b, w }, k) => {
      const carries = Math.min(1, Math.abs(lights[a]) * Math.sqrt(Math.abs(theta[w]) / strongest));
      const dim = Math.min(shown[a], shown[b]);
      const [r, g, bl] = light(theta[w] < 0 ? C.ice : C.flare, 0.9);
      for (const [v, i] of [
        [2 * k, a],
        [2 * k + 1, b],
      ]) {
        edge.position.setXYZ(v, graph.at[3 * i], graph.at[3 * i + 1], graph.at[3 * i + 2]);
        edge.tint.setXYZ(v, r * dim, g * dim, bl * dim);
        edge.flow.setXYZ(v, v % 2, (k * 0.618) % 1, carries * dim);
      }
    });
    for (const attr of Object.values(edge)) attr.needsUpdate = true;
    threads.current.geometry.setDrawRange(0, 2 * graph.edges.length);

    const px = (nodes.current.material as THREE.ShaderMaterial).uniforms.uPixels;
    px.value = (size.height * viewport.dpr) / (2 * Math.tan(((camera as THREE.PerspectiveCamera).fov * Math.PI) / 360));
    if (!still) (threads.current.material as THREE.ShaderMaterial).uniforms.uTime.value += Math.min(delta, 0.05);
    // The names of the outputs follow them on screen.
    [...(names.current?.children ?? [])].forEach((el, k) => {
      const p = _p.fromArray(graph.at, 3 * (graph.first[last] + k)).project(camera);
      (el as HTMLElement).style.transform = `translate(${((p.x + 1) / 2) * size.width + 16}px, ${((1 - p.y) / 2) * size.height - 9}px)`;
    });
  });

  const material = { transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false };
  return (
    <group>
      <lineSegments ref={threads} geometry={geometry.edges} frustumCulled={false}>
        <shaderMaterial {...material} vertexShader={edgeVertex} fragmentShader={edgeFragment} uniforms={uniforms.edges} />
      </lineSegments>
      <points ref={nodes} geometry={geometry.nodes} frustumCulled={false}>
        <shaderMaterial {...material} vertexShader={nodeVertex} fragmentShader={nodeFragment} uniforms={uniforms.nodes} />
      </points>
    </group>
  );
}

/** How much every unit is on, each layer against its own strongest: in [-1, 1], negative only for outputs. */
function activations(net: MLP, x: ReturnType<LabEngine['inputOf']>): Float32Array {
  const on = new Float32Array(net.sizes.reduce((a, b) => a + b, 0));
  for (const i of x) on[i] = 1;
  let at = net.sizes[0];
  net.units.forEach((y, l) => {
    const output = l === net.units.length - 1;
    // The best output is what counts, not its size: stretch them from the worst to the best.
    let lo = 0;
    let hi = 1e-9;
    if (output && y.length > 1) [lo, hi] = [Infinity, -Infinity];
    for (const v of y) [lo, hi] = [Math.min(lo, v), Math.max(hi, output && y.length === 1 ? Math.abs(v) : v)];
    y.forEach((v, j) => (on[at + j] = output && y.length > 1 ? (v - lo) / (hi - lo + 1e-9) : v / hi));
    at += y.length;
  });
  return on;
}

/** The unit pointed at: its name, and a map of the world as it sees it. */
function Inspector({ engine, index, network, info, unit }: { engine: LabEngine; index: number; network: number; info: NetworkInfo; unit: number | null }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const memory = useRef<HTMLCanvasElement>(null);
  const copy = useCopy(info);
  const [, setTick] = useState(0);
  const { env, trainer } = engine.panes[index];
  // With nothing pointed at, follow the first output.
  const shown = unit ?? info.net.sizes.slice(0, -1).reduce((a, b) => a + b, 0);
  const { layer, k, name } = nameOf(info, shown);
  const buffer = 'memory' in trainer.agent ? trainer.agent.memory : null;

  useEffect(() => {
    const draw = () => {
      if (!canvas.current) return;
      copy.theta.set(engine.weights(index, network));
      const cells = engine.attention(index);
      const me = typeof info.of === 'number' ? info.of : engine.eyes;
      const responses = Array.from({ length: env.nStates }, (_, s) => {
        const x = engine.inputOf(index, info, engine.team ? cells.map((c, j) => (j === me ? s : c)) : [s]);
        copy.forward(x);
        return layer === 0 ? (x.includes(k) ? 1 : 0) : copy.units[layer - 1][k];
      });
      paint(canvas.current, env, responses, cells[me] ?? cells[0]);
      if (memory.current && buffer) {
        const visits = new Array<number>(env.nStates).fill(0);
        for (const t of buffer.all) if ('state' in t) visits[t.state]++;
        // On a log scale: the cells near the start hold most of the memories.
        paint(memory.current, env, visits.map((n) => Math.log1p(n)), null, buffer.drawn.flatMap((t) => ('state' in t ? [t.state] : [])));
      }
      setTick((t) => t + 1);
    };
    draw();
    const timer = setInterval(draw, 200);
    return () => clearInterval(timer);
  }, [engine, index, network, info, layer, k, env, copy, buffer]);

  const single = !engine.team && buffer;
  return (
    <aside className="grid content-start gap-4 text-xs text-steel sm:grid-cols-2 xl:grid-cols-1">
      <div className="rounded-lg border border-line bg-ink/60 p-3">
        <p className="font-mono text-[13px] text-frost">{name}</p>
        <canvas ref={canvas} className="my-2.5 block w-full" />
        <p className="leading-relaxed">{unit === null ? 'Point at a unit: the map shows in which cells it switches on.' : 'Where in the world this unit is on. The ring is where the agent is.'}</p>
      </div>
      {single && (
        <div className="rounded-lg border border-line bg-ink/60 p-3">
          <p className="font-mono text-[13px] text-frost">
            replay buffer{' '}
            <span className="text-steel">
              {buffer.size.toLocaleString('en')} of {buffer.capacity.toLocaleString('en')}
            </span>
          </p>
          <canvas ref={memory} className="my-2.5 block w-full" />
          <p className="leading-relaxed">Where its memories happened. The dots are the last minibatch.</p>
        </div>
      )}
      <p className="font-mono sm:col-span-2 xl:col-span-1">
        {info.net.sizes.join(' → ')} units, <span className="text-frost">{info.net.theta.length.toLocaleString('en')}</span> weights. Drawn: the three strongest into each unit.
      </p>
    </aside>
  );
}

/** A small map of the world coloured by a number per cell. */
function paint(canvas: HTMLCanvasElement, env: LabEngine['panes'][number]['env'], values: number[], here: number | null, dots: number[] = []) {
  const { rows, cols } = env;
  const cell = Math.floor((2 * 224) / Math.max(cols, rows));
  if (canvas.width !== cell * cols || canvas.height !== cell * rows) [canvas.width, canvas.height] = [cell * cols, cell * rows];
  const g = canvas.getContext('2d')!;
  g.clearRect(0, 0, canvas.width, canvas.height);
  const live = values.filter((_, s) => env.tile(s) !== '#');
  const lo = Math.min(0, ...live);
  const hi = Math.max(0, ...live);
  const middle = (s: number) => {
    const [r, c] = env.toCell(s);
    return [(c + 0.5) * cell, (r + 0.5) * cell] as const;
  };
  values.forEach((v, s) => {
    if (env.tile(s) === '#') return;
    const [x, y] = middle(s);
    const t = v < 0 ? v / (lo || 1) : v / (hi || 1);
    g.fillStyle = css(v < 0 ? mix(C.tile, C.ice, t * 0.85) : v === 0 ? C.tile : ramp(t));
    g.beginPath();
    g.roundRect(x - cell / 2 + 1.5, y - cell / 2 + 1.5, cell - 3, cell - 3, cell * 0.12);
    g.fill();
  });
  dots.forEach((s, i) => {
    const [x, y] = middle(s);
    const spread = (seed: number) => (((Math.sin(seed * 91.7) * 43758.5) % 1) - 0) * 0.32 * cell;
    g.fillStyle = css(C.gold);
    g.beginPath();
    g.arc(x + spread(i + 1), y + spread(i + 101), Math.max(2.5, cell * 0.06), 0, 7);
    g.fill();
  });
  if (here !== null && here !== undefined) {
    const [x, y] = middle(here);
    g.strokeStyle = css(C.frost);
    g.lineWidth = Math.max(2, cell * 0.06);
    g.beginPath();
    g.arc(x, y, cell * 0.26, 0, 7);
    g.stroke();
  }
}
