'use client';

/**
 * The grid as a 3D landscape: each tile rises with its value, so as the agent
 * learns you see the value spread from the goal like a growing city. Arrows
 * lie on the tiles, agents are glowing orbs, and bloom makes the neon glow.
 *
 * The scene renders on demand: only while something moves (training,
 * playback, tiles settling, the camera) and never when the page is idle.
 */
import { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { Bloom, EffectComposer, Vignette } from '@react-three/postprocessing';
import { MOVES, type Tile } from '@/rl/grid';
import { C, type RGB, valueScale } from './colors';
import type { LabEngine } from './engine';
import type { ViewOptions } from './view';

interface Props {
  engine: LabEngine;
  index: number;
  options: ViewOptions;
  accent: RGB;
  brush: Tile | null;
  onHover: (state: number | null) => void;
  /** Landing page: the camera turns slowly by itself and cannot be moved. */
  showcase?: boolean;
  className?: string;
}

export default function GridView3D(props: Props) {
  const { rows, cols } = props.engine.panes[props.index].env;
  const span = Math.max(rows, cols);
  const showcase = props.showcase ?? false;
  return (
    <div
      className={props.className ?? 'relative w-full'}
      style={props.className ? undefined : { aspectRatio: rows > cols ? '4 / 5' : cols > rows * 1.8 ? '2 / 1' : '4 / 3' }}
    >
      <Canvas
        frameloop={showcase ? 'always' : 'demand'}
        dpr={[1, 2]}
        camera={{ position: [0, span * 1.05, span * 0.95], fov: 40, near: 0.1, far: 200 }}
        gl={{ antialias: true, powerPreference: 'high-performance' }}
        onPointerLeave={() => props.onHover(null)}
      >
        <color attach="background" args={['#05050A']} />
        <fog attach="fog" args={['#05050A', span * 1.6, span * 4]} />
        <ambientLight intensity={0.35} />
        <directionalLight position={[span, span * 2, span * 0.6]} intensity={1.4} />
        <pointLight position={[-span, span, -span]} intensity={40} color="#7000FF" distance={span * 4} />
        <World {...props} />
        <Floor span={span} />
        <OrbitControls
          makeDefault
          autoRotate={showcase}
          autoRotateSpeed={0.35}
          enableZoom={!showcase}
          enableRotate={!props.brush && !showcase}
          enablePan={false}
          minDistance={span * 0.6}
          maxDistance={span * 3}
          maxPolarAngle={1.35}
        />
        <EffectComposer>
          <Bloom mipmapBlur intensity={1.15} luminanceThreshold={0.22} luminanceSmoothing={0.25} />
          <Vignette eskil={false} offset={0.25} darkness={0.75} />
        </EffectComposer>
      </Canvas>
    </div>
  );
}

function Floor({ span }: { span: number }) {
  return (
    <gridHelper args={[span * 3, span * 3, '#1A1A2E', '#0E0E1C']} position={[0, -0.02, 0]} />
  );
}

const BASE = 0.12;
const RISE = 1.5;
const WALL = 1.1;
const _m = new THREE.Matrix4();
const _q = new THREE.Quaternion();
const _qx = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2);
const _p = new THREE.Vector3();
const _s = new THREE.Vector3();
const _c = new THREE.Color();
const _up = new THREE.Vector3(0, 1, 0);
const _flat = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);

const toColor = (rgb: RGB, k = 1) => _c.setRGB((rgb[0] / 255) * k, (rgb[1] / 255) * k, (rgb[2] / 255) * k, THREE.SRGBColorSpace);

function World({ engine, index, options, accent, brush, onHover }: Props) {
  const pane = engine.panes[index];
  const env = pane.env;
  const { rows, cols, nStates } = env;
  const invalidate = useThree((s) => s.invalidate);

  const tiles = useRef<THREE.InstancedMesh>(null);
  const tops = useRef<THREE.InstancedMesh>(null);
  const arrows = useRef<THREE.InstancedMesh>(null);
  const orbs = useRef<THREE.InstancedMesh>(null);
  // Current tile heights: they glide toward their targets instead of jumping.
  const heightsRef = useRef<Float32Array | null>(null);
  const optionsRef = useRef({ options, accent, brush });

  const pos = (r: number, c: number) => [c - (cols - 1) / 2, r - (rows - 1) / 2] as const;

  const trail = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * 4000), 3));
    const mat = new THREE.LineBasicMaterial({ color: new THREE.Color(1.6, 1.15, 0.3), toneMapped: false, transparent: true, opacity: 0.9 });
    return new THREE.Line(geom, mat);
  }, []);

  useEffect(() => {
    optionsRef.current = { options, accent, brush };
    invalidate();
  }, [options, accent, brush, invalidate]);

  useEffect(() => engine.subscribe(() => invalidate()), [engine, invalidate]);

  useFrame((_, delta) => {
    if (!tiles.current || !tops.current || !arrows.current || !orbs.current || index >= engine.panes.length) return;
    const { options, accent, brush } = optionsRef.current;
    const pane = engine.panes[index];
    const agent = pane.trainer.agent;
    const crowd = engine.playback?.kind === 'crowd';
    const showValues = options.layer !== 'plain' && !crowd && !brush;
    const V = agent.values();
    const live = (s: number) => !'#GH'.includes(env.tile(s));
    const vs = valueScale(V, live);
    const pi = agent.policy();
    const ease = 1 - Math.exp(-delta * 7);
    if (heightsRef.current?.length !== nStates) heightsRef.current = new Float32Array(nStates).fill(BASE);
    const heights = heightsRef.current;
    let moving = false;

    for (let s = 0; s < nStates; s++) {
      const [r, c] = env.toCell(s);
      const [x, z] = pos(r, c);
      const t = env.tile(s);
      let target = BASE;
      let side: RGB = C.tile;
      let top: RGB = [26, 26, 46];
      let glow = 1;
      if (t === '#') {
        target = WALL;
        side = [30, 30, 54];
        top = [70, 40, 160];
        glow = 0.9;
      } else if (t === 'H') {
        target = 0.03;
        side = [12, 4, 10];
        top = [40, 0, 16];
      } else if (t === 'G') {
        target = BASE;
        top = [120, 90, 20];
      } else if (t === 'C') {
        target = 0.05;
        side = [60, 4, 22];
        top = [200, 0, 60];
        glow = 0.8;
      } else if (showValues && pane.trainer.count > 0) {
        target = BASE + RISE * vs.height(V[s]);
        top = vs.color(V[s]);
        side = [top[0] * 0.35, top[1] * 0.35, top[2] * 0.35];
        glow = 1;
      }
      const h = heights[s] + (target - heights[s]) * ease;
      if (Math.abs(target - h) > 1e-3) moving = true;
      heights[s] = h;

      _m.compose(_p.set(x, h / 2, z), _q.identity(), _s.set(0.92, h, 0.92));
      tiles.current.setMatrixAt(s, _m);
      tiles.current.setColorAt(s, toColor(side));
      _m.compose(_p.set(x, h + 0.002, z), _flat, _s.set(0.9, 0.9, 1));
      tops.current.setMatrixAt(s, _m);
      tops.current.setColorAt(s, toColor(top, glow));

      // Arrows on the greedy actions.
      const p = pi[s];
      const best = Math.max(...p);
      const show = options.arrows && showValues && live(s) && pane.trainer.count > 0 && pane.info.id !== 'random' && best > Math.min(...p) + 1e-9;
      for (let a = 0; a < 4; a++) {
        const [dr, dc] = MOVES[a];
        const on = show && p[a] >= best - 1e-9;
        _q.setFromAxisAngle(_up, Math.atan2(dc, dr)).multiply(_qx);
        _m.compose(_p.set(x + dc * 0.2, h + 0.06, z + dr * 0.2), _q, on ? _s.set(1, 1, 1) : _s.set(0, 0, 0));
        arrows.current.setMatrixAt(s * 4 + a, _m);
      }
    }
    tiles.current.instanceMatrix.needsUpdate = true;
    tops.current.instanceMatrix.needsUpdate = true;
    arrows.current.instanceMatrix.needsUpdate = true;
    if (tiles.current.instanceColor) tiles.current.instanceColor.needsUpdate = true;
    if (tops.current.instanceColor) tops.current.instanceColor.needsUpdate = true;

    // Agents: one orb while training or watching, a hundred for a crowd.
    const markers = brush ? [] : engine.markers(index);
    const many = markers.length > 1;
    const heightAt = (row: number, col: number) => {
      const s = Math.round(row) * cols + Math.round(col);
      return heights[Math.min(nStates - 1, Math.max(0, s))];
    };
    for (let i = 0; i < orbs.current.count; i++) {
      const m = markers[i];
      if (!m) {
        _m.compose(_p.set(0, -10, 0), _q.identity(), _s.set(0, 0, 0));
        orbs.current.setMatrixAt(i, _m);
        continue;
      }
      const jx = many ? (hash(i * 2 + 1) - 0.5) * 0.6 : 0;
      const jz = many ? (hash(i * 2 + 7) - 0.5) * 0.6 : 0;
      const [x, z] = pos(m.row + jz, m.col + jx);
      const size = many ? 0.09 : 0.22;
      const y = heightAt(m.row, m.col) + size + (m.fate === 'hole' ? -0.25 : 0.02);
      _m.compose(_p.set(x, y, z), _q.identity(), _s.set(size, size, size));
      orbs.current.setMatrixAt(i, _m);
      const color = m.fate === 'goal' ? C.gold : m.fate === 'hole' ? C.magenta : accent;
      orbs.current.setColorAt(i, toColor(color, m.fate === 'hole' ? 0.6 : 2.2));
    }
    orbs.current.instanceMatrix.needsUpdate = true;
    if (orbs.current.instanceColor) orbs.current.instanceColor.needsUpdate = true;

    // Trail of the last episode, just above the tiles.
    const path = crowd || brush || !options.trail ? [] : engine.trail(index);
    const attr = trail.geometry.getAttribute('position') as THREE.BufferAttribute;
    const n = Math.min(path.length, 4000);
    for (let i = 0; i < n; i++) {
      const [r, c] = env.toCell(path[i]);
      const [x, z] = pos(r, c);
      attr.setXYZ(i, x, heights[path[i]] + 0.08, z);
    }
    attr.needsUpdate = true;
    trail.geometry.setDrawRange(0, n);

    if (moving || engine.running || engine.playback) invalidate();
  });

  const pick = (e: ThreeEvent<PointerEvent>) => {
    if (e.instanceId === undefined) return;
    e.stopPropagation();
    onHover(e.instanceId);
    if (brush && (e.type === 'pointerdown' || e.buttons === 1)) engine.paint(e.instanceId, brush);
  };

  const goals: number[] = [];
  const holes: number[] = [];
  let start = 0;
  for (let s = 0; s < nStates; s++) {
    const t = env.tile(s);
    if (t === 'G') goals.push(s);
    if (t === 'H') holes.push(s);
    if (t === 'S') start = s;
  }

  return (
    <group>
      <instancedMesh ref={tiles} args={[undefined, undefined, nStates]} onPointerMove={pick} onPointerDown={pick}>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial roughness={0.45} metalness={0.25} />
      </instancedMesh>
      <instancedMesh ref={tops} args={[undefined, undefined, nStates]} raycast={() => null}>
        <planeGeometry args={[1, 1]} />
        <meshBasicMaterial toneMapped={false} />
      </instancedMesh>
      <instancedMesh ref={arrows} args={[undefined, undefined, nStates * 4]} raycast={() => null}>
        <coneGeometry args={[0.09, 0.26, 10]} />
        <meshBasicMaterial color={[1.4, 1.4, 1.5]} toneMapped={false} />
      </instancedMesh>
      <instancedMesh ref={orbs} args={[undefined, undefined, 100]} raycast={() => null}>
        <sphereGeometry args={[1, 20, 14]} />
        <meshBasicMaterial toneMapped={false} />
      </instancedMesh>
      <primitive object={trail} />
      {goals.map((s) => {
        const [r, c] = env.toCell(s);
        const [x, z] = pos(r, c);
        return <Goal key={s} position={[x, BASE + RISE + 0.45, z]} />;
      })}
      {holes.map((s) => {
        const [r, c] = env.toCell(s);
        const [x, z] = pos(r, c);
        return (
          <mesh key={s} position={[x, 0.06, z]} rotation={[-Math.PI / 2, 0, 0]} raycast={() => null}>
            <torusGeometry args={[0.3, 0.035, 10, 40]} />
            <meshBasicMaterial color={[2.2, 0, 0.6]} toneMapped={false} />
          </mesh>
        );
      })}
      <StartRing position={pos(...env.toCell(start))} heights={heightsRef} state={start} />
    </group>
  );
}

/** The goal: a gold beacon above every tile, with a beam down to its cell. */
function Goal({ position }: { position: [number, number, number] }) {
  const ref = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => {
    if (ref.current) ref.current.rotation.y = clock.elapsedTime * 0.8;
  });
  const [x, y, z] = position;
  return (
    <group raycast={() => null}>
      <mesh ref={ref} position={position} raycast={() => null}>
        <octahedronGeometry args={[0.24]} />
        <meshBasicMaterial color={[2.4, 1.8, 0.4]} toneMapped={false} />
      </mesh>
      <mesh position={[x, y / 2, z]} raycast={() => null}>
        <cylinderGeometry args={[0.025, 0.025, y, 8]} />
        <meshBasicMaterial color={[1.6, 1.2, 0.3]} toneMapped={false} transparent opacity={0.55} />
      </mesh>
    </group>
  );
}

/** A cyan frame on the start tile, riding on its current height. */
function StartRing({ position, heights, state }: { position: readonly [number, number]; heights: React.RefObject<Float32Array | null>; state: number }) {
  const ref = useRef<THREE.Mesh>(null);
  useFrame(() => {
    if (ref.current) ref.current.position.y = (heights.current?.[state] ?? BASE) + 0.01;
  });
  return (
    <mesh ref={ref} position={[position[0], BASE + 0.01, position[1]]} rotation={[-Math.PI / 2, 0, Math.PI / 4]} raycast={() => null}>
      <ringGeometry args={[0.55, 0.62, 4, 1]} />
      <meshBasicMaterial color={[0, 1.8, 2]} toneMapped={false} />
    </mesh>
  );
}

function hash(i: number) {
  const x = Math.sin(i * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}
