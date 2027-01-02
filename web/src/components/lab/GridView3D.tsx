'use client';

/**
 * The grid as a 3D landscape: each tile rises with its value, so as the agent
 * learns you see the value spread from the goal like a growing city. Arrows
 * lie on the tiles, agents are glowing orbs, and bloom makes the light glow.
 *
 * The scene renders on demand: only while something moves (training,
 * playback, tiles settling, the camera) and never when the page is idle.
 */
import { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import { Bloom, EffectComposer } from '@react-three/postprocessing';
import { MOVES, type Tile } from '@/rl/grid';
import { DotField, GROUND, Goal, tileFace } from '@/components/scene/look';
import { Orbit } from '@/components/scene/orbit';
import { C, TEAM, inkOn, light, ramp, type RGB, valueScale } from './colors';
import { CROWD, type LabEngine } from './engine';
import type { ViewOptions } from './view';

interface Props {
  engine: LabEngine;
  index: number;
  options: ViewOptions;
  accent: RGB;
  brush: Tile | null;
  onHover: (state: number | null) => void;
}

export default function GridView3D(props: Props) {
  const { rows, cols } = props.engine.panes[props.index].env;
  const span = Math.max(rows, cols);
  return (
    <div className="relative h-[clamp(320px,60vh,660px)] w-full">
      <Canvas
        frameloop="demand"
        dpr={[1, 2]}
        camera={{ position: [0, span * 1.05, span * 0.95], fov: FOV, near: 0.1, far: 200 }}
        // The drawing is kept after each frame, or a video would only see black.
        gl={{ antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: true }}
        onPointerLeave={() => props.onHover(null)}
      >
        <color attach="background" args={[GROUND]} />
        <fog attach="fog" args={[GROUND, span * 1.6, span * 4]} />
        <ambientLight intensity={0.7} />
        <directionalLight position={[span, span * 2, span * 0.6]} intensity={1.4} />
        <pointLight position={[-span, span, -span]} intensity={40} color="#C1123F" distance={span * 4} />
        <FitCamera rows={rows} cols={cols} />
        <World {...props} />
        <DotField size={span * 4} position={[0, -0.02, 0]} shift={span % 2 ? 0.5 : 0} />
        <Orbit
          grab={!!props.brush}
          enableRotate={!props.brush && !props.engine.play}
          minDistance={span * 0.6}
          maxDistance={span * 6}
          maxPolarAngle={1.35}
        />
        <EffectComposer>
          <Bloom mipmapBlur intensity={0.8} luminanceThreshold={0.32} luminanceSmoothing={0.3} />
        </EffectComposer>
      </Canvas>
    </div>
  );
}

const FOV = 38;
/** Where the camera looks from: above, a little from the front. */
const LOOK_FROM = new THREE.Vector3(0, 1.05, 0.82).normalize();

/** Step back just enough to see the whole board, whatever the shape of the view. */
function FitCamera({ rows, cols }: { rows: number; cols: number }) {
  const { camera, size, invalidate, get } = useThree();
  const controls = useThree((s) => s.controls) as { target: THREE.Vector3; update: () => void } | null;
  const aspect = size.width / size.height;
  useEffect(() => {
    const half = Math.tan((FOV * Math.PI) / 360);
    const tall = (rows / 2 + 0.9) * LOOK_FROM.y + 0.6;
    const wide = (cols / 2 + 0.9) / aspect;
    const near = (rows / 2) * LOOK_FROM.z * 0.6; // the front row is closer than the centre
    const distance = Math.max(tall, wide) / half + near;
    camera.position.copy(LOOK_FROM).multiplyScalar(distance);
    const { fog } = get().scene;
    if (fog instanceof THREE.Fog) [fog.near, fog.far] = [distance * 1.15, distance * 2.8];
    controls?.target.set(0, 0.35, 0);
    controls?.update();
    invalidate();
  }, [camera, get, controls, rows, cols, aspect, invalidate]);
  return null;
}

const BASE = 0.12;
const RISE = 1.5;
const WALL = 1.1;
/** With flat tiles a tall wall would only hide whoever walks behind it. */
const LOW_WALL = 0.42;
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
  const spot = useRef<THREE.Mesh>(null);
  // Current tile heights: they glide toward their targets instead of jumping.
  const heightsRef = useRef<Float32Array | null>(null);
  const optionsRef = useRef({ options, accent, brush });

  const pos = (r: number, c: number) => [c - (cols - 1) / 2, r - (rows - 1) / 2] as const;

  const { team, nAgents } = engine;
  const trails = useMemo(
    () =>
      // One path for each agent of a team; for a single agent, a second one for the rival of a challenge.
      Array.from({ length: Math.max(2, nAgents) }, (_, i) => {
        const geom = new THREE.BufferGeometry();
        geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * 4000), 3));
        const color = new THREE.Color(...light(team ? TEAM[i % TEAM.length] : i ? C.flare : C.frost, 0.95));
        return new THREE.Line(geom, new THREE.LineBasicMaterial({ color, toneMapped: false, transparent: true, opacity: 0.9 }));
      }),
    [team, nAgents],
  );

  useEffect(() => {
    optionsRef.current = { options, accent, brush };
    invalidate();
  }, [options, accent, brush, invalidate]);

  useEffect(() => engine.subscribe(() => invalidate()), [engine, invalidate]);

  useFrame((_, delta) => {
    if (!tiles.current || !tops.current || !arrows.current || !orbs.current || index >= engine.panes.length) return;
    const { options, accent, brush } = optionsRef.current;
    const pane = engine.panes[index];
    const agent = engine.beliefs(index);
    const crowd = engine.playback?.kind === 'crowd';
    const bare = engine.hidesValues(brush);
    const showValues = options.layer !== 'plain' && !crowd && !bare;
    const trained = engine.countShown(index) > 0;
    // Traces come and go at every step: no gliding there, or they would never be seen.
    const traces = options.layer === 'trace' ? agent.traces?.() : null;
    const V = traces ?? agent.values();
    const live = (s: number) => !'#GH'.includes(env.tile(s));
    const vs = valueScale(V, live);
    const pi = agent.policy();
    const ease = 1 - Math.exp(-delta * (traces ? 25 : 7));
    if (heightsRef.current?.length !== nStates) heightsRef.current = new Float32Array(nStates).fill(BASE);
    const heights = heightsRef.current;
    let moving = false;

    for (let s = 0; s < nStates; s++) {
      const [r, c] = env.toCell(s);
      const [x, z] = pos(r, c);
      const t = env.tile(s);
      let target = BASE;
      let side: RGB = C.tile;
      let top: RGB = [37, 43, 56];
      let glow = 1;
      if (t === '#') {
        target = showValues && trained ? WALL : LOW_WALL;
        side = C.slate;
        top = C.wall;
      } else if (t === 'H') {
        target = 0.03;
        side = C.ink;
        top = C.ink;
      } else if (t === 'G') {
        // A team's homes can be behind other tiles: lift them to the top, or the agents that arrive disappear.
        target = engine.team && showValues && trained ? BASE + RISE : BASE;
        top = [96, 78, 44];
      } else if (t === 'C') {
        target = 0.05;
        side = [22, 34, 44];
        top = [44, 78, 98];
      } else if (showValues && trained) {
        target = BASE + RISE * vs.height(V[s]);
        top = vs.color(V[s]);
        side = [top[0] * 0.45, top[1] * 0.45, top[2] * 0.45];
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
      const show = options.arrows && showValues && live(s) && trained && pane.info.id !== 'random' && best > Math.min(...p) + 1e-9;
      for (let a = 0; a < 4; a++) {
        const [dr, dc] = MOVES[a];
        const on = show && p[a] >= best - 1e-9;
        _q.setFromAxisAngle(_up, Math.atan2(dc, dr)).multiply(_qx);
        _m.compose(_p.set(x + dc * 0.2, h + 0.06, z + dr * 0.2), _q, on ? _s.set(1, 1, 1) : _s.set(0, 0, 0));
        arrows.current.setMatrixAt(s * 5 + a, _m);
        if (on) arrows.current.setColorAt(s * 5 + a, toColor(inkOn(top)));
      }
      // "Stay", for the agents that can wait: a stud in the middle of the tile.
      const stay = show && p.length > 4 && p[4] >= best - 1e-9;
      _m.compose(_p.set(x, h + 0.03, z), _q.identity(), stay ? _s.set(1, 0.2, 1) : _s.set(0, 0, 0));
      arrows.current.setMatrixAt(s * 5 + 4, _m);
      if (stay) arrows.current.setColorAt(s * 5 + 4, toColor(inkOn(top)));
    }
    tiles.current.instanceMatrix.needsUpdate = true;
    tops.current.instanceMatrix.needsUpdate = true;
    arrows.current.instanceMatrix.needsUpdate = true;
    if (arrows.current.instanceColor) arrows.current.instanceColor.needsUpdate = true;
    if (tiles.current.instanceColor) tiles.current.instanceColor.needsUpdate = true;
    if (tops.current.instanceColor) tops.current.instanceColor.needsUpdate = true;

    // Agents: one orb while training or watching, a hundred for a crowd.
    const markers = bare ? [] : engine.markers(index);
    const many = crowd;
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
      // In a challenge the two walk the same cells: a little apart, so both are always visible.
      const apart = engine.play?.rival ? (m.you ? -0.14 : 0.14) : 0;
      const [x, z] = pos(m.row + jz + apart, m.col + jx + apart);
      const size = many ? 0.09 : apart ? 0.17 : 0.22;
      const y = heightAt(m.row, m.col) + size + (m.fate === 'hole' ? -0.25 : 0.02);
      _m.compose(_p.set(x, y, z), _q.identity(), _s.set(size, size, size));
      orbs.current.setMatrixAt(i, _m);
      const color = m.fate === 'goal' ? C.gold : m.fate === 'hole' ? C.ice : engine.team ? TEAM[m.agent % TEAM.length] : m.you ? C.frost : accent;
      orbs.current.setColorAt(i, toColor(color, m.fate === 'hole' ? 0.6 : 1.4));
    }
    orbs.current.instanceMatrix.needsUpdate = true;
    if (orbs.current.instanceColor) orbs.current.instanceColor.needsUpdate = true;

    // The cell that the formula is speaking of.
    if (spot.current) {
      const s = engine.spot;
      spot.current.visible = s !== null && s < nStates;
      if (s !== null && s < nStates) {
        const [x, z] = pos(...env.toCell(s));
        spot.current.position.set(x, heights[s] + 0.03, z);
      }
    }

    // Trail of the last episode, just above the tiles.
    const paths = crowd || bare || !options.trail ? [] : engine.trails(index);
    trails.forEach((trail, k) => {
      const path = paths[k] ?? [];
      // Side by side in the corridors a team shares, instead of one on top of the other.
      const side = (k - (paths.length - 1) / 2) * 0.12;
      const attr = trail.geometry.getAttribute('position') as THREE.BufferAttribute;
      const n = Math.min(path.length, 4000);
      for (let i = 0; i < n; i++) {
        const [r, c] = env.toCell(path[i]);
        const [x, z] = pos(r, c);
        attr.setXYZ(i, x + side, heights[path[i]] + 0.08, z + side);
      }
      attr.needsUpdate = true;
      trail.geometry.setDrawRange(0, n);
    });

    if (moving || engine.running || engine.playback || engine.replaying || engine.play) invalidate();
  });

  const pick = (e: ThreeEvent<PointerEvent>) => {
    if (e.instanceId === undefined) return;
    e.stopPropagation();
    onHover(e.instanceId);
    if (brush && (e.type === 'pointerdown' || e.buttons === 1)) engine.paint(e.instanceId, brush);
  };

  const goals: number[] = [];
  const holes: number[] = [];
  const starts: number[] = [];
  for (let s = 0; s < nStates; s++) {
    const t = env.tile(s);
    if (t === 'G') goals.push(s);
    if (t === 'H') holes.push(s);
    if (t === 'S') starts.push(s);
  }

  return (
    <group>
      <instancedMesh ref={tiles} frustumCulled={false} args={[undefined, undefined, nStates]} onPointerMove={pick} onPointerDown={pick}>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial roughness={0.45} metalness={0.25} />
      </instancedMesh>
      <instancedMesh ref={tops} frustumCulled={false} args={[undefined, undefined, nStates]} raycast={() => null}>
        <planeGeometry args={[1, 1]} />
        <meshBasicMaterial map={tileFace()} alphaTest={0.5} toneMapped={false} />
      </instancedMesh>
      <instancedMesh ref={arrows} frustumCulled={false} args={[undefined, undefined, nStates * 5]} raycast={() => null}>
        <coneGeometry args={[0.09, 0.26, 10]} />
        <meshBasicMaterial toneMapped={false} />
      </instancedMesh>
      <Thoughts engine={engine} index={index} heights={heightsRef} />
      <instancedMesh ref={orbs} frustumCulled={false} args={[undefined, undefined, CROWD * nAgents]} raycast={() => null}>
        <sphereGeometry args={[1, 20, 14]} />
        <meshBasicMaterial toneMapped={false} />
      </instancedMesh>
      <mesh ref={spot} visible={false} rotation={[-Math.PI / 2, 0, Math.PI / 4]} raycast={() => null}>
        <ringGeometry args={[0.52, 0.68, 4, 1]} />
        <meshBasicMaterial color={light(C.blush, 1.3)} toneMapped={false} />
      </mesh>
      {trails.map((trail, i) => (
        <primitive key={i} object={trail} />
      ))}
      {goals.map((s, i) => {
        const [r, c] = env.toCell(s);
        const [x, z] = pos(r, c);
        return (
          <group key={s}>
            <Goal position={[x, BASE + RISE + 0.45, z]} spin />
            {team && <Frame position={[x, z]} color={TEAM[i % TEAM.length]} heights={heightsRef} state={s} />}
          </group>
        );
      })}
      {holes.map((s) => {
        const [r, c] = env.toCell(s);
        const [x, z] = pos(r, c);
        return (
          <mesh key={s} position={[x, 0.06, z]} rotation={[-Math.PI / 2, 0, 0]} raycast={() => null}>
            <torusGeometry args={[0.3, 0.035, 10, 40]} />
            <meshBasicMaterial color={light(C.ice, 1.5)} toneMapped={false} />
          </mesh>
        );
      })}
      {starts.map((s, i) => (
        <Frame key={s} position={pos(...env.toCell(s))} color={team ? TEAM[i % TEAM.length] : C.frost} heights={heightsRef} state={s} />
      ))}
    </group>
  );
}

/** Most branches of a search tree worth drawing. */
const BRANCHES = 700;
const LEVEL = 0.3;
/** Branches that appear every millisecond when a new tree is shown. */
const GROWTH = 1.6;

/**
 * The futures an agent is imagining, over the board: every node hangs above the
 * cell it stands for, higher the further ahead it is. Bright branches are the
 * ones the search keeps coming back to.
 */
function Thoughts({ engine, index, heights }: { engine: LabEngine; index: number; heights: React.RefObject<Float32Array | null> }) {
  const lines = useRef<THREE.LineSegments>(null);
  const dots = useRef<THREE.Points>(null);
  const geometry = useMemo(() => {
    const make = (n: number) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
      g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
      return g;
    };
    return { lines: make(2 * BRANCHES), dots: make(BRANCHES) };
  }, []);

  const born = useRef<{ root: unknown; at: number }>({ root: null, at: 0 });

  useFrame(({ invalidate }) => {
    if (!lines.current || !dots.current) return;
    const root = engine.tree(index);
    if (born.current.root !== root) born.current = { root, at: performance.now() };
    // Following it move by move, the tree grows in front of you; faster than that, it is just there.
    const age = performance.now() - born.current.at;
    const most = Math.min(BRANCHES, 4 + age * GROWTH);
    if (root && most < BRANCHES) invalidate();
    let n = 0;
    if (root) {
      const { env } = engine.panes[index];
      const [L, D] = [lines.current.geometry.attributes, dots.current.geometry.attributes] as Record<string, THREE.BufferAttribute>[];
      const ground = (heights.current?.[root.state] ?? BASE) + 0.45;
      // Nodes of the same cell and depth fan out a little, by the action that led there.
      const place = (state: number, depth: number, a: number): [number, number, number] => {
        const [r, c] = env.toCell(state);
        const off = depth ? 0.13 : 0;
        return [c - (env.cols - 1) / 2 + MOVES[a][1] * off, ground + depth * LEVEL, r - (env.rows - 1) / 2 + MOVES[a][0] * off];
      };
      // The most visited first, so what does not fit is what matters least.
      const queue = [{ node: root, depth: 0, at: place(root.state, 0, 0) }];
      while (queue.length && n < most) {
        let k = 0;
        for (let i = 1; i < queue.length; i++) if (queue[i].node.visits > queue[k].node.visits) k = i;
        const { node, depth, at } = queue.splice(k, 1)[0];
        node.edges.forEach((edge, a) => {
          for (const child of edge.next.values()) {
            if (n >= most) return;
            const to = place(child.state, depth + 1, a);
            const share = Math.sqrt(child.visits / Math.max(1, root.visits));
            const [r, g, b] = light(ramp(0.35 + 0.65 * share), 0.3 + 2.4 * share);
            L.position.setXYZ(2 * n, ...at);
            L.position.setXYZ(2 * n + 1, ...to);
            L.color.setXYZ(2 * n, r, g, b);
            L.color.setXYZ(2 * n + 1, r, g, b);
            D.position.setXYZ(n, ...to);
            const gold = env.tile(child.state) === 'G';
            const [dr, dg, db] = gold ? light(C.gold, 0.5 + share) : [r * 1.4, g * 1.4, b * 1.4];
            D.color.setXYZ(n, dr, dg, db);
            n++;
            if (child.visits > 1) queue.push({ node: child, depth: depth + 1, at: to });
          }
        });
      }
      for (const attr of [L.position, L.color, D.position, D.color]) attr.needsUpdate = true;
    }
    lines.current.geometry.setDrawRange(0, 2 * n);
    dots.current.geometry.setDrawRange(0, n);
  });

  const look = { vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false };
  return (
    <group>
      <lineSegments ref={lines} geometry={geometry.lines} frustumCulled={false} raycast={() => null}>
        <lineBasicMaterial {...look} />
      </lineSegments>
      <points ref={dots} geometry={geometry.dots} frustumCulled={false} raycast={() => null}>
        <pointsMaterial {...look} size={0.13} sizeAttenuation />
      </points>
    </group>
  );
}

/** A frame on a tile, riding on its current height: the start, and in a team the home of each agent. */
function Frame({ position, color, heights, state }: { position: readonly [number, number]; color: RGB; heights: React.RefObject<Float32Array | null>; state: number }) {
  const ref = useRef<THREE.Mesh>(null);
  useFrame(() => {
    if (ref.current) ref.current.position.y = (heights.current?.[state] ?? BASE) + 0.01;
  });
  return (
    <mesh ref={ref} position={[position[0], BASE + 0.01, position[1]]} rotation={[-Math.PI / 2, 0, Math.PI / 4]} raycast={() => null}>
      <ringGeometry args={[0.55, 0.62, 4, 1]} />
      <meshBasicMaterial color={light(color, 0.9)} toneMapped={false} />
    </mesh>
  );
}

function hash(i: number) {
  const x = Math.sin(i * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}
