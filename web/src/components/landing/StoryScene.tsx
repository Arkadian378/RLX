'use client';

/**
 * One 3D space with three worlds in it: the maze, the cliff and the lake.
 * Nothing moves on its own: the scroll position (u) decides the camera shot,
 * how many sweeps of Value Iteration have run, how far each path is drawn and
 * where the crowd is. The scene renders only when u changes or something is
 * still settling, so an idle page costs nothing.
 */
import { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Bloom, EffectComposer, Vignette } from '@react-three/postprocessing';
import { MOVES, type GridEnv } from '@/rl/grid';
import { C, mix, type RGB } from '@/components/lab/colors';
import { T, WORLD, crowdTime, lerp, remap, shotAt, smooth, sweepAt, type Story } from './story';

export interface ScrollState {
  u: number;
  reduced: boolean;
  invalidate?: () => void;
}

interface Props {
  story: Story;
  scroll: React.RefObject<ScrollState>;
  /** Hands the scene's "render a frame" function to the page; returns the cleanup. */
  register: (invalidate: () => void) => () => void;
}

export default function StoryScene({ story, scroll, register }: Props) {
  return (
    <Canvas
      frameloop="demand"
      dpr={[1, 2]}
      camera={{ fov: 35, near: 0.1, far: 400, position: [0, 24, 14] }}
      gl={{ antialias: true, powerPreference: 'high-performance' }}
      aria-hidden
    >
      <color attach="background" args={['#000000']} />
      <fog attach="fog" args={['#000000', 18, 46]} />
      <ambientLight intensity={0.35} />
      <directionalLight position={[8, 20, 6]} intensity={1.3} />
      <pointLight position={[-10, 8, -22]} intensity={160} color="#DC143C" distance={90} />
      {/* Back light on the maze, so the hero has depth before any value exists. */}
      <pointLight position={[3, 5, -6]} intensity={70} color="#DC143C" distance={22} />
      {/* The portfolio's second voice: violet from the far side, cyan over the ice. */}
      <pointLight position={[14, 7, -30]} intensity={110} color="#7000FF" distance={60} />
      <pointLight position={[-9, 6, -48]} intensity={60} color="#00F0FF" distance={26} />
      <Director story={story} scroll={scroll} register={register} />
      <gridHelper args={[240, 240, '#2A1446', '#110A1E']} position={[0, -0.02, -25]} />
      <EffectComposer>
        <Bloom mipmapBlur intensity={1.1} luminanceThreshold={0.22} luminanceSmoothing={0.25} />
        <Vignette eskil={false} offset={0.25} darkness={0.8} />
      </EffectComposer>
    </Canvas>
  );
}

// ------------------------------------------------------------------ helpers
const BASE = 0.12;
const RISE = 1.6;
const WALL = 0.7;
const LOW = 0.2;
const DEG = Math.PI / 180;

const _m = new THREE.Matrix4();
const _q = new THREE.Quaternion();
const _p = new THREE.Vector3();
const _s = new THREE.Vector3();
const _a = new THREE.Vector3();
const _b = new THREE.Vector3();
const _c = new THREE.Color();
const _x = new THREE.Vector3(1, 0, 0);
const _up = new THREE.Vector3(0, 1, 0);
const _qx = new THREE.Quaternion().setFromAxisAngle(_x, Math.PI / 2);
const _flat = new THREE.Quaternion().setFromAxisAngle(_x, -Math.PI / 2);
const HIDDEN = new THREE.Matrix4().compose(new THREE.Vector3(0, -50, 0), new THREE.Quaternion(), new THREE.Vector3(0, 0, 0));

const toColor = (rgb: RGB, k = 1) => _c.setRGB((rgb[0] / 255) * k, (rgb[1] / 255) * k, (rgb[2] / 255) * k, THREE.SRGBColorSpace);

/** Value in [0, 1] to colour: deep violet, then crimson, then ember. 0 is an empty tile. */
function ramp(x: number): RGB {
  if (x <= 1e-9) return [24, 12, 32];
  const t = LOW + (1 - LOW) * Math.min(1, x);
  return t < 0.6 ? mix(C.wine, C.crimson, (t - LOW) / (0.6 - LOW)) : mix(C.crimson, C.ember, (t - 0.6) / 0.4);
}

function hash(i: number) {
  const x = Math.sin(i * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}

type WorldId = keyof typeof WORLD;

interface Cell {
  world: WorldId;
  s: number;
  x: number;
  z: number;
}

/** Every cell of the three worlds, in one list, with its place in the scene. */
function layoutCells(worlds: [WorldId, GridEnv][]) {
  const cells: Cell[] = [];
  const first: Record<WorldId, number> = { maze: 0, cliff: 0, lake: 0 };
  for (const [world, env] of worlds) {
    first[world] = cells.length;
    const [ox, , oz] = WORLD[world];
    for (let s = 0; s < env.nStates; s++) {
      const [r, c] = env.toCell(s);
      cells.push({ world, s, x: ox + c - (env.cols - 1) / 2, z: oz + r - (env.rows - 1) / 2 });
    }
  }
  return { cells, first };
}

/** A path drawn as glowing bars between cell centres, up to `progress` (0..1). Returns its head. */
function drawPath(
  mesh: THREE.InstancedMesh,
  states: number[],
  at: (s: number, out: THREE.Vector3) => THREE.Vector3,
  progress: number,
  width: number,
  head: THREE.Vector3,
): boolean {
  const f = progress * (states.length - 1);
  const whole = Math.floor(f);
  for (let i = 0; i < mesh.count; i++) {
    if (i >= states.length - 1 || i > whole || progress <= 0) {
      mesh.setMatrixAt(i, HIDDEN);
      continue;
    }
    at(states[i], _a);
    at(states[i + 1], _b);
    if (i === whole) _b.lerp(_a, 1 - (f - whole));
    const len = _a.distanceTo(_b);
    if (len < 1e-4) {
      mesh.setMatrixAt(i, HIDDEN);
      continue;
    }
    _p.copy(_b).sub(_a).divideScalar(len);
    _q.setFromUnitVectors(_x, _p);
    _m.compose(_p.copy(_a).add(_b).multiplyScalar(0.5), _q, _s.set(len + width, width, width));
    mesh.setMatrixAt(i, _m);
  }
  mesh.instanceMatrix.needsUpdate = true;
  if (progress <= 0) return false;
  const i = Math.min(whole, states.length - 2);
  at(states[Math.max(0, i)], _a);
  at(states[Math.min(states.length - 1, i + 1)], _b);
  head.copy(_a).lerp(_b, Math.min(1, f - i));
  return true;
}

// ----------------------------------------------------------------- director
function Director({ story, scroll, register }: Props) {
  const invalidate = useThree((s) => s.invalidate);

  const { cells, first } = useMemo(
    () =>
      layoutCells([
        ['maze', story.maze.env],
        ['cliff', story.cliff.env],
        ['lake', story.lake.env],
      ]),
    [story],
  );
  const lakeMax = useMemo(() => Math.max(...story.lake.V), [story]);
  const mazeMax = useMemo(() => Math.max(...story.maze.sweeps[story.maze.sweeps.length - 1]), [story]);

  const tiles = useRef<THREE.InstancedMesh>(null);
  const tops = useRef<THREE.InstancedMesh>(null);
  const arrows = useRef<THREE.InstancedMesh>(null);
  const orbs = useRef<THREE.InstancedMesh>(null);
  const wander = useRef<THREE.InstancedMesh>(null);
  const best = useRef<THREE.InstancedMesh>(null);
  const qPath = useRef<THREE.InstancedMesh>(null);
  const sarsaPath = useRef<THREE.InstancedMesh>(null);
  const wanderMat = useRef<THREE.MeshBasicMaterial>(null);

  const heights = useRef<Float32Array | null>(null);
  const cam = useRef({ pos: new THREE.Vector3(0, 24, 14), look: new THREE.Vector3(), ready: false });

  useEffect(() => {
    const release = register(invalidate);
    invalidate();
    return release;
  }, [register, invalidate]);

  useFrame(({ camera, size, scene }, delta) => {
    if (!tiles.current || !tops.current || !arrows.current || !orbs.current) return;
    if (!wander.current || !best.current || !qPath.current || !sarsaPath.current || !wanderMat.current) return;
    const { u, reduced } = scroll.current;
    let settling = false;

    // ---------------------------------------------------------- camera
    const shot = shotAt(u, reduced);
    const aspect = size.width / Math.max(1, size.height);
    const yaw = shot.yaw * DEG;
    const pitch = shot.pitch * DEG;
    // Tall screens see less width: the camera steps back (and the fog with it).
    const reach = aspect < 1 ? 1.2 + (1 - aspect) * 1.1 : 1;
    const dist = shot.dist * reach;
    const look = _a.set(...shot.focus);
    const pos = _b.set(Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch), Math.cos(pitch) * Math.cos(yaw)).multiplyScalar(dist).add(look);
    // Leave room for the text: the world sits right of centre on wide screens, high on tall ones.
    const opening = smooth(remap(u, ...T.open));
    if (aspect >= 1) {
      const shift = dist * 0.2;
      _p.set(Math.cos(yaw), 0, -Math.sin(yaw)).multiplyScalar(-shift);
    } else {
      _p.set(Math.sin(yaw), 0, Math.cos(yaw)).multiplyScalar(dist * 0.2);
    }
    look.add(_p);
    pos.add(_p);
    const c = cam.current;
    // The scroll clock already glides; this only rounds off the last frame or two.
    const k = reduced || !c.ready ? 1 : 1 - Math.exp(-delta * 14);
    c.pos.lerp(pos, k);
    c.look.lerp(look, k);
    c.ready = true;
    if (c.pos.distanceTo(pos) > 1e-3 || c.look.distanceTo(look) > 1e-3) settling = true;
    camera.position.copy(c.pos);
    camera.lookAt(c.look);

    // Fog lifts at the end, so all three worlds show at once.
    const fog = scene.fog as THREE.Fog;
    fog.near = lerp(18, 90, opening) * reach;
    fog.far = lerp(46, 190, opening) * reach;

    // ---------------------------------------------------------- tiles
    const sweep = sweepAt(u, story);
    const lo = Math.floor(sweep);
    const hi = Math.min(lo + 1, story.maze.sweeps.length - 1);
    const Va = story.maze.sweeps[lo];
    const Vb = story.maze.sweeps[hi];
    const frac = sweep - lo;
    const showValues = u >= T.sweeps[0] - 0.05;

    if (heights.current?.length !== cells.length) heights.current = new Float32Array(cells.length).fill(BASE);
    const h = heights.current;
    const ease = reduced ? 1 : 1 - Math.exp(-delta * 10);

    for (let i = 0; i < cells.length; i++) {
      const { world, s, x, z } = cells[i];
      const env = world === 'maze' ? story.maze.env : world === 'cliff' ? story.cliff.env : story.lake.env;
      const tile = env.tile(s);
      let target = BASE;
      let top: RGB = [24, 12, 32];
      let side: RGB = C.tile;
      let glow = 1;
      if (tile === '#') {
        target = WALL;
        side = [14, 8, 22];
        top = [46, 22, 72];
      } else if (tile === 'G') {
        top = [130, 92, 24];
      } else if (tile === 'C') {
        target = 0.04;
        side = [8, 22, 28];
        top = [26, 72, 84];
        glow = 0.85;
      } else if (tile === 'H') {
        target = 0.02;
        side = [6, 6, 10];
        top = [16, 18, 26];
      } else if (world === 'maze' && showValues) {
        const v = lerp(Va[s], Vb[s], frac) / mazeMax;
        target = BASE + RISE * v;
        top = ramp(v);
        side = mix(C.ink, top, 0.35);
      } else if (world === 'lake') {
        // Ice: cold, a little higher (and lighter) where the plan expects to do well.
        const v = story.lake.V[s] / lakeMax;
        target = BASE + 0.5 * v;
        top = mix([8, 16, 26], C.cyan, 0.06 + 0.2 * v);
        side = mix(C.ink, top, 0.4);
      }
      const y = h[i] + (target - h[i]) * ease;
      if (Math.abs(target - y) > 1e-3) settling = true;
      h[i] = y;
      _m.compose(_p.set(x, y / 2, z), _q.identity(), _s.set(0.92, y, 0.92));
      tiles.current.setMatrixAt(i, _m);
      tiles.current.setColorAt(i, toColor(side));
      _m.compose(_p.set(x, y + 0.002, z), _flat, _s.set(0.9, 0.9, 1));
      tops.current.setMatrixAt(i, _m);
      tops.current.setColorAt(i, toColor(top, glow));
    }
    for (const mesh of [tiles.current, tops.current]) {
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }

    // Arrows of the converged policy appear from the goal outwards.
    const maze = story.maze.env;
    const finalV = story.maze.sweeps[story.maze.sweeps.length - 1];
    for (let s = 0; s < maze.nStates; s++) {
      const cell = cells[first.maze + s];
      const tile = maze.tile(s);
      const p = story.maze.pi[s];
      const top = Math.max(...p);
      const delay = (1 - finalV[s] / mazeMax) * 0.4;
      const grow = tile === '#' || tile === 'G' ? 0 : smooth(remap(u, T.arrows[0] + delay, T.arrows[0] + delay + 0.25));
      for (let a = 0; a < 4; a++) {
        const on = grow > 0 && p[a] >= top - 1e-9 && top > Math.min(...p) + 1e-9;
        if (!on) {
          arrows.current.setMatrixAt(s * 4 + a, HIDDEN);
          continue;
        }
        const [dr, dc] = MOVES[a];
        _q.setFromAxisAngle(_up, Math.atan2(dc, dr)).multiply(_qx);
        _m.compose(_p.set(cell.x + dc * 0.18, h[first.maze + s] + 0.08, cell.z + dr * 0.18), _q, _s.setScalar(grow));
        arrows.current.setMatrixAt(s * 4 + a, _m);
      }
    }
    arrows.current.instanceMatrix.needsUpdate = true;

    // ---------------------------------------------------------- paths and agents
    const at = (world: WorldId) => (s: number, out: THREE.Vector3) => {
      const i = first[world] + s;
      return out.set(cells[i].x, h[i] + 0.16, cells[i].z);
    };
    const head = new THREE.Vector3();
    const orb = (i: number, visible: boolean, color: RGB, size: number, k = 2.2, at?: THREE.Vector3) => {
      if (!visible || !at) {
        orbs.current!.setMatrixAt(i, HIDDEN);
        return;
      }
      _m.compose(_p.copy(at).setY(at.y + size * 0.6), _q.identity(), _s.setScalar(size));
      orbs.current!.setMatrixAt(i, _m);
      orbs.current!.setColorAt(i, toColor(color, k));
    };

    // The lost agent, then the one that knows the way.
    const wandering = remap(u, ...T.wander);
    wanderMat.current.opacity = 1 - smooth(remap(u, ...T.wanderFade));
    const lost = drawPath(wander.current, story.maze.wander, at('maze'), wanderMat.current.opacity > 0.01 ? wandering : 0, 0.05, head);
    if (lost && u < T.wanderFade[1]) orb(0, true, C.cyan, 0.2, 1.6, head);
    else {
      const found = drawPath(best.current, story.maze.path, at('maze'), u >= T.path[0] ? remap(u, ...T.path) : 0, 0.08, head);
      orb(0, found, C.crimson, 0.22, 2.4, head);
    }
    orb(1, drawPath(qPath.current, story.cliff.q.path, at('cliff'), remap(u, ...T.qPath), 0.08, head), C.crimson, 0.22, 2.4, head);
    orb(2, drawPath(sarsaPath.current, story.cliff.sarsa.path, at('cliff'), remap(u, ...T.sarsaPath), 0.08, head), C.violet, 0.22, 1.6, head);

    // A hundred agents on the ice, all following the same plan.
    const t = crowdTime(u, story);
    const crowdOn = u >= T.crowd[0] - 0.4;
    const where = at('lake');
    story.lake.runs.forEach((run, j) => {
      const n = run.states.length;
      const i = Math.min(Math.floor(t), n - 1);
      const f = i >= n - 1 ? 0 : smooth(t - i);
      where(run.states[i], _a);
      where(run.states[Math.min(i + 1, n - 1)], _b);
      const p = _a.lerp(_b, f);
      p.x += (hash(j * 2 + 1) - 0.5) * 0.55;
      p.z += (hash(j * 2 + 7) - 0.5) * 0.55;
      const done = t >= n - 1;
      if (done && run.fate === 'hole') p.y -= 0.35;
      const color = !done ? C.crimson : run.fate === 'goal' ? C.gold : run.fate === 'hole' ? C.cyan : C.mist;
      orb(3 + j, crowdOn, color, 0.09, done && run.fate !== 'goal' ? 0.7 : 2.2, p);
    });
    orbs.current.instanceMatrix.needsUpdate = true;
    if (orbs.current.instanceColor) orbs.current.instanceColor.needsUpdate = true;

    if (settling) invalidate();
  });

  const marks = (world: WorldId, tile: string) =>
    cells.filter((c) => c.world === world && (world === 'maze' ? story.maze.env : world === 'cliff' ? story.cliff.env : story.lake.env).tile(c.s) === tile);

  return (
    <group>
      <instancedMesh ref={tiles} args={[undefined, undefined, cells.length]}>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial roughness={0.45} metalness={0.25} />
      </instancedMesh>
      <instancedMesh ref={tops} args={[undefined, undefined, cells.length]}>
        <planeGeometry args={[1, 1]} />
        <meshBasicMaterial toneMapped={false} />
      </instancedMesh>
      <instancedMesh ref={arrows} frustumCulled={false} args={[undefined, undefined, story.maze.env.nStates * 4]}>
        <coneGeometry args={[0.09, 0.26, 10]} />
        <meshBasicMaterial color={[1.6, 1.3, 1.35]} toneMapped={false} />
      </instancedMesh>
      <instancedMesh ref={orbs} frustumCulled={false} args={[undefined, undefined, 3 + story.lake.runs.length]}>
        <sphereGeometry args={[1, 20, 14]} />
        <meshBasicMaterial toneMapped={false} />
      </instancedMesh>
      <instancedMesh ref={wander} frustumCulled={false} args={[undefined, undefined, story.maze.wander.length]}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial ref={wanderMat} color={[0.3, 1.3, 1.6]} toneMapped={false} transparent />
      </instancedMesh>
      <instancedMesh ref={best} frustumCulled={false} args={[undefined, undefined, story.maze.path.length]}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial color={[2.4, 0.12, 0.36]} toneMapped={false} />
      </instancedMesh>
      <instancedMesh ref={qPath} frustumCulled={false} args={[undefined, undefined, story.cliff.q.path.length]}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial color={[2.2, 0.16, 0.42]} toneMapped={false} />
      </instancedMesh>
      <instancedMesh ref={sarsaPath} frustumCulled={false} args={[undefined, undefined, story.cliff.sarsa.path.length]}>
        <boxGeometry args={[1, 1, 1]} />
        <meshBasicMaterial color={[1.1, 0.55, 2.4]} toneMapped={false} />
      </instancedMesh>

      {(['maze', 'cliff', 'lake'] as const).flatMap((w) =>
        marks(w, 'G').map((c) => <Goal key={`g${w}${c.s}`} position={[c.x, (w === 'maze' ? BASE + RISE : BASE + 0.5) + 0.5, c.z]} />),
      )}
      {(['maze', 'cliff', 'lake'] as const).flatMap((w) =>
        marks(w, 'S').map((c) => (
          <mesh key={`s${w}${c.s}`} position={[c.x, BASE + 0.012, c.z]} rotation={[-Math.PI / 2, 0, Math.PI / 4]}>
            <ringGeometry args={[0.55, 0.62, 4, 1]} />
            <meshBasicMaterial color={[1.6, 0.18, 0.36]} toneMapped={false} />
          </mesh>
        )),
      )}
      {marks('lake', 'H').map((c) => (
        <mesh key={`h${c.s}`} position={[c.x, 0.05, c.z]} rotation={[-Math.PI / 2, 0, 0]}>
          <torusGeometry args={[0.3, 0.03, 10, 40]} />
          <meshBasicMaterial color={[0.3, 1.4, 1.7]} toneMapped={false} />
        </mesh>
      ))}
    </group>
  );
}

/** The goal: a gold diamond above the tiles, with a beam down to its cell. */
function Goal({ position }: { position: [number, number, number] }) {
  const [x, y, z] = position;
  return (
    <group>
      <mesh position={position} rotation={[0, Math.PI / 4, 0]}>
        <octahedronGeometry args={[0.24]} />
        <meshBasicMaterial color={[2.4, 1.7, 0.45]} toneMapped={false} />
      </mesh>
      <mesh position={[x, y / 2, z]}>
        <cylinderGeometry args={[0.025, 0.025, y, 8]} />
        <meshBasicMaterial color={[1.6, 1.1, 0.3]} toneMapped={false} transparent opacity={0.55} />
      </mesh>
    </group>
  );
}
