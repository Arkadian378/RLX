'use client';

/**
 * The continuous worlds in 3D: the stage where the bodies move, one per lane,
 * and the value landscape, which rises and falls while the agent learns.
 * Both read the engine on every frame, and draw only while something moves.
 */
import { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Bloom, EffectComposer } from '@react-three/postprocessing';
import { DotField, GROUND } from '@/components/scene/look';
import { Orbit } from '@/components/scene/orbit';
import { Needs3D } from '@/components/scene/webgl';
import { C, light, valueScale } from './colors';
import { SIDE, type ControlEngine } from './control-engine';
import { LIT, LOOKS, finish } from './figures';

export const FOV = 34;
/** Points of the trail behind every body. */
const TRAIL = 70;
const FAR = 9999;

export function Stage({ engine }: { engine: ControlEngine }) {
  return (
    <Scene>
      <Actors key={engine.worldId} engine={engine} />
      <DotField size={40} position={[0, -0.5, 0]} />
    </Scene>
  );
}

export function Landscape({ engine }: { engine: ControlEngine }) {
  const n = engine.panes.length;
  return (
    <Scene>
      <Frame width={n * 4.4 + 0.4} height={3} depth={4} centre={[0, 0.55, 0]} from={[0.55, 0.72, 1]} />
      {engine.panes.map((_, i) => (
        <Relief key={`${engine.worldId}/${i}`} engine={engine} index={i} x={(i - (n - 1) / 2) * 4.6} />
      ))}
      <DotField size={40} position={[0, -0.12, 0]} />
    </Scene>
  );
}

export function Scene({ children }: { children: React.ReactNode }) {
  return (
    <Needs3D>
      <Canvas frameloop="demand" dpr={[1, 2]} camera={{ position: [0, 3, 9], fov: FOV, near: 0.1, far: 200 }} gl={{ antialias: true, preserveDrawingBuffer: true }}>
        <color attach="background" args={[GROUND]} />
        <fog attach="fog" args={[GROUND, 14, 40]} />
        <ambientLight intensity={0.9} />
        <directionalLight position={[4, 9, 6]} intensity={2.4} />
        <directionalLight position={[-6, 3, -4]} intensity={1.1} color={light(C.ice)} />
        {children}
        <Orbit minDistance={2} maxDistance={40} maxPolarAngle={Math.PI / 2 - 0.03} />
        <EffectComposer>
          <Bloom mipmapBlur intensity={0.85} luminanceThreshold={0.32} luminanceSmoothing={0.3} />
        </EffectComposer>
      </Canvas>
    </Needs3D>
  );
}

/** Put the camera where a box this large fits, whatever the shape of the view. */
export function Frame({ width, height, depth, centre, from }: { width: number; height: number; depth: number; centre: readonly [number, number, number]; from: readonly [number, number, number] }) {
  const { camera, size, invalidate, get } = useThree();
  const controls = useThree((s) => s.controls) as { target: THREE.Vector3; update: () => void } | null;
  const aspect = size.width / size.height;
  const [cx, cy, cz] = centre;
  const [fx, fy, fz] = from;
  useEffect(() => {
    const half = Math.tan((FOV * Math.PI) / 360);
    const distance = Math.max(height, width / aspect) / 2 / half + depth / 2 + 0.4;
    camera.position.set(fx, fy, fz).normalize().multiplyScalar(distance).add(new THREE.Vector3(cx, cy, cz));
    const { fog } = get().scene;
    if (fog instanceof THREE.Fog) [fog.near, fog.far] = [distance * 1.3, distance * 3.2];
    controls?.target.set(cx, cy, cz);
    controls?.update();
    invalidate();
  }, [camera, controls, get, invalidate, aspect, width, height, depth, cx, cy, cz, fx, fy, fz]);
  return null;
}

/** Draw again whenever the engine says that something changed. */
function useEngine(engine: ControlEngine) {
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => {
    invalidate();
    return engine.subscribe(() => invalidate());
  }, [engine, invalidate]);
}

function Actors({ engine }: { engine: ControlEngine }) {
  const look = LOOKS[engine.worldId];
  const n = engine.bodies().length;
  const gap = n > 2 ? 0.4 : 1;
  const depth = Math.max(1.2, n * gap + 0.2);
  const group = useRef<THREE.Group>(null);
  const trails = useRef<THREE.LineSegments>(null);
  /** Where the tips have been, a ring of points per body. */
  const past = useRef<{ x: number; y: number }[][]>([]);
  useEngine(engine);

  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * TRAIL * 6), 3));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * TRAIL * 6), 3));
    return g;
  }, [n]);
  useEffect(() => () => geometry.dispose(), [geometry]);

  useFrame(({ clock, invalidate }) => {
    if (!group.current || !trails.current) return;
    const at = trails.current.geometry.getAttribute('position') as THREE.BufferAttribute;
    const tint = trails.current.geometry.getAttribute('color') as THREE.BufferAttribute;
    const bodies = engine.bodies();
    group.current.children.forEach((figure, i) => {
      const body = bodies[i];
      figure.visible = !!body;
      if (!body) return;
      const part = (name: string) => figure.getObjectByName(name)!;
      look.pose(part, body.state, body.action, clock.elapsedTime);
      const color = light(finish(body.color, body.over), body.over === 'badly' ? 0.8 : 1.5);
      figure.traverse((o) => {
        if (o.name === LIT) ((o as THREE.Mesh).material as THREE.MeshBasicMaterial).color.setRGB(...color);
      });

      const [x, y] = look.tip(body.state);
      const line = (past.current[i] ??= []);
      const last = line[line.length - 1];
      // A new episode starts somewhere else: a new trail.
      if (last && Math.hypot(x - last.x, y - last.y) > 0.9) line.length = 0;
      if (!last || Math.hypot(x - last.x, y - last.y) > 0.012) line.push({ x, y });
      if (line.length > TRAIL) line.shift();
      const z = figure.position.z;
      for (let k = 0; k < TRAIL; k++) {
        const [a, b] = [line[k], line[k + 1]];
        const j = (i * TRAIL + k) * 2;
        at.setXYZ(j, a && b ? a.x : FAR, a?.y ?? 0, z);
        at.setXYZ(j + 1, a && b ? b.x : FAR, b?.y ?? 0, z);
        const fade = (k + 1) / Math.max(1, line.length);
        const glow = light(body.color, 0.9 * fade * fade);
        tint.setXYZ(j, ...glow);
        tint.setXYZ(j + 1, ...glow);
      }
    });
    at.needsUpdate = tint.needsUpdate = true;
    if (engine.lively) invalidate();
  });

  return (
    <>
      <Frame width={look.width} height={look.height} depth={depth * 1.15} centre={look.centre} from={n > 2 ? [0.5, 0.42, 1] : [0.16, 0.2, 1]} />
      <look.Place depth={depth} />
      <group ref={group}>
        {Array.from({ length: n }, (_, i) => (
          <group key={i} position={[0, 0, (i - (n - 1) / 2) * gap]}>
            <look.Figure />
          </group>
        ))}
      </group>
      <lineSegments ref={trails} geometry={geometry} frustumCulled={false}>
        <lineBasicMaterial vertexColors toneMapped={false} transparent blending={THREE.AdditiveBlending} depthWrite={false} />
      </lineSegments>
    </>
  );
}

const SIZE = 4;
const HEIGHT = 1.35;
/** How fast the landscape settles on new values, per second. */
const SETTLE = 9;

function Relief({ engine, index, x }: { engine: ControlEngine; index: number; x: number }) {
  const surface = useRef<THREE.Mesh>(null);
  const path = useRef<THREE.LineSegments>(null);
  const dot = useRef<THREE.Mesh>(null);
  const beam = useRef<THREE.Mesh>(null);
  /** Heights and colours on screen: they follow the values with a little inertia. */
  const shown = useRef(new Float32Array(SIDE * SIDE * 4));
  useEngine(engine);

  const { sheet, mesh, trail } = useMemo(() => {
    const sheet = new THREE.PlaneGeometry(SIZE, SIZE, SIDE - 1, SIDE - 1).rotateX(-Math.PI / 2);
    sheet.setAttribute('color', new THREE.BufferAttribute(new Float32Array(SIDE * SIDE * 3), 3));
    // The mesh of lines over the surface shares its points, so they move together.
    const mesh = new THREE.BufferGeometry();
    mesh.setAttribute('position', sheet.getAttribute('position'));
    mesh.setAttribute('color', sheet.getAttribute('color'));
    const pairs: number[] = [];
    for (let i = 0; i < SIDE * SIDE; i++) {
      if (i % SIDE < SIDE - 1) pairs.push(i, i + 1);
      if (i + SIDE < SIDE * SIDE) pairs.push(i, i + SIDE);
    }
    mesh.setIndex(pairs);
    const trail = new THREE.BufferGeometry();
    trail.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * 2 * 1000), 3));
    return { sheet, mesh, trail };
  }, []);
  useEffect(
    () => () => {
      sheet.dispose();
      mesh.dispose();
      trail.dispose();
    },
    [sheet, mesh, trail],
  );

  useFrame(({ invalidate }, dt) => {
    if (!surface.current || !path.current || !dot.current || !beam.current) return;
    const land = engine.land(index);
    const scale = valueScale(land, () => true);
    const at = surface.current.geometry.getAttribute('position') as THREE.BufferAttribute;
    const tint = surface.current.geometry.getAttribute('color') as THREE.BufferAttribute;
    const now = shown.current;
    const f = 1 - Math.exp(-SETTLE * Math.min(dt, 0.05));
    let moved = 0;
    for (let i = 0; i < SIDE * SIDE; i++) {
      // Values come row by row from the bottom; the points of the plane start from the far side.
      const v = land[(SIDE - 1 - Math.floor(i / SIDE)) * SIDE + (i % SIDE)];
      const [r, g, b] = light(scale.color(v), 0.62);
      const to = [scale.height(v) * HEIGHT, r, g, b];
      for (let c = 0; c < 4; c++) {
        const gap = to[c] - now[i * 4 + c];
        now[i * 4 + c] += gap * f;
        moved = Math.max(moved, Math.abs(gap));
      }
      at.setY(i, now[i * 4]);
      tint.setXYZ(i, now[i * 4 + 1], now[i * 4 + 2], now[i * 4 + 3]);
    }
    at.needsUpdate = tint.needsUpdate = true;

    const over = (s: Float64Array): [number, number, number] => {
      const [px, py] = engine.placeOf(s);
      // The height between the four points around it.
      const [u, v] = [px * (SIDE - 1), (1 - py) * (SIDE - 1)];
      const [i, j] = [Math.min(SIDE - 2, Math.floor(u)), Math.min(SIDE - 2, Math.floor(v))];
      const h = (di: number, dj: number) => now[((j + dj) * SIDE + i + di) * 4];
      const [a, b] = [u - i, v - j];
      const y = (h(0, 0) * (1 - a) + h(1, 0) * a) * (1 - b) + (h(0, 1) * (1 - a) + h(1, 1) * a) * b;
      return [(px - 0.5) * SIZE, y + 0.04, (0.5 - py) * SIZE];
    };
    const body = engine.bodies()[engine.panes.length === 1 && engine.play?.rival ? 0 : index];
    if (body) {
      const [px, py, pz] = over(body.state);
      dot.current.position.set(px, py + 0.04, pz);
      beam.current.position.set(px, py + 0.5, pz);
      const c = light(body.color, 1.8);
      (dot.current.material as THREE.MeshBasicMaterial).color.setRGB(...c);
      (beam.current.material as THREE.MeshBasicMaterial).color.setRGB(...c);
    }
    const walk = engine.walk(index);
    const line = path.current.geometry.getAttribute('position') as THREE.BufferAttribute;
    let n = 0;
    let from = walk.length ? over(walk[0]) : null;
    for (let k = 1; k < walk.length && n + 2 <= line.count; k++) {
      const to = over(walk[k]);
      // An angle that goes round leaves from one side and comes back from the other: no line across.
      if (Math.abs(to[0] - from![0]) < SIZE / 2 && Math.abs(to[2] - from![2]) < SIZE / 2) {
        line.setXYZ(n++, ...from!);
        line.setXYZ(n++, ...to);
      }
      from = to;
    }
    path.current.geometry.setDrawRange(0, n);
    line.needsUpdate = true;
    if (engine.lively || moved > 1e-3) invalidate();
  });

  return (
    <group position={[x, 0, 0]}>
      <mesh ref={surface} geometry={sheet} frustumCulled={false}>
        <meshBasicMaterial vertexColors transparent opacity={0.7} side={THREE.DoubleSide} polygonOffset polygonOffsetFactor={1} />
      </mesh>
      <lineSegments geometry={mesh} frustumCulled={false}>
        <lineBasicMaterial vertexColors toneMapped={false} transparent opacity={0.55} blending={THREE.AdditiveBlending} />
      </lineSegments>
      <lineSegments ref={path} geometry={trail} frustumCulled={false}>
        <lineBasicMaterial color={light(C.frost, 0.9)} toneMapped={false} transparent opacity={0.6} />
      </lineSegments>
      <mesh ref={dot}>
        <sphereGeometry args={[0.075, 20, 14]} />
        <meshBasicMaterial toneMapped={false} />
      </mesh>
      <mesh ref={beam}>
        <cylinderGeometry args={[0.008, 0.008, 0.9, 6]} />
        <meshBasicMaterial toneMapped={false} transparent opacity={0.55} />
      </mesh>
    </group>
  );
}
