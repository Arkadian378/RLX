'use client';

/**
 * Baird's seven states as pillars: six in a ring, the seventh in the middle. The height
 * of a pillar is the value the weights give to its state, and the truth is flat ground.
 * Heights grow with the logarithm: every step up is ten times more.
 */
import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Line } from '@react-three/drei';
import { Bloom, EffectComposer } from '@react-three/postprocessing';
import { DotField, GROUND } from '@/components/scene/look';
import { Orbit } from '@/components/scene/orbit';
import { Needs3D } from '@/components/scene/webgl';
import { LAST, STATES, type TriadStep } from '@/rl/algorithms/triad';
import { C, light, mix } from './colors';
import { FOV, Frame } from './ControlScene';

/** Height of a value of 1, and of each power of ten after it. */
const UNIT = 0.35;
const rise = (v: number) => UNIT * Math.log10(1 + 9 * Math.min(1e30, Math.abs(v)));
/** Past this the scene stops growing: nobody needs to see infinity twice. */
const CEILING = 3.6;
const RADIUS = 2.6;
const place = (s: number): [number, number] => (s === LAST ? [0, 0] : [RADIUS * Math.cos((s * Math.PI) / 3 - Math.PI / 2), RADIUS * Math.sin((s * Math.PI) / 3 - Math.PI / 2)]);

const at = (s: number): [number, number, number] => [place(s)[0], 0.02, place(s)[1]];

interface Props {
  values: number[];
  last: TriadStep | null;
  offPolicy: boolean;
  /** Draw who has just moved: only when the steps are slow enough. */
  slow: boolean;
}

export default function TriadScene(props: Props) {
  return (
    <Needs3D>
      <Canvas frameloop="demand" dpr={[1, 2]} camera={{ position: [0, 5, 9], fov: FOV, near: 0.1, far: 100 }}>
        <color attach="background" args={[GROUND]} />
        <fog attach="fog" args={[GROUND, 11, 26]} />
        <ambientLight intensity={0.8} />
        <directionalLight position={[5, 9, 4]} intensity={1.5} />
        <Frame width={6.6} height={4.4} depth={5.2} centre={[0, 0.9, 0]} from={[0, 0.62, 1]} />
        <Pillars {...props} />
        <DotField size={24} position={[0, -0.02, 0]} />
        <Orbit minDistance={4} maxDistance={40} maxPolarAngle={1.45} />
        <EffectComposer>
          <Bloom mipmapBlur intensity={0.7} luminanceThreshold={0.34} luminanceSmoothing={0.3} />
        </EffectComposer>
      </Canvas>
    </Needs3D>
  );
}

const colour = (v: number, h: number) => (v < 0 ? mix(C.slate, C.ice, Math.min(1, h)) : h < 1.6 ? mix(C.slate, C.crimson, h / 1.6) : mix(C.crimson, C.blush, Math.min(1, (h - 1.6) / 2)));

function Pillars({ values, last, offPolicy, slow }: Props) {
  const invalidate = useThree((s) => s.invalidate);
  const bodies = useRef<(THREE.Mesh | null)[]>([]);
  const orb = useRef<THREE.Mesh>(null);
  const heights = useRef<number[]>(new Array(STATES).fill(0.05));
  const props = useRef({ values, last, slow });
  useEffect(() => {
    props.current = { values, last, slow };
    invalidate();
  }, [values, last, slow, invalidate]);

  useFrame((_, delta) => {
    const { values, last, slow } = props.current;
    const ease = 1 - Math.exp(-Math.min(delta, 0.1) * 9);
    let moving = false;
    bodies.current.forEach((mesh, s) => {
      if (!mesh) return;
      const target = Math.max(0.05, Math.min(CEILING, rise(values[s])));
      const h = (heights.current[s] += (target - heights.current[s]) * ease);
      if (Math.abs(target - h) > 1e-3) moving = true;
      mesh.scale.y = h;
      mesh.position.y = h / 2;
      const [r, g, b] = light(colour(values[s], h), 1.15);
      (mesh.material as THREE.MeshStandardMaterial).color.setRGB(r, g, b);
      (mesh.material as THREE.MeshStandardMaterial).emissive.setRGB(r * 0.35, g * 0.35, b * 0.35);
    });
    if (orb.current) {
      orb.current.visible = slow && !!last;
      if (last) {
        const [x, z] = place(last.next);
        const to = new THREE.Vector3(x, heights.current[last.next] + 0.28, z);
        if (orb.current.position.distanceTo(to) > 0.01) moving = true;
        orb.current.position.lerp(to, ease);
      }
    }
    if (moving) invalidate();
  });

  const [cx, cz] = place(LAST);
  return (
    <group>
      {Array.from({ length: STATES }, (_, s) => {
        const [x, z] = place(s);
        return (
          <group key={s}>
            <mesh
              ref={(m) => {
                bodies.current[s] = m;
              }}
              position={[x, 0, z]}
            >
              <cylinderGeometry args={[0.42, 0.42, 1, 40]} />
              <meshStandardMaterial roughness={0.4} metalness={0.2} />
            </mesh>
            <mesh position={[x, 0.01, z]} rotation={[-Math.PI / 2, 0, 0]}>
              <ringGeometry args={[0.52, 0.56, 48]} />
              <meshBasicMaterial color={light(s === LAST ? C.gold : C.steel, 0.9)} toneMapped={false} />
            </mesh>
            {/* Solid: to the seventh. Dashed: to any of the six, only the behaviour takes it. */}
            {s !== LAST && <Line points={[[x * 0.78, 0.02, z * 0.78], [cx + x * 0.24, 0.02, cz + z * 0.24]]} color={new THREE.Color(...light(C.frost, 0.8))} lineWidth={1.6} />}
            {s !== LAST && offPolicy && <Line points={[[x, 0.02, z], at((s + 1) % LAST)]} color={new THREE.Color(...light(C.steel, 0.8))} lineWidth={1.4} dashed dashSize={0.14} gapSize={0.12} />}
          </group>
        );
      })}
      <mesh ref={orb} visible={false} position={[0, 1, 0]}>
        <sphereGeometry args={[0.15, 24, 16]} />
        <meshBasicMaterial color={light(C.flare, 1.5)} toneMapped={false} />
      </mesh>
    </group>
  );
}
