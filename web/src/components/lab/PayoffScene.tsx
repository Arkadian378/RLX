'use client';

/** Tables of numbers as blocks in 3D: one block per joint action, a gold mark on the one the team would choose. */
import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { useFrame, useThree } from '@react-three/fiber';
import type { Payoff } from '@/rl/matrix';
import { DotField, tileFace } from '@/components/scene/look';
import { C, light, valueScale } from './colors';
import { Frame, Scene } from './ControlScene';

const TALL = 1.5;
const FLOOR = 0.06;
/** How fast blocks settle on new values, per second. */
const SETTLE = 8;

interface Props {
  tables: Payoff[];
  /** The joint action marked in each table. */
  chosen: [number, number][];
  /** The largest number of the true tables: every view shares the scale. */
  top: number;
}

export default function PayoffScene(props: Props) {
  const labels = useRef<(HTMLSpanElement | null)[]>([]);
  const n = props.tables[0].length;
  const count = props.tables.length * n * n;
  return (
    <div className="relative h-full w-full overflow-hidden">
      <Scene>
        <Blocks key={`${props.tables.length}/${n}`} {...props} labels={labels} />
        <DotField size={30} position={[0, -0.6, 0]} />
      </Scene>
      {Array.from({ length: count }, (_, i) => (
        <span
          key={i}
          ref={(el) => {
            labels.current[i] = el;
          }}
          className="pointer-events-none absolute top-0 left-0 font-mono text-xs text-frost [text-shadow:0_0_6px_var(--color-ink)]"
        />
      ))}
    </div>
  );
}

function Blocks({ tables, chosen, top, labels }: Props & { labels: React.RefObject<(HTMLSpanElement | null)[]> }) {
  const n = tables[0].length;
  const pitch = n + 1.1;
  const group = useRef<THREE.Group>(null);
  const marks = useRef<THREE.Group>(null);
  const shown = useRef<number[]>([]);
  const { invalidate } = useThree();
  useEffect(() => invalidate(), [tables, chosen, top, invalidate]);

  const place = (t: number, a: number, b: number): [number, number] => [(t - (tables.length - 1) / 2) * pitch + b - (n - 1) / 2, a - (n - 1) / 2];
  const all = tables.flatMap((table, t) => table.flatMap((row, a) => row.map((v, b) => ({ v, t, a, b }))));

  useFrame(({ camera, size, clock }, dt) => {
    if (!group.current || !marks.current) return;
    const scale = valueScale([...all.map(({ v }) => v), top, -top], () => true);
    const f = 1 - Math.exp(-SETTLE * Math.min(dt, 0.05));
    let moved = 0;
    const at = new THREE.Vector3();
    group.current.children.forEach((block, i) => {
      const { v, t, a, b } = all[i];
      const now = (shown.current[i] ??= 0);
      const next = (shown.current[i] = now + (v - now) * f);
      moved = Math.max(moved, Math.abs(v - next));
      const h = (next / top) * TALL;
      const [x, z] = place(t, a, b);
      block.scale.y = Math.max(0.03, Math.abs(h));
      block.position.set(x, FLOOR + h / 2, z);
      ((block as THREE.Mesh).material as THREE.MeshStandardMaterial).color.setRGB(...light(scale.color(next), 1.15));
      const el = labels.current[i];
      if (!el) return;
      at.set(x, FLOOR + Math.max(h, 0) + 0.05, z).project(camera);
      el.style.transform = `translate(${((at.x + 1) / 2) * size.width}px, ${((1 - at.y) / 2) * size.height}px) translate(-50%, -50%)`;
      el.textContent = String(Math.round(next * 10) / 10 || 0);
    });
    marks.current.children.forEach((mark, t) => {
      const [a, b] = chosen[t];
      const [x, z] = place(t, a, b);
      const h = (shown.current[t * n * n + a * n + b] / top) * TALL;
      mark.position.x += (x - mark.position.x) * f;
      mark.position.z += (z - mark.position.z) * f;
      mark.position.y = FLOOR + Math.max(h, 0) + 0.5;
      mark.rotation.y = clock.elapsedTime;
      moved = Math.max(moved, Math.abs(x - mark.position.x), Math.abs(z - mark.position.z));
    });
    if (moved > 0.004) invalidate();
  });

  return (
    <>
      <Frame width={tables.length * pitch + 0.9} height={n + 1.6} depth={n + 1} centre={[0, 0.35, 0]} from={[0, 1.35, 1]} />
      {tables.map((_, t) => (
        <mesh key={t} position={[(t - (tables.length - 1) / 2) * pitch, 0, 0]}>
          <boxGeometry args={[n + 0.16, 0.06, n + 0.16]} />
          <meshStandardMaterial color={light(C.slate)} roughness={0.6} transparent opacity={0.75} />
        </mesh>
      ))}
      <group ref={group}>
        {all.map((_, i) => (
          <mesh key={i}>
            <boxGeometry args={[0.8, 1, 0.8]} />
            <meshStandardMaterial map={tileFace()} roughness={0.5} />
          </mesh>
        ))}
      </group>
      <group ref={marks}>
        {tables.map((_, t) => (
          <mesh key={t} position={[...([(t - (tables.length - 1) / 2) * pitch, 1, 0] as const)]}>
            <octahedronGeometry args={[0.15]} />
            <meshBasicMaterial color={light(C.gold, 1.7)} toneMapped={false} />
          </mesh>
        ))}
      </group>
    </>
  );
}
