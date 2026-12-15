'use client';

/**
 * The look shared by every 3D scene: the ground, the face of a tile and the
 * goal. The landing and the lab draw the same world, so they share these.
 */
import { useMemo, useRef } from 'react';
import * as THREE from 'three';
import { useFrame } from '@react-three/fiber';
import { C, css, light } from '@/components/lab/colors';

export const GROUND = css(C.ink);

/**
 * The face of a tile, multiplied by the tile's colour: a lit rim around a
 * slightly darker glass. One texture for every tile of every scene.
 */
let face: THREE.CanvasTexture | null = null;
export function tileFace(): THREE.CanvasTexture {
  if (face) return face;
  const N = 256;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = N;
  const g = canvas.getContext('2d')!;
  const glass = g.createRadialGradient(N / 2, N / 2, 0, N / 2, N / 2, N * 0.72);
  glass.addColorStop(0, '#b4b4b4');
  glass.addColorStop(1, '#dedede');
  g.fillStyle = glass;
  g.beginPath();
  g.roundRect(2, 2, N - 4, N - 4, 20);
  g.fill();
  g.strokeStyle = '#ffffff';
  g.lineWidth = 7;
  g.beginPath();
  g.roundRect(6, 6, N - 12, N - 12, 17);
  g.stroke();
  face = new THREE.CanvasTexture(canvas);
  face.colorSpace = THREE.SRGBColorSpace;
  face.anisotropy = 8;
  return face;
}

/** The ground: a field of small dots, one at every corner of the grid. */
export function DotField({ size, position = [0, 0, 0], shift = 0 }: { size: number; position?: [number, number, number]; shift?: number }) {
  const geometry = useMemo(() => {
    const n = size + 1;
    const at = new Float32Array(n * n * 3);
    for (let i = 0; i < n * n; i++) at.set([(i % n) - size / 2 + shift, 0, Math.floor(i / n) - size / 2 + shift], i * 3);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(at, 3));
    return g;
  }, [size, shift]);
  return (
    <points geometry={geometry} position={position} raycast={() => null}>
      <pointsMaterial color={light(C.steel, 0.55)} size={0.055} sizeAttenuation />
    </points>
  );
}

/** The goal: a gold diamond over its cell, a beam down to it, and a target on the tile. */
export function Goal({ position, spin = false }: { position: [number, number, number]; spin?: boolean }) {
  const ref = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => {
    if (spin && ref.current) ref.current.rotation.y = clock.elapsedTime * 0.8;
  });
  const [x, y, z] = position;
  return (
    <group>
      <mesh ref={ref} position={position} rotation={[0, Math.PI / 4, 0]} raycast={() => null}>
        <octahedronGeometry args={[0.24]} />
        <meshBasicMaterial color={light(C.gold, 1.7)} toneMapped={false} />
      </mesh>
      <mesh position={[x, y / 2, z]} raycast={() => null}>
        <cylinderGeometry args={[0.018, 0.018, y, 8]} />
        <meshBasicMaterial color={light(C.gold, 1.2)} toneMapped={false} transparent opacity={0.5} />
      </mesh>
      {[0.2, 0.36].map((r) => (
        <mesh key={r} position={[x, 0.14, z]} rotation={[-Math.PI / 2, 0, 0]} raycast={() => null}>
          <ringGeometry args={[r, r + 0.022, 48]} />
          <meshBasicMaterial color={light(C.gold, 1.2)} toneMapped={false} />
        </mesh>
      ))}
    </group>
  );
}
