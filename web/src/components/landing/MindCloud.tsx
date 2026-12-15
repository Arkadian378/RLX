'use client';

/**
 * The opening of the landing: the agent's memory as a brain that comes apart,
 * every dot falling on the tile where it happened. The data is in mind.ts; here
 * the graphics card moves each vertex between its two places as `unfold` goes
 * from 0 to 1.
 *
 * This is the one part of the story that moves on its own: while the brain is
 * on screen it sways and signals run along its threads. It stops once the page
 * is scrolled past it, and never starts with reduced motion.
 */
import { useMemo, useRef } from 'react';
import * as THREE from 'three';
import { useFrame, useThree } from '@react-three/fiber';
import type { ScrollState } from './StoryScene';
import type { Cloud, Mind } from './mind';
import { T, remap, smooth } from './story';

/** Half the length of the brain, and where its centre hangs over the maze. */
const SCALE = 4.1;
const CENTER = new THREE.Vector3(0, 5.3, 0);

const vertex = /* glsl */ `
  attribute vec3 facing;
  attribute vec3 tile;
  attribute vec3 tint;
  attribute float delay;
  attribute float extra;
  uniform float uUnfold, uSpin, uFade, uPixels, uTime;
  uniform vec3 uCenter;
  varying vec3 vTint;
  varying float vAlpha;
  varying float vAlong;

  vec3 turn(vec3 p, float a) {
    float c = cos(a), s = sin(a);
    return vec3(c * p.x + s * p.z, p.y, c * p.z - s * p.x);
  }

  void main() {
    // Each state leaves in its turn, so the places nearest the goal go first.
    float k = clamp((uUnfold - delay * 0.4) / 0.6, 0.0, 1.0);
    k = k * k * k * (k * (6.0 * k - 15.0) + 10.0);
    vec3 brain = turn(position, uSpin) * ${SCALE.toFixed(2)} + uCenter;
    vec3 p = mix(brain, tile, k);
    p.xz *= 1.0 + 0.35 * sin(3.14159 * k);

    vec4 mv = viewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mv;

    // The far side of the brain is dim, so the folds of the near side can be read.
    vec3 n = normalize(mat3(viewMatrix) * turn(facing, uSpin));
    float near = smoothstep(-0.25, 0.65, dot(n, normalize(-mv.xyz)));
    vTint = tint;
    vAlong = extra;
    #ifdef DOTS
      vAlpha = uFade * mix(mix(0.07, 1.0, near), 0.8, k);
      gl_PointSize = max(1.0, extra * 0.05 * uPixels / -mv.z);
    #else
      vAlpha = uFade * mix(0.35, 0.6, k);
    #endif
  }
`;

const fragment = /* glsl */ `
  uniform float uTime, uLive;
  varying vec3 vTint;
  varying float vAlpha;
  varying float vAlong;

  void main() {
    float a = vAlpha;
    vec3 c = vTint;
    #ifdef DOTS
      a *= smoothstep(0.5, 0.18, length(gl_PointCoord - 0.5));
    #else
      // One signal per thread, running towards the better state.
      float d = fract(vAlong - uTime * 0.22);
      c += uLive * 2.6 * vTint * smoothstep(0.9, 1.0, d);
    #endif
    gl_FragColor = vec4(c, a);
    #include <colorspace_fragment>
  }
`;

function geometryOf(cloud: Cloud) {
  const g = new THREE.BufferGeometry();
  const set = (name: string, data: Float32Array, size: number) => g.setAttribute(name, new THREE.BufferAttribute(data, size));
  set('position', cloud.brain, 3);
  set('facing', cloud.normal, 3);
  set('tile', cloud.tile, 3);
  set('tint', cloud.color, 3);
  set('delay', cloud.delay, 1);
  set('extra', cloud.extra, 1);
  return g;
}

const uniforms = () => ({
  uUnfold: { value: 0 },
  uSpin: { value: 0 },
  uFade: { value: 1 },
  uPixels: { value: 1 },
  uTime: { value: 0 },
  uLive: { value: 0 },
  uCenter: { value: CENTER },
});

export default function MindCloud({ mind, scroll }: { mind: Mind; scroll: React.RefObject<ScrollState> }) {
  const invalidate = useThree((s) => s.invalidate);
  const group = useRef<THREE.Group>(null);
  const time = useRef(0);
  const shapes = useMemo(() => ({ dots: geometryOf(mind.dots), threads: geometryOf(mind.threads) }), [mind]);
  const values = useMemo(() => ({ dots: uniforms(), threads: uniforms() }), []);

  useFrame(({ camera, size, viewport }, delta) => {
    if (!group.current) return;
    const { u, reduced } = scroll.current;
    const shown = u < T.forget[1];
    group.current.visible = shown;
    if (!shown) return;

    const live = !reduced && u < T.unfold[1];
    if (live) time.current += Math.min(delta, 0.05);
    const fov = (camera as THREE.PerspectiveCamera).fov * (Math.PI / 180);
    for (const child of group.current.children) {
      const { uniforms: v } = (child as THREE.Points).material as THREE.ShaderMaterial;
      const unfold = remap(u, ...T.unfold);
      v.uUnfold.value = reduced ? Math.round(unfold) : unfold;
      // In profile, forehead towards the text, swaying a little.
      v.uSpin.value = -Math.PI / 2 + 0.42 + 0.3 * Math.sin(time.current * 0.22);
      v.uFade.value = 1 - smooth(remap(u, ...T.forget));
      v.uPixels.value = (size.height * viewport.dpr) / (2 * Math.tan(fov / 2));
      v.uTime.value = time.current;
      v.uLive.value = live ? 1 : 0;
    }
    if (live) invalidate();
  });

  const material = { vertexShader: vertex, fragmentShader: fragment, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false };
  return (
    <group ref={group}>
      <points geometry={shapes.dots} frustumCulled={false}>
        <shaderMaterial {...material} uniforms={values.dots} defines={{ DOTS: 1 }} />
      </points>
      <lineSegments geometry={shapes.threads} frustumCulled={false}>
        <shaderMaterial {...material} uniforms={values.threads} />
      </lineSegments>
    </group>
  );
}
