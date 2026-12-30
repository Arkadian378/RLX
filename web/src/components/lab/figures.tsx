'use client';

/**
 * The bodies of the continuous worlds, and the places they live in. A figure is
 * a small set of named parts; `pose` moves them to a state of the world. The
 * scene draws many of each, so they are kept simple: matter in slate, a few
 * parts lit in the colour of whoever drives.
 */
import * as THREE from 'three';
import { C, light, mix, type RGB } from './colors';

interface Look {
  /** Sizes of the world on screen: how far the camera has to see, and where it looks. */
  width: number;
  height: number;
  centre: [number, number, number];
  Figure: () => React.ReactNode;
  /** The place, for lanes that take `depth` in all. */
  Place: (props: { depth: number }) => React.ReactNode;
  pose: (part: (name: string) => THREE.Object3D, s: Float64Array, action: number, time: number) => void;
  /** The point that leaves a trail. */
  tip: (s: Float64Array) => [number, number];
}

const Matter = ({ color = C.wall }: { color?: RGB }) => <meshStandardMaterial color={light(color)} roughness={0.45} metalness={0.35} />;
/** A part in the driver's colour: the scene paints it. */
const Lit = () => <meshBasicMaterial toneMapped={false} transparent />;
export const LIT = 'lit';

function Beam({ at, size, color, k = 1.2, opacity = 1 }: { at: [number, number, number]; size: [number, number, number]; color: RGB; k?: number; opacity?: number }) {
  return (
    <mesh position={at}>
      <boxGeometry args={size} />
      <meshBasicMaterial color={light(color, k)} toneMapped={false} transparent opacity={opacity} />
    </mesh>
  );
}

// ------------------------------------------------------------ Mountain Car
const HX = 3.4;
const HY = 2.1;
const hill = (x: number): [number, number] => [(x + 0.35) * HX, (0.45 * Math.sin(3 * x) + 0.45) * HY];
const slope = (x: number) => Math.atan2(1.35 * Math.cos(3 * x) * HY, HX);

const HILL = (() => {
  const shape = new THREE.Shape();
  const n = 90;
  const [x0] = hill(-1.32);
  const [x1] = hill(0.66);
  shape.moveTo(x0, -0.35);
  for (let i = 0; i <= n; i++) shape.lineTo(...hill(-1.32 + (1.98 * i) / n));
  shape.lineTo(x1, -0.35);
  return shape;
})();
const RIDGE = (z: number) => new THREE.CatmullRomCurve3(Array.from({ length: 60 }, (_, i) => new THREE.Vector3(...hill(-1.32 + (1.98 * i) / 59), z)));

const mountaincar: Look = {
  width: 7.2,
  height: 3,
  centre: [0, 0.85, 0],
  Figure: () => (
    <group name="car">
      <mesh position={[0, 0.2, 0]}>
        <boxGeometry args={[0.46, 0.13, 0.26]} />
        <Matter />
      </mesh>
      <mesh position={[-0.02, 0.31, 0]} name={LIT}>
        <boxGeometry args={[0.24, 0.1, 0.22]} />
        <Lit />
      </mesh>
      {[-0.14, 0.14].map((x) => (
        <mesh key={x} position={[x, 0.09, 0]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.09, 0.09, 0.3, 20]} />
          <Matter color={C.steel} />
        </mesh>
      ))}
      <mesh name="push" position={[0, 0.2, 0]}>
        <boxGeometry args={[0.2, 0.05, 0.12]} />
        <meshBasicMaterial color={light(C.gold, 1.8)} toneMapped={false} />
      </mesh>
    </group>
  ),
  Place: ({ depth }) => {
    const [gx, gy] = hill(0.5);
    return (
      <group>
        <mesh position={[0, 0, -depth / 2]}>
          <extrudeGeometry args={[HILL, { depth, bevelEnabled: false, curveSegments: 60 }]} />
          <Matter color={C.slate} />
        </mesh>
        {[-depth / 2, depth / 2].map((z) => (
          <mesh key={z}>
            <tubeGeometry args={[RIDGE(z), 90, 0.014, 6]} />
            <meshBasicMaterial color={light(C.ice, 0.9)} toneMapped={false} />
          </mesh>
        ))}
        <Beam at={[gx, gy + 0.45, -depth / 2]} size={[0.03, 0.9, 0.03]} color={C.gold} />
        <Beam at={[gx + 0.17, gy + 0.78, -depth / 2]} size={[0.32, 0.2, 0.02]} color={C.gold} k={1.5} />
        <Beam at={[gx, gy + 0.012, 0]} size={[0.03, 0.02, depth]} color={C.gold} />
      </group>
    );
  },
  pose: (part, [x], action) => {
    const car = part('car');
    const [px, py] = hill(x);
    car.position.set(px, py, 0);
    car.rotation.z = slope(x);
    const push = part('push');
    push.visible = action === 0 || action === 2;
    push.position.x = action === 0 ? 0.32 : -0.32;
  },
  tip: ([x]) => {
    const [px, py] = hill(x);
    return [px, py + 0.3];
  },
};

// ------------------------------------------------------------ CartPole
const POLE = 1.7;
const cartpole: Look = {
  width: 6.4,
  height: 2.9,
  centre: [0, 0.95, 0],
  Figure: () => (
    <group name="cart">
      <mesh position={[0, 0.17, 0]}>
        <boxGeometry args={[0.66, 0.26, 0.34]} />
        <Matter />
      </mesh>
      <mesh name="push" position={[0, 0.17, 0]}>
        <boxGeometry args={[0.16, 0.06, 0.16]} />
        <meshBasicMaterial color={light(C.gold, 1.8)} toneMapped={false} />
      </mesh>
      <group name="pole" position={[0, 0.3, 0]}>
        <mesh position={[0, POLE / 2, 0]} name={LIT}>
          <cylinderGeometry args={[0.028, 0.036, POLE, 12]} />
          <Lit />
        </mesh>
        <mesh position={[0, POLE, 0]} name={LIT}>
          <sphereGeometry args={[0.085, 20, 14]} />
          <Lit />
        </mesh>
      </group>
    </group>
  ),
  Place: ({ depth }) => (
    <group>
      <mesh position={[0, -0.06, 0]}>
        <boxGeometry args={[5.8, 0.08, depth]} />
        <Matter color={C.slate} />
      </mesh>
      {[-1, 1].map((side) => (
        <Beam key={side} at={[side * 2.75, 0.03, 0]} size={[0.04, 0.1, depth]} color={C.ice} />
      ))}
      <Beam at={[0, -0.012, 0]} size={[0.02, 0.02, depth]} color={C.gold} opacity={0.6} />
    </group>
  ),
  pose: (part, [x, , angle], action) => {
    part('cart').position.x = x;
    part('pole').rotation.z = -angle;
    const push = part('push');
    push.visible = action >= 0;
    push.position.x = action === 1 ? -0.4 : 0.4;
  },
  tip: ([x, , angle]) => [x + POLE * Math.sin(angle), 0.3 + POLE * Math.cos(angle)],
};

// ------------------------------------------------------------ Pendulum
const ROD = 1.35;
const pendulum: Look = {
  width: 4.4,
  height: 3.5,
  centre: [0, 1.55, 0],
  Figure: () => (
    <group position={[0, 1.55, 0]}>
      <mesh rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.12, 0.12, 0.2, 24]} />
        <Matter color={C.steel} />
      </mesh>
      <group name="rod">
        <mesh position={[0, ROD / 2, 0]}>
          <boxGeometry args={[0.09, ROD, 0.09]} />
          <Matter />
        </mesh>
        <mesh position={[0, ROD, 0]} name={LIT}>
          <sphereGeometry args={[0.18, 28, 20]} />
          <Lit />
        </mesh>
      </group>
      <mesh name="push">
        <torusGeometry args={[0.26, 0.022, 8, 40, Math.PI * 0.8]} />
        <meshBasicMaterial color={light(C.gold, 1.6)} toneMapped={false} />
      </mesh>
    </group>
  ),
  Place: ({ depth }) => (
    <group>
      <mesh position={[0, 1.55, 0]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.05, 0.05, depth, 12]} />
        <Matter />
      </mesh>
      {[0, 1, 2].map((i) => (
        <mesh key={i} position={[0, 1.55 + ROD, 0]}>
          <ringGeometry args={[0.24 + i * 0.09, 0.252 + i * 0.09, 48]} />
          <meshBasicMaterial color={light(C.gold, 1.2)} toneMapped={false} transparent opacity={0.9 - i * 0.3} side={THREE.DoubleSide} />
        </mesh>
      ))}
    </group>
  ),
  pose: (part, [angle], action) => {
    part('rod').rotation.z = angle;
    const push = part('push');
    push.visible = action === 0 || action === 2;
    push.rotation.z = action === 2 ? Math.PI * 0.1 : Math.PI * 1.1;
  },
  tip: ([angle]) => [-ROD * Math.sin(angle), 1.55 + ROD * Math.cos(angle)],
};

// ------------------------------------------------------------ Acrobot
const LINK = 0.85;
const BAR = 1.85;
const acrobot: Look = {
  width: 4.8,
  height: 3.8,
  centre: [0, 1.75, 0],
  Figure: () => (
    <group name="upper" position={[0, BAR, 0]}>
      <mesh position={[0, -LINK / 2, 0]}>
        <boxGeometry args={[0.1, LINK, 0.1]} />
        <Matter />
      </mesh>
      <group name="lower" position={[0, -LINK, 0]}>
        <mesh name="push">
          <sphereGeometry args={[0.11, 20, 14]} />
          <meshBasicMaterial toneMapped={false} />
        </mesh>
        <mesh position={[0, -LINK / 2, 0]} name={LIT}>
          <boxGeometry args={[0.07, LINK, 0.07]} />
          <Lit />
        </mesh>
        <mesh position={[0, -LINK, 0]} name={LIT}>
          <sphereGeometry args={[0.1, 20, 14]} />
          <Lit />
        </mesh>
      </group>
    </group>
  ),
  Place: ({ depth }) => (
    <group>
      <mesh position={[0, BAR, 0]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.05, 0.05, depth, 12]} />
        <Matter color={C.steel} />
      </mesh>
      <Beam at={[0, BAR + LINK, -depth / 2]} size={[4.2, 0.018, 0.018]} color={C.gold} k={1.4} />
      <Beam at={[0, BAR + LINK, 0]} size={[4.2, 0.004, depth]} color={C.gold} k={0.6} opacity={0.12} />
    </group>
  ),
  pose: (part, [a1, a2], action) => {
    part('upper').rotation.z = a1;
    part('lower').rotation.z = a2;
    const push = part('push') as THREE.Mesh;
    const [r, g, b] = action === 0 || action === 2 ? light(C.gold, 1.7) : light(C.steel, 0.7);
    (push.material as THREE.MeshBasicMaterial).color.setRGB(r, g, b);
  },
  tip: ([a1, a2]) => [LINK * (Math.sin(a1) + Math.sin(a1 + a2)), BAR - LINK * (Math.cos(a1) + Math.cos(a1 + a2))],
};

// ------------------------------------------------------------ Rocket
const SKY = 1.7;
const rocket: Look = {
  width: 5.8,
  height: 4.2,
  centre: [0, 1.75, 0],
  Figure: () => (
    <group name="ship">
      <mesh position={[0, 0.36, 0]}>
        <cylinderGeometry args={[0.1, 0.12, 0.42, 20]} />
        <Matter color={C.steel} />
      </mesh>
      <mesh position={[0, 0.67, 0]} name={LIT}>
        <coneGeometry args={[0.1, 0.22, 20]} />
        <Lit />
      </mesh>
      <mesh position={[0, 0.3, 0]} name={LIT}>
        <cylinderGeometry args={[0.117, 0.119, 0.04, 20]} />
        <Lit />
      </mesh>
      {[-1, 1].map((side) => (
        <mesh key={side} position={[side * 0.15, 0.1, 0]} rotation={[0, 0, side * 0.5]}>
          <boxGeometry args={[0.025, 0.24, 0.05]} />
          <Matter />
        </mesh>
      ))}
      <mesh name="flame" position={[0, -0.06, 0]} rotation={[Math.PI, 0, 0]}>
        <coneGeometry args={[0.085, 0.42, 14]} />
        <meshBasicMaterial color={light(C.gold, 2.4)} toneMapped={false} transparent opacity={0.9} />
      </mesh>
      <mesh name="puff" position={[0, 0.58, 0]}>
        <sphereGeometry args={[0.05, 12, 8]} />
        <meshBasicMaterial color={light(C.ice, 1.8)} toneMapped={false} />
      </mesh>
    </group>
  ),
  Place: ({ depth }) => (
    <group>
      <mesh position={[0, -0.05, 0]}>
        <boxGeometry args={[3 * SKY + 0.4, 0.08, depth + 0.6]} />
        <Matter color={C.slate} />
      </mesh>
      <Beam at={[0, 0, 0]} size={[0.6 * SKY, 0.02, depth + 0.2]} color={C.gold} k={0.45} opacity={0.35} />
      {[-0.3, 0.3].map((x) => (
        <Beam key={x} at={[x * SKY, 0.01, 0]} size={[0.025, 0.03, depth + 0.2]} color={C.gold} k={1.5} />
      ))}
    </group>
  ),
  pose: (part, [x, y, , , tilt], action, time) => {
    const ship = part('ship');
    ship.position.set(x * SKY, y * SKY, 0);
    ship.rotation.z = tilt;
    const flame = part('flame');
    flame.visible = action === 2;
    flame.scale.y = 0.85 + 0.3 * Math.abs(Math.sin(time * 41));
    const puff = part('puff');
    puff.visible = action === 1 || action === 3;
    puff.position.x = action === 1 ? 0.16 : -0.16;
  },
  tip: ([x, y, , , tilt]) => [x * SKY - 0.3 * Math.sin(tilt), y * SKY + 0.3 * Math.cos(tilt)],
};

export const LOOKS: Record<string, Look> = { mountaincar, cartpole, pendulum, acrobot, rocket };

/** How a lit part shows how it ended: gold when it went well, going out when it went badly. */
export const finish = (color: RGB, over: 'well' | 'badly' | 'time' | null): RGB => (over === 'well' ? C.gold : over === 'badly' ? mix(color, C.slate, 0.75) : color);
