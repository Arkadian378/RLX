'use client';

/** Whether the browser can draw in 3D, and what to show when it cannot. No three.js in here: pages can ask before loading it. */
import { useSyncExternalStore } from 'react';

let supported: boolean | null = null;
function canDraw(): boolean {
  if (supported === null) {
    const gl = document.createElement('canvas').getContext('webgl2');
    supported = !!gl;
    gl?.getExtension('WEBGL_lose_context')?.loseContext(); // browsers allow only a few at a time
  }
  return supported;
}
const never = () => () => {};

/** Whether this browser can draw in 3D (some have it turned off). True until we know. */
export const useWebGL = () => useSyncExternalStore(never, canDraw, () => true);

/** The scene, or a note in its place: without this a missing WebGL takes the whole page down. */
export function Needs3D({ children, quiet = false }: { children: React.ReactNode; quiet?: boolean }) {
  if (useWebGL()) return children;
  if (quiet) return null;
  return (
    <div className="grid h-full min-h-40 w-full place-items-center p-6 text-center">
      <p className="max-w-[44ch] text-sm text-steel">
        <span className="block font-semibold text-frost">This view needs WebGL, and this browser has it turned off.</span>
        Training, charts and sliders work all the same. To see the 3D, turn on hardware acceleration in the browser settings.
      </p>
    </div>
  );
}
