'use client';

import { useEffect } from 'react';
import { useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';

/**
 * Orbit controls that leave the page alone: a plain scroll, or one finger up and
 * down, still moves the page. Zoom is Ctrl or Cmd with the wheel, or two fingers.
 * `grab` takes every touch: for drawing on the scene.
 */
export function Orbit({ grab = false, ...props }: { grab?: boolean } & React.ComponentProps<typeof OrbitControls>) {
  const controls = useThree((s) => s.controls) as { domElement?: HTMLElement } | null;
  const get = useThree((s) => s.get);
  useEffect(() => {
    const canvas = get().gl.domElement;
    const el = controls?.domElement ?? canvas.parentElement;
    if (!el) return;
    for (const node of [el, canvas]) node.style.touchAction = grab ? 'none' : 'pan-y';
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) e.stopPropagation();
    };
    el.addEventListener('wheel', onWheel, { capture: true, passive: true });
    return () => el.removeEventListener('wheel', onWheel, { capture: true });
  }, [controls, get, grab]);
  return <OrbitControls makeDefault enablePan={false} {...props} />;
}
