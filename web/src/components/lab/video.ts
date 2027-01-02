/**
 * A video of what the lab shows, made in the browser: the views are copied on a canvas
 * with a title, and the browser encodes it. Nothing is uploaded.
 */
import { C, css } from './colors';

const WIDTH = 1280;
const HEIGHT = 720;
const TOP = 84;
const FOOT = 40;
const FPS = 30;
const TYPES = ['video/mp4;codecs=avc1.42E01F', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'];

export interface Caption {
  title: string;
  /** On the right: how far the training is. */
  count: string;
  foot: string;
}

const typeHere = () => (typeof MediaRecorder === 'undefined' ? undefined : TYPES.find((t) => MediaRecorder.isTypeSupported(t)));
export const canFilm = (): boolean => !!typeHere() && 'captureStream' in HTMLCanvasElement.prototype;

/** Films until `stop`. Resolves with the file, or null if nothing was recorded. */
export function film(views: () => HTMLCanvasElement[], caption: () => Caption): { stop: () => void; done: Promise<File | null> } {
  const type = typeHere()!;
  const canvas = document.createElement('canvas');
  canvas.width = WIDTH;
  canvas.height = HEIGHT;
  const g = canvas.getContext('2d')!;
  const style = getComputedStyle(document.documentElement);
  const font = (name: string, spare: string) => style.getPropertyValue(name).trim() || spare;
  const [display, mono] = [font('--font-hubot', 'sans-serif'), font('--font-jetbrains', 'monospace')];

  const draw = () => {
    g.fillStyle = css(C.ink);
    g.fillRect(0, 0, WIDTH, HEIGHT);
    const shown = views().filter((v) => v.width && v.height);
    const room = WIDTH / Math.max(1, shown.length);
    shown.forEach((v, i) => {
      const k = Math.min((room - 24) / v.width, (HEIGHT - TOP - FOOT) / v.height);
      g.drawImage(v, room * i + (room - v.width * k) / 2, TOP + (HEIGHT - TOP - FOOT - v.height * k) / 2, v.width * k, v.height * k);
    });
    const { title, count, foot } = caption();
    g.textBaseline = 'middle';
    g.textAlign = 'left';
    g.fillStyle = css(C.frost);
    g.font = `600 30px ${display}`;
    g.fillText(title, 36, TOP / 2);
    g.textAlign = 'right';
    g.fillStyle = css(C.blush);
    g.font = `22px ${mono}`;
    g.fillText(count, WIDTH - 36, TOP / 2);
    g.fillStyle = css(C.steel);
    g.font = `16px ${mono}`;
    g.fillText(foot, WIDTH - 36, HEIGHT - FOOT / 2);
  };

  draw();
  const recorder = new MediaRecorder(canvas.captureStream(FPS), { mimeType: type, videoBitsPerSecond: 9_000_000 });
  const parts: Blob[] = [];
  let raf = requestAnimationFrame(function frame() {
    draw();
    raf = requestAnimationFrame(frame);
  });
  const done = new Promise<File | null>((resolve) => {
    recorder.ondataavailable = (e) => e.data.size && parts.push(e.data);
    recorder.onerror = () => recorder.state !== 'inactive' && recorder.stop();
    recorder.onstop = () => {
      cancelAnimationFrame(raf);
      const plain = type.split(';')[0];
      resolve(parts.length ? new File(parts, `rlx.${plain.split('/')[1]}`, { type: plain }) : null);
    };
  });
  recorder.start(500);
  return { stop: () => recorder.state !== 'inactive' && recorder.stop(), done };
}

export function save(file: File, name: string) {
  const url = URL.createObjectURL(file);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${name}.${file.name.split('.').pop()}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
