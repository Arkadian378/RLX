/**
 * The picture a link shows when it is shared: `/og/<lesson>.png`, and `/og/rlx.png` for
 * the other pages. Made once, at build time. The board is not a drawing: it is the value
 * map of a world, computed here by value iteration.
 */
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { ImageResponse } from 'next/og';
import { C, css, ramp } from '@/components/lab/colors';
import { MISSIONS, inLab } from '@/lib/missions';
import { SITE } from '@/lib/site';
import { ENV_PRESETS, makeEnv } from '@/rl/envs';
import { LESSONS, makeAgent } from '@/rl/registry';
import { Trainer } from '@/rl/trainer';

export const dynamic = 'force-static';
export const dynamicParams = false;

const HOME = 'rlx';
const SIZE = { width: 1200, height: 630 };
/** For the lessons that do not live on a grid. */
const SPARE = ['gridworld', 'frozenlake8', 'cliffwalking', 'shortcut'];

export function generateStaticParams() {
  return [HOME, ...LESSONS.map((l) => l.id)].map((id) => ({ file: `${id}.png` }));
}

export async function GET(_: Request, { params }: { params: Promise<{ file: string }> }) {
  const id = (await params).file.replace(/\.png$/, '');
  const i = LESSONS.findIndex((l) => l.id === id);
  const lesson = LESSONS[i];
  const mission = MISSIONS[id];
  const world = inLab(mission) && ENV_PRESETS.some((p) => p.id === mission.world) ? mission.world : SPARE[Math.max(0, i) % SPARE.length];
  const font = (file: string) => readFile(path.join(process.cwd(), 'assets', 'fonts', file));
  const [display, text] = await Promise.all([font('HubotSans-SemiBold.ttf'), font('MonaSans-Regular.ttf')]);
  const title = lesson?.name ?? 'Reinforcement learning, made visible';

  return new ImageResponse(
    (
      <div style={{ width: '100%', height: '100%', display: 'flex', background: css(C.ink), color: css(C.frost), fontFamily: 'Mona', padding: 64, justifyContent: 'space-between', alignItems: 'center' }}>
        <div style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between', width: 600, height: '100%' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 18 }}>
            <svg width="52" height="52" viewBox="0 0 64 64" fill="none">
              <path d="M14 2H62V50L50 62H2V14Z" fill="#C1123F" />
              <path d="M16 47L26 27L41 37L48 17" stroke="#EEF1F5" strokeWidth="4" strokeLinejoin="round" />
              <circle cx="16" cy="47" r="6" fill="#EEF1F5" />
              <circle cx="26" cy="27" r="4.5" fill="#EEF1F5" />
              <circle cx="41" cy="37" r="4.5" fill="#EEF1F5" />
              <path d="M48 7L57 16L48 25L39 16Z" fill="#F6C2CF" />
            </svg>
            <div style={{ fontFamily: 'Hubot', fontSize: 32 }}>{SITE.name}</div>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column' }}>
            <div style={{ fontFamily: 'Hubot', fontSize: title.length > 24 ? 60 : 72, lineHeight: 1.04, letterSpacing: '-0.02em' }}>{title}</div>
            <div style={{ marginTop: 26, fontSize: 28, lineHeight: 1.4, color: '#B9C2CE' }}>{lesson?.summary ?? 'A journey from bandits to multi-agent RL. Every algorithm learns live, in your browser.'}</div>
          </div>
          <div style={{ display: 'flex', fontSize: 24, color: css(C.steel) }}>{lesson ? `Lesson ${i + 1} of ${LESSONS.length}, by ${SITE.author}` : `By ${SITE.author}`}</div>
        </div>
        <Board world={world} />
      </div>
    ),
    {
      ...SIZE,
      fonts: [
        { name: 'Hubot', data: display, weight: 600 },
        { name: 'Mona', data: text, weight: 400 },
      ],
    },
  );
}

/** The world as the 2D view of the lab paints it. */
function Board({ world }: { world: string }) {
  const env = makeEnv(world);
  const agent = makeAgent('value_iteration', env, { gamma: 0.95 });
  const trainer = new Trainer(env, agent);
  for (let sweep = 0; sweep < 500 && !trainer.done; sweep++) trainer.runEpisodes(1);
  const V = agent.values();
  const open = Array.from(V.keys()).filter((s) => !env.isTerminal(s) && !'#C'.includes(env.tile(s)));
  const [lo, hi] = [Math.min(...open.map((s) => V[s])), Math.max(...open.map((s) => V[s]))];
  const side = Math.floor(Math.min(420 / env.cols, 420 / env.rows));
  const gap = Math.max(3, Math.round(side * 0.07));
  const colour = (s: number) => {
    const tile = env.tile(s);
    if (tile === '#') return 'transparent';
    if (tile === 'G') return css(C.gold);
    if (tile === 'H' || tile === 'C') return css(C.ice, 0.28);
    return css(ramp(0.12 + (0.88 * (V[s] - lo)) / (hi - lo || 1)));
  };
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap }}>
      {Array.from({ length: env.rows }, (_, r) => (
        <div key={r} style={{ display: 'flex', gap }}>
          {Array.from({ length: env.cols }, (_, c) => (
            <div key={c} style={{ width: side - gap, height: side - gap, borderRadius: side * 0.12, background: colour(r * env.cols + c) }} />
          ))}
        </div>
      ))}
    </div>
  );
}
