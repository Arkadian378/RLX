'use client';

/**
 * The landing page as one long scroll over a fixed 3D scene. Scrolling is the
 * clock: it runs Value Iteration forward (and back, if you scroll up), draws
 * the paths, releases the crowd. Text blocks cross-fade on the same clock,
 * each one arriving while the previous one leaves. The clock follows the page
 * with a little inertia, so the whole story glides rather than steps.
 */
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import dynamic from 'next/dynamic';
import Link from 'next/link';
import { ArrowDown, ArrowRight } from 'lucide-react';
import Tex from '@/components/site/Tex';
import { css, C, type RGB } from '@/components/lab/colors';
import { ALGORITHMS } from '@/rl/registry';
import type { ScrollState } from './StoryScene';
import { EXPERIENCE } from './mind';
import { LENGTH, buildStory, crowdCounts, crowdTime, remap, smoother, sweepAt, type Story } from './story';

const StoryScene = dynamic(() => import('./StoryScene'), { ssr: false });

/** How fast the story catches up with the page, per second: higher is snappier. */
const RESPONSE = 6;
/** How long a text block takes to fade in or out, in viewport heights. */
const FADE = 0.45;

interface Beat {
  /** Visible from u = a to u = b (viewport heights of scrolling). */
  a: number;
  b: number;
  render: (story: Story | null) => ReactNode;
  /** The last block stays, and holds the links. */
  last?: boolean;
}

const h2 = 'font-display text-[clamp(2rem,4vw,3.7rem)] font-semibold leading-[1.04] tracking-[-0.03em] text-frost text-balance';
const body = 'mt-5 max-w-[36ch] text-lg leading-relaxed text-frost/80 md:text-xl';

function Swatch({ color, label }: { color: RGB; label: string }) {
  return (
    <span className="mb-4 flex items-center gap-3 text-sm font-medium text-frost/80">
      <span className="h-1 w-8 rounded-full" style={{ background: css(color), boxShadow: `0 0 12px ${css(color, 0.8)}` }} />
      {label}
    </span>
  );
}

const BEATS: Beat[] = [
  {
    a: -1,
    b: 0.8,
    render: () => (
      <>
        <h1 className="font-display text-[clamp(3rem,7.4vw,6.8rem)] font-semibold leading-[0.95] tracking-[-0.045em] text-frost mb-8">
          Watch an agent learn.
        </h1>
        <p className={body}>
          This is the memory of a Dyna-Q agent: {EXPERIENCE.toLocaleString('en')} steps through a maze, taken in your browser a moment ago. The warmer the dot, the more it expects from that place.
        </p>
        <div className="mt-10 flex flex-wrap items-center gap-6 text-sm font-medium">
          <span className="flex items-center gap-2 text-frost/70">
            <ArrowDown size={16} aria-hidden /> Scroll to see where it happened
          </span>
          <Link href="/learn" className="pointer-events-auto text-blush underline decoration-crimson decoration-2 underline-offset-[6px] hover:decoration-flare">
            Skip to the lessons
          </Link>
        </div>
      </>
    ),
  },
  {
    a: 0.9,
    b: 1.75,
    render: (s) => (
      <>
        <h2 className={h2}>But it starts knowing nothing.</h2>
        <p className={body}>
          Dropped in a maze, the agent moves at random. {s ? s.maze.wander.length - 1 : 90} steps later it is still lost.
        </p>
      </>
    ),
  },
  {
    a: 1.55,
    b: 2.45,
    render: () => (
      <>
        <h2 className={h2}>The goal is worth 1.</h2>
        <p className={body}>
          But every step before it discounts that reward: from two steps away it is worth 0.93, from three 0.86. That factor is <Tex math="\gamma" />.
        </p>
      </>
    ),
  },
  {
    a: 2.5,
    b: 3.55,
    render: () => (
      <>
        <h2 className={h2}>Value Iteration asks every square: how good is it to stand here?</h2>
        <p className={body}>It answers from the squares next door: the best one, discounted once.</p>
        <div className="mt-6 text-xl text-frost">
          <Tex math="V(s) \leftarrow \max_a \big[\, r + \gamma\, V(s') \,\big]" />
        </div>
      </>
    ),
  },
  {
    a: 3.4,
    b: 4.95,
    render: (s) => (
      <>
        <h2 className={h2}>Value flows back from the goal, one sweep at a time.</h2>
        <p className={body}>Each tile rises with its value. Scroll back up and the sweeps run backwards.</p>
        <p className="mt-6 font-mono text-sm text-frost/70">
          sweep <span data-counter="sweep" className="text-2xl font-semibold text-frost tabular-nums">0</span> of {s ? s.maze.sweeps.length - 1 : '…'}
        </p>
      </>
    ),
  },
  {
    a: 5.0,
    b: 6.25,
    render: (s) => (
      <>
        <h2 className={h2}>Then the best move is simply uphill.</h2>
        <p className={body}>
          The policy points every square at its highest neighbour. Follow the arrows and you take the shortest way out: {s ? s.maze.path.length - 1 : '…'} steps.
        </p>
      </>
    ),
  },
  {
    a: 6.9,
    b: 7.8,
    render: () => (
      <>
        <h2 className={h2}>Two learners, one cliff.</h2>
        <p className={body}>
          Sutton &amp; Barto&apos;s Example 6.6. Stepping off the edge costs 100 and sends you back to the start. Both agents learn while taking a random step one time in ten.
        </p>
      </>
    ),
  },
  {
    a: 7.6,
    b: 8.5,
    render: (s) => (
      <>
        <Swatch color={C.flare} label={`Q-learning, return ${s?.cliff.q.ret ?? '…'}`} />
        <h2 className={h2}>Q-learning learns the shortest path, right along the edge.</h2>
        <p className={body}>It learns about the greedy policy it will follow later, so its own random steps don&apos;t worry it.</p>
      </>
    ),
  },
  {
    a: 8.3,
    b: 9.25,
    render: (s) => (
      <>
        <Swatch color={C.frost} label={`SARSA, return ${s?.cliff.sarsa.ret ?? '…'}`} />
        <h2 className={h2}>SARSA learns from the moves it really makes.</h2>
        <p className={body}>Random ones included. One slip by the edge costs 100, so it takes the long way, along the far side.</p>
      </>
    ),
  },
  {
    a: 9.8,
    b: 10.7,
    render: () => (
      <>
        <h2 className={h2}>On ice, you go where you meant to only a third of the time.</h2>
        <p className={body}>FrozenLake: every move can slip sideways. A good plan accounts for where you might end up, not just where you aim.</p>
      </>
    ),
  },
  {
    a: 10.5,
    b: 11.75,
    render: () => (
      <>
        <h2 className={h2}>One plan, a hundred agents.</h2>
        <p className={body}>The plan never risks a hole. It would rather run out of its 200 steps.</p>
        <ul className="mt-6 grid max-w-sm grid-cols-2 gap-x-6 gap-y-2 text-sm text-frost/80">
          {(
            [
              ['goal', C.gold, 'reached the goal'],
              ['walking', C.flare, 'still on the ice'],
              ['hole', C.ice, 'fell through'],
              ['stopped', C.steel, 'ran out of steps'],
            ] as const
          ).map(([key, color, label]) => (
            <li key={key} className="flex items-baseline gap-2">
              <span className="h-2 w-2 shrink-0 translate-y-[-1px] rounded-full" style={{ background: css(color) }} />
              <span data-counter={key} className="font-mono text-lg font-semibold text-frost tabular-nums">
                0
              </span>
              {label}
            </li>
          ))}
        </ul>
      </>
    ),
  },
  {
    a: 12.0,
    b: Infinity,
    last: true,
    render: () => (
      <>
        <h2 className={h2}>That was four of <span className="font-sans">{ALGORITHMS.filter((a) => a.kind !== 'mdp' && a.kind !== 'matrix').length}</span> algorithms.</h2>
        <p className={body}>Each one has a page with its update rule, an explanation, and a lab where you change its parameters while it learns.</p>
        <div className="mt-9 flex flex-wrap gap-3">
          <Link
            href="/learn"
            className="flex items-center gap-2 rounded-md bg-crimson px-6 py-3 font-semibold text-frost transition hover:bg-flare"
          >
            Start learning <ArrowRight size={16} aria-hidden />
          </Link>
          <Link href="/lab" className="rounded-md border border-line bg-panel/80 px-6 py-3 font-semibold text-frost transition hover:border-steel">
            Open the lab
          </Link>
        </div>
      </>
    ),
  },
];

/** The stops of the story, for the rail on the right: where each one starts. */
const CHAPTERS = [
  { u: 0, label: 'The mind' },
  { u: 1.3, label: 'The maze' },
  { u: 7.2, label: 'The cliff' },
  { u: 10.1, label: 'The lake' },
  { u: LENGTH, label: 'The lessons' },
];

export default function ScrollStory() {
  const root = useRef<HTMLElement>(null);
  const blocks = useRef<(HTMLDivElement | null)[]>([]);
  const rail = useRef<HTMLElement>(null);
  const scroll = useRef<ScrollState>({ u: 0, reduced: false });
  const [story, setStory] = useState<Story | null>(null);
  const register = useCallback((invalidate: () => void) => {
    scroll.current.invalidate = invalidate;
    return () => {
      scroll.current.invalidate = undefined;
    };
  }, []);

  // ~0.2 s of real training: done after the first paint, so the page shows at once.
  useEffect(() => {
    const id = window.setTimeout(() => setStory(buildStory()), 30);
    return () => window.clearTimeout(id);
  }, []);

  useEffect(() => {
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let frame = 0;
    let last = 0;
    /** Where the page really is, and where the story shows (it glides after the page). */
    let target = 0;
    let shown = -1;

    const measure = () => {
      const el = root.current;
      if (!el) return;
      target = Math.max(0, Math.min(LENGTH, -el.getBoundingClientRect().top / window.innerHeight));
    };

    const render = (u: number, reduced: boolean) => {
      const el = root.current;
      if (!el) return;
      scroll.current.u = u;
      scroll.current.reduced = reduced;

      BEATS.forEach((beat, i) => {
        const node = blocks.current[i];
        if (!node) return;
        const enter = beat.a < 0 ? 1 : smoother(remap(u, beat.a, beat.a + FADE));
        const leave = beat.last ? 0 : smoother(remap(u, beat.b - FADE, beat.b));
        const o = enter * (1 - leave);
        node.style.opacity = String(o);
        node.style.transform = reduced ? '' : `translate3d(0, ${((1 - enter) - leave) * 36}px, 0)`;
        // Only the block on screen can be clicked or reached with the keyboard.
        node.inert = o < 0.5;
      });

      // The rail fills one stretch at a time, and lights the chapter you are in.
      const at = CHAPTERS.findLastIndex((c) => u >= c.u - 0.45);
      rail.current?.querySelectorAll('button').forEach((node, i) => {
        node.setAttribute('aria-current', i === at ? 'step' : 'false');
        const next = CHAPTERS[i + 1];
        if (next) node.style.setProperty('--fill', String(remap(u, CHAPTERS[i].u, next.u)));
      });

      if (story) {
        const sweep = Math.round(sweepAt(u, story));
        const counts = crowdCounts(story, crowdTime(u, story));
        const set = (key: string, value: number) => {
          const node = el.querySelector(`[data-counter="${key}"]`);
          if (node && node.textContent !== String(value)) node.textContent = String(value);
        };
        set('sweep', sweep);
        set('goal', counts.goal);
        set('hole', counts.hole);
        set('walking', u < 10.2 ? 100 : counts.walking);
        set('stopped', counts.stopped);
      }
      scroll.current.invalidate?.();
    };

    // The story follows the page with a little inertia, so a notched wheel
    // or a flick on a trackpad turns into one continuous glide.
    const tick = (now: number) => {
      frame = 0;
      const reduced = motion.matches;
      const dt = last ? Math.min(0.064, (now - last) / 1000) : 1 / 60;
      last = now;
      if (shown < 0 || reduced) shown = target;
      else shown += (target - shown) * (1 - Math.exp(-dt * RESPONSE));
      if (Math.abs(target - shown) < 2e-4) shown = target;
      render(shown, reduced);
      if (shown !== target) frame = requestAnimationFrame(tick);
      else last = 0;
    };
    const schedule = () => {
      measure();
      if (!frame) frame = requestAnimationFrame(tick);
    };

    measure();
    shown = target;
    render(shown, motion.matches);
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule);
    motion.addEventListener('change', schedule);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener('scroll', schedule);
      window.removeEventListener('resize', schedule);
      motion.removeEventListener('change', schedule);
    };
  }, [story]);

  const goTo = (u: number) => {
    const el = root.current;
    if (el) window.scrollTo({ top: el.getBoundingClientRect().top + window.scrollY + u * window.innerHeight, behavior: 'smooth' });
  };

  return (
    <section ref={root} aria-label="How an agent learns, in three worlds" className="relative" style={{ height: `${(LENGTH + 1) * 100}svh` }}>
      <div className="sticky top-0 h-[100svh] overflow-hidden">
        <div className="absolute inset-0">{story && <StoryScene story={story} scroll={scroll} register={register} />}</div>
        {/* Shade behind the text: on the left on wide screens, at the bottom on tall ones. */}
        <div className="pointer-events-none absolute inset-y-0 left-0 hidden w-[62%] bg-gradient-to-r from-ink via-ink/80 to-transparent md:block" />
        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-[62%] bg-gradient-to-t from-ink via-ink/85 to-transparent md:hidden" />

        {BEATS.map((beat, i) => (
          <div
            key={i}
            className="pointer-events-none absolute inset-x-5 bottom-[8svh] md:inset-x-auto md:bottom-auto md:left-[max(1.25rem,calc((100vw-80rem)/2+1.25rem))] md:top-1/2 md:w-[min(38rem,46vw)] md:-translate-y-1/2"
          >
            <div
              ref={(node) => {
                blocks.current[i] = node;
              }}
              className={beat.last ? 'pointer-events-auto' : ''}
              style={{ opacity: beat.a < 0 ? 1 : 0, willChange: 'opacity, transform' }}
            >
              {beat.render(story)}
            </div>
          </div>
        ))}

        <nav ref={rail} aria-label="Chapters" className="rail absolute top-1/2 right-6 hidden -translate-y-1/2 lg:block">
          {CHAPTERS.map((c) => (
            <button key={c.label} type="button" onClick={() => goTo(c.u)}>
              <span>{c.label}</span>
            </button>
          ))}
        </nav>
      </div>
    </section>
  );
}
