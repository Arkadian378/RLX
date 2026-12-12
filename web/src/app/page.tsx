import Link from 'next/link';
import { ArrowRight, Box, SlidersHorizontal, Users } from 'lucide-react';
import HeroScene from '@/components/landing/HeroScene';
import Tex from '@/components/site/Tex';
import { ALGORITHMS, FAMILIES } from '@/rl/registry';
import { SITE } from '@/lib/site';

const FEATURES = [
  {
    icon: SlidersHorizontal,
    title: 'Change anything, live',
    text: 'Every hyperparameter is a slider that acts on the next update. Lower γ mid-training and watch the agent become short-sighted.',
  },
  {
    icon: Box,
    title: 'See values as terrain',
    text: 'In 3D each state rises with its value, so the information flowing back from the goal is something you can see grow.',
  },
  {
    icon: Users,
    title: 'Put methods side by side',
    text: 'Two agents, one world, one chart. Then send a hundred of each and count who reaches the goal.',
  },
];

export default function Home() {
  const live = ALGORITHMS.length;
  return (
    <>
      {/* ------------------------------------------------------------ hero */}
      <section className="relative isolate h-[calc(100svh-4rem)] min-h-[560px] overflow-hidden">
        <div className="absolute inset-0 -z-10 md:left-[34%]">
          <HeroScene />
        </div>
        <div className="scanlines absolute inset-0 -z-10" />
        <div className="pointer-events-none absolute inset-0 -z-10 bg-gradient-to-r from-ink via-ink/80 to-transparent md:via-ink/40" />
        <div className="mx-auto flex h-full max-w-7xl flex-col justify-center px-5">
          <p className="eyebrow rise text-cyan" style={{ ['--d' as string]: '80ms' }}>
            Reinforcement learning · from the book to your screen
          </p>
          <h1 className="rise mt-5 max-w-2xl text-5xl font-bold leading-[1.05] tracking-tight text-white md:text-7xl" style={{ ['--d' as string]: '160ms' }}>
            Watch an agent <span className="glow-cyan text-cyan">learn</span>.
          </h1>
          <p className="rise mt-6 max-w-xl text-lg leading-relaxed text-slate-300" style={{ ['--d' as string]: '260ms' }}>
            {SITE.description}
          </p>
          <div className="rise mt-9 flex flex-wrap gap-3" style={{ ['--d' as string]: '360ms' }}>
            <Link href="/learn" className="flex items-center gap-2 rounded-md bg-cyan px-5 py-3 font-semibold text-ink shadow-[0_0_24px_rgba(0,240,255,0.5)] transition hover:bg-cyan/90">
              Start learning <ArrowRight size={16} />
            </Link>
            <Link href="/lab" className="flex items-center gap-2 rounded-md border border-line bg-ink/60 px-5 py-3 font-semibold text-white backdrop-blur transition hover:border-cyan/60 hover:text-cyan">
              Open the lab
            </Link>
          </div>
          <p className="rise mt-10 max-w-md font-mono text-xs leading-relaxed text-mist" style={{ ['--d' as string]: '460ms' }}>
            Behind this text: Value Iteration solving a maze right now, in your browser. Each tile rises with
            <Tex math="\;V(s)" />, then an agent follows the policy it found.
          </p>
        </div>
      </section>

      {/* ------------------------------------------------------------ features */}
      <section className="mx-auto max-w-7xl px-5 py-24">
        <div className="grid gap-5 md:grid-cols-3">
          {FEATURES.map(({ icon: Icon, title, text }) => (
            <div key={title} className="panel p-6">
              <Icon className="text-cyan" size={22} aria-hidden />
              <h2 className="mt-4 text-lg font-semibold text-white">{title}</h2>
              <p className="mt-2 text-sm leading-relaxed text-mist">{text}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ------------------------------------------------------------ path */}
      <section className="mx-auto max-w-7xl px-5 pb-28">
        <p className="eyebrow text-magenta">The path</p>
        <h2 className="mt-3 text-3xl font-bold text-white md:text-4xl">From slot machines to many agents.</h2>
        <p className="mt-4 max-w-2xl text-mist">
          The order of Sutton &amp; Barto&apos;s <em>Reinforcement Learning: An Introduction</em>, one card per algorithm. {live} are live today; deep and
          multi-agent RL come next.
        </p>
        <ol className="mt-12 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {FAMILIES.map((f, i) => {
            const algos = ALGORITHMS.filter((a) => a.family === f.id);
            return (
              <li key={f.id} className={`panel p-5 ${f.soon ? 'opacity-55' : ''}`}>
                <span className="font-mono text-xs text-mist">{String(i + 1).padStart(2, '0')}</span>
                <h3 className="mt-2 font-semibold text-white">{f.label}</h3>
                <p className="mt-1 font-mono text-[11px] text-mist">{f.chapter}</p>
                {f.soon ? (
                  <p className="eyebrow mt-4 text-violet">coming soon</p>
                ) : (
                  <ul className="mt-4 space-y-1.5">
                    {algos.map((a) => (
                      <li key={a.id}>
                        <Link href={`/learn/${a.id}`} className="text-sm text-cyan/90 hover:text-cyan">
                          {a.name} →
                        </Link>
                      </li>
                    ))}
                  </ul>
                )}
              </li>
            );
          })}
        </ol>
      </section>
    </>
  );
}
