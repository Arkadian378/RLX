import type { Metadata } from 'next';
import Link from 'next/link';
import Tex from '@/components/site/Tex';
import { FAMILIES, LESSONS } from '@/rl/registry';

export const metadata: Metadata = {
  title: 'Learn',
  description: 'From bandits to multi-agent RL, in the order of Sutton & Barto, with a live lab for every algorithm built so far.',
};

export default function LearnPage() {
  return (
    <div className="mx-auto max-w-7xl px-5 py-16">
      <h1 className="font-display tracking-[-0.02em] max-w-[18ch] text-4xl font-semibold text-frost md:text-5xl">The path through reinforcement learning</h1>
      <p className="mt-5 max-w-2xl text-lg text-steel">
        Follow it in order or jump to what you need. Each card has the update rule, an explanation, and a lab where the algorithm runs while you read. The deep and multi-agent labs are still to come.
      </p>

      <ol className="relative mt-16 space-y-14 border-l border-line pl-8 md:pl-12">
        {FAMILIES.map((f, i) => {
          const algos = LESSONS.filter((a) => a.family === f.id);
          return (
            <li key={f.id} className="relative">
              <span
                className={`absolute top-0 -left-[49px] grid h-8 w-8 place-items-center rounded-full text-sm font-semibold md:-left-[65px] ${
                  f.soon ? 'border border-line bg-ink text-steel' : 'bg-crimson text-frost'
                }`}
              >
                {i + 1}
              </span>
              <h2 className={`font-display text-2xl font-semibold tracking-[-0.015em] ${f.soon ? 'text-steel' : 'text-frost'}`}>{f.label}</h2>
              <p className="mt-1 text-sm text-steel">
                {f.chapter}
                {f.soon && '. Labs coming soon.'}
              </p>
              <div className="mt-5 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
                {algos.map((a) => (
                  <Link key={a.id} href={`/learn/${a.id}`} className="panel group block p-5 transition hover:border-flare/60 hover:bg-raised">
                    <div className="flex items-baseline justify-between gap-3">
                      <h3 className="text-lg font-semibold text-frost group-hover:text-blush">{a.name}</h3>
                      <span className="shrink-0 text-xs text-steel">{a.reference}</span>
                    </div>
                    <p className="mt-2 text-sm leading-relaxed text-steel">{a.summary}</p>
                    <div className="mt-4 overflow-x-auto text-[13px] text-frost/80">
                      <Tex math={a.rule} />
                    </div>
                  </Link>
                ))}
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
