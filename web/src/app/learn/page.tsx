import type { Metadata } from 'next';
import Link from 'next/link';
import Tex from '@/components/site/Tex';
import { ALGORITHMS, FAMILIES } from '@/rl/registry';

export const metadata: Metadata = {
  title: 'Learn',
  description: 'Every algorithm, in the order of Sutton & Barto, each with its own live lab.',
};

export default function LearnPage() {
  return (
    <div className="mx-auto max-w-7xl px-5 py-16">
      <p className="eyebrow text-violet">Learn</p>
      <h1 className="font-display tracking-[-0.02em] mt-3 text-4xl font-bold text-crimson md:text-5xl">The path through reinforcement learning</h1>
      <p className="mt-5 max-w-2xl text-lg text-mist">
        Follow it in order or jump to what you need. Each card has the update rule, an explanation, and a lab where the algorithm runs while you read.
      </p>

      <ol className="relative mt-16 space-y-14 border-l border-line pl-8 md:pl-12">
        {FAMILIES.map((f, i) => {
          const algos = ALGORITHMS.filter((a) => a.family === f.id);
          return (
            <li key={f.id} className="relative">
              <span
                className={`absolute top-1 -left-[41px] grid h-5 w-5 place-items-center rounded-full border md:-left-[57px] ${
                  f.soon ? 'border-line bg-ink' : 'border-crimson bg-ink shadow-[0_0_12px_rgba(220,20,60,0.6)]'
                }`}
              >
                <span className={`h-1.5 w-1.5 rounded-full ${f.soon ? 'bg-line' : 'bg-crimson'}`} />
              </span>
              <p className="font-mono text-xs text-mist">
                {String(i + 1).padStart(2, '0')} · {f.chapter}
              </p>
              <h2 className={`mt-1 text-2xl font-semibold ${f.soon ? 'text-mist' : 'text-crimson'}`}>{f.label}</h2>
              {f.soon ? (
                <p className="eyebrow mt-3 text-cyan">coming soon</p>
              ) : (
                <div className="mt-5 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
                  {algos.map((a) => (
                    <Link key={a.id} href={`/learn/${a.id}`} className="panel group block p-5 transition hover:border-crimson/50">
                      <div className="flex items-baseline justify-between gap-3">
                        <h3 className="font-semibold text-crimson group-hover:text-rose">{a.name}</h3>
                        <span className="font-mono text-[11px] text-mist">{a.reference}</span>
                      </div>
                      <p className="mt-2 text-sm leading-relaxed text-mist">{a.summary}</p>
                      <div className="mt-4 overflow-x-auto text-[13px] text-bone/80">
                        <Tex math={a.rule} />
                      </div>
                    </Link>
                  ))}
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
