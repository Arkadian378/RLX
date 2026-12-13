import Link from 'next/link';
import ScrollStory from '@/components/landing/ScrollStory';
import { ALGORITHMS, FAMILIES } from '@/rl/registry';

export default function Home() {
  return (
    <>
      <ScrollStory />

      {/* The lessons, in the order of the book. */}
      <section className="mx-auto max-w-7xl px-5 pt-16 pb-32">
        <h2 className="font-display text-[clamp(2rem,4vw,3.4rem)] font-bold leading-[1.05] tracking-[-0.025em] text-crimson">
          From slot machines to many agents.
        </h2>
        <p className="mt-5 max-w-[60ch] text-lg text-bone/75">
          The lessons follow Sutton &amp; Barto&apos;s <em>Reinforcement Learning: An Introduction</em>, one page per algorithm. Deep and multi-agent RL come next.
        </p>
        <ol className="mt-14 grid gap-px overflow-hidden rounded-2xl border border-line bg-line sm:grid-cols-2 lg:grid-cols-4">
          {FAMILIES.map((f, i) => {
            const algos = ALGORITHMS.filter((a) => a.family === f.id);
            return (
              <li key={f.id} className="bg-ink p-6">
                <p className="font-mono text-xs text-mist">{f.chapter}</p>
                <h3 className={`mt-2 font-display text-xl font-semibold ${f.soon ? 'text-mist' : 'text-crimson'}`}>
                  <span className="mr-2 font-mono text-sm text-crimson">{i + 1}</span>
                  {f.label}
                </h3>
                {f.soon ? (
                  <p className="mt-4 text-sm text-cyan">Coming soon</p>
                ) : (
                  <ul className="mt-4 space-y-1.5">
                    {algos.map((a) => (
                      <li key={a.id}>
                        <Link href={`/learn/${a.id}`} className="text-sm text-bone/85 underline-offset-4 hover:text-rose hover:underline">
                          {a.name}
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
