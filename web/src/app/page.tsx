import Link from 'next/link';
import { GoOn } from '@/components/journey/Journey';
import CourseMap from '@/components/site/CourseMap';
import ScrollStory from '@/components/landing/ScrollStory';
import { FAMILIES, LESSONS } from '@/rl/registry';

export default function Home() {
  return (
    <>
      <ScrollStory />

      {/* The lessons, in the order of the book. */}
      <section className="mx-auto max-w-7xl px-5 pt-16 pb-32">
        <h2 className="font-display text-[clamp(2rem,4vw,3.4rem)] font-semibold leading-[1.05] tracking-[-0.03em] text-frost">
          From slot machines to many agents.
        </h2>
        <p className="mt-5 max-w-[56ch] text-lg text-steel">
          The lessons follow Sutton &amp; Barto&apos;s <em>Reinforcement Learning: An Introduction</em>, one page per algorithm. Deep and multi-agent RL follow, from the papers that introduced each method. In every one you read, train the agent to do a mission, and answer a few questions.
        </p>
        <div className="mt-8">
          <GoOn big />
        </div>
        <div className="mt-6 hidden lg:block">
          <CourseMap />
        </div>
        <ol className="mt-12 grid gap-x-8 gap-y-10 sm:grid-cols-2 lg:hidden">
          {FAMILIES.map((f, i) => {
            const algos = LESSONS.filter((a) => a.family === f.id);
            return (
              <li key={f.id}>
                <h3 className={`flex items-center gap-3 text-lg font-semibold ${f.soon ? 'text-steel' : 'text-frost'}`}>
                  <span className={`grid h-7 w-7 shrink-0 place-items-center rounded-full text-sm ${f.soon ? 'border border-line' : 'bg-crimson'}`}>{i + 1}</span>
                  {f.label}
                </h3>
                <ul className="mt-3 space-y-2 pl-10">
                  {algos.map((a) => (
                    <li key={a.id}>
                      <Link href={`/learn/${a.id}`} className="text-blush underline-offset-4 hover:underline">
                        {a.name}
                      </Link>
                    </li>
                  ))}
                </ul>
              </li>
            );
          })}
        </ol>
      </section>
    </>
  );
}
