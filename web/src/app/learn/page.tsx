import type { Metadata } from 'next';
import Link from 'next/link';
import { ChapterMark, JourneyPanel, LessonMarks } from '@/components/journey/Journey';
import Tex from '@/components/site/Tex';
import { SITE, preview } from '@/lib/site';
import { FAMILIES, LESSONS } from '@/rl/registry';

const DESCRIPTION = 'From bandits to multi-agent RL, in the order of Sutton & Barto, with a live lab for every algorithm built so far.';
export const metadata: Metadata = { title: 'Learn', description: DESCRIPTION, ...preview('Learn · RLX', DESCRIPTION) };

export default function LearnPage() {
  return (
    <div className="mx-auto max-w-7xl px-5 py-16">
      <h1 className="font-display tracking-[-0.02em] max-w-[18ch] text-4xl font-semibold text-frost md:text-5xl">A journey through reinforcement learning</h1>
      <p className="mt-5 max-w-2xl text-lg text-steel">
        From a row of slot machines to teams of agents, explained by {SITE.author}. In every lesson you read, then train the agent yourself to do its mission, then answer a few questions. Follow it in order, or jump to what you need.
      </p>
      <div className="mt-10">
        <JourneyPanel />
      </div>

      <ol className="relative mt-16 space-y-14 border-l border-line pl-8 md:pl-12">
        {FAMILIES.map((f) => {
          const algos = LESSONS.filter((a) => a.family === f.id);
          return (
            <li key={f.id} className="relative">
              <span className="absolute -top-1.5 -left-[55px] md:-left-[71px]">
                <ChapterMark family={f.id} />
              </span>
              <h2 className={`font-display text-2xl font-semibold tracking-[-0.015em] ${f.soon ? 'text-steel' : 'text-frost'}`}>{f.label}</h2>
              <p className="mt-1 text-sm text-steel">
                {f.chapter}
                {f.soon && '. Labs coming soon.'}
              </p>
              <div className="mt-5 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
                {algos.map((a) => (
                  <Link key={a.id} href={`/learn/${a.id}`} className="panel group flex flex-col p-5 transition hover:border-flare/60 hover:bg-raised">
                    <div className="flex items-baseline justify-between gap-3">
                      <h3 className="text-lg font-semibold text-frost group-hover:text-blush">{a.name}</h3>
                      <span className="shrink-0 text-xs text-steel">{a.reference}</span>
                    </div>
                    <p className="mt-2 text-sm leading-relaxed text-steel">{a.summary}</p>
                    <div className="mt-4 mb-4 overflow-x-auto text-[13px] text-frost/80">
                      <Tex math={a.rule} />
                    </div>
                    <div className="mt-auto border-t border-line pt-3">
                      <LessonMarks lesson={a.id} />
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
