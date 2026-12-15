import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound } from 'next/navigation';
import { ArrowLeft, ArrowRight, FileCode2, PenLine } from 'lucide-react';
import BanditLab from '@/components/lab/BanditLab';
import Lab from '@/components/lab/Lab';
import Markdown from '@/components/site/Markdown';
import Tex from '@/components/site/Tex';
import { explanation } from '@/lib/content';
import { sourceUrl } from '@/lib/site';
import { ALGORITHMS, FAMILIES, getAlgorithm } from '@/rl/registry';

/** Where each algorithm lives in the repository, in both implementations. */
const SOURCES: Record<string, [string, string]> = {
  bandits: ['python/rlx/algorithms/bandits/bandits.py', 'web/src/rl/algorithms/bandits.ts'],
  policy_evaluation: ['python/rlx/algorithms/dp/policy_iteration.py', 'web/src/rl/algorithms/dp.ts'],
  policy_iteration: ['python/rlx/algorithms/dp/policy_iteration.py', 'web/src/rl/algorithms/dp.ts'],
  value_iteration: ['python/rlx/algorithms/dp/value_iteration.py', 'web/src/rl/algorithms/dp.ts'],
  mc_control: ['python/rlx/algorithms/mc/mc_control.py', 'web/src/rl/algorithms/mc.ts'],
  sarsa: ['python/rlx/algorithms/td/td_control.py', 'web/src/rl/algorithms/td.ts'],
  q_learning: ['python/rlx/algorithms/td/td_control.py', 'web/src/rl/algorithms/td.ts'],
  expected_sarsa: ['python/rlx/algorithms/td/td_control.py', 'web/src/rl/algorithms/td.ts'],
  n_step_sarsa: ['python/rlx/algorithms/td/n_step.py', 'web/src/rl/algorithms/nstep.ts'],
  dyna_q: ['python/rlx/algorithms/planning/dyna_q.py', 'web/src/rl/algorithms/dyna.ts'],
};

export function generateStaticParams() {
  return ALGORITHMS.map((a) => ({ id: a.id }));
}

export async function generateMetadata({ params }: PageProps<'/learn/[id]'>): Promise<Metadata> {
  const { id } = await params;
  const info = getAlgorithm(id);
  return info ? { title: info.name, description: info.summary } : {};
}

export default async function AlgorithmPage({ params }: PageProps<'/learn/[id]'>) {
  const { id } = await params;
  const info = ALGORITHMS.find((a) => a.id === id);
  if (!info) notFound();
  const family = FAMILIES.find((f) => f.id === info.family);
  const text = await explanation(id);
  const i = ALGORITHMS.indexOf(info);
  const prev = ALGORITHMS[i - 1];
  const next = ALGORITHMS[i + 1];
  const [py, ts] = SOURCES[id];

  return (
    <article className="mx-auto max-w-7xl px-5 py-14">
      <Link href="/learn" className="eyebrow flex items-center gap-2 text-steel hover:text-blush">
        <ArrowLeft size={13} /> {family?.label}
      </Link>

      <header className="mt-8 grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:items-end">
        <div>
          <h1 className="font-display tracking-[-0.02em] text-4xl font-semibold text-frost md:text-6xl">{info.name}</h1>
          <p className="mt-5 max-w-xl text-lg text-frost/80">{info.summary}</p>
        </div>
        <div className="panel overflow-x-auto px-6 py-5 text-lg text-frost">
          <p className="eyebrow mb-3 text-steel">The update, {info.reference}</p>
          <Tex math={info.rule} display />
        </div>
      </header>

      <section className="mt-14 grid gap-10 lg:grid-cols-[minmax(0,1fr)_260px]">
        <div>
          {text ? (
            <Markdown source={text} />
          ) : (
            <div className="panel flex items-start gap-4 border-dashed p-6">
              <PenLine className="mt-0.5 shrink-0 text-blush" size={18} aria-hidden />
              <div>
                <p className="font-semibold text-frost">The explanation is being written.</p>
                <p className="mt-1 text-sm text-steel">Meanwhile the lab below is fully working: train the agent, move the sliders, and point at a cell to read what it believes.</p>
              </div>
            </div>
          )}
        </div>
        <aside className="space-y-3 text-sm">
          <p className="eyebrow text-steel">Read the code</p>
          <a href={sourceUrl(py)} target="_blank" rel="noreferrer" className="panel flex items-center gap-2 p-3 text-frost/80 hover:border-flare/60 hover:text-blush">
            <FileCode2 size={14} /> Python reference
          </a>
          <a href={sourceUrl(ts)} target="_blank" rel="noreferrer" className="panel flex items-center gap-2 p-3 text-frost/80 hover:border-flare/60 hover:text-blush">
            <FileCode2 size={14} /> TypeScript, running on this page
          </a>
        </aside>
      </section>

      <section className="mt-16">
        <h2 className="mb-6 font-display text-3xl font-semibold tracking-[-0.02em] text-frost">Try it</h2>
        {info.kind === 'bandit' ? <BanditLab /> : <Lab algorithm={info.id} />}
      </section>

      <nav className="mt-20 grid gap-4 border-t border-line pt-8 sm:grid-cols-2">
        {prev ? (
          <Link href={`/learn/${prev.id}`} className="group">
            <span className="eyebrow text-steel">Previous</span>
            <span className="mt-1 flex items-center gap-2 text-lg text-frost group-hover:text-blush">
              <ArrowLeft size={16} /> {prev.name}
            </span>
          </Link>
        ) : (
          <span />
        )}
        {next && (
          <Link href={`/learn/${next.id}`} className="group text-right">
            <span className="eyebrow text-steel">Next</span>
            <span className="mt-1 flex items-center justify-end gap-2 text-lg text-frost group-hover:text-blush">
              {next.name} <ArrowRight size={16} />
            </span>
          </Link>
        )}
      </nav>
    </article>
  );
}
