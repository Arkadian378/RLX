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
      <Link href="/learn" className="eyebrow flex items-center gap-2 text-mist hover:text-rose">
        <ArrowLeft size={13} /> {family?.label}
      </Link>

      <header className="mt-8 grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:items-end">
        <div>
          <p className="font-mono text-xs text-cyan">{info.reference}</p>
          <h1 className="font-display tracking-[-0.02em] mt-2 text-4xl font-bold text-crimson md:text-6xl">{info.name}</h1>
          <p className="mt-5 max-w-xl text-lg text-bone/80">{info.summary}</p>
        </div>
        <div className="panel overflow-x-auto px-6 py-5 text-lg text-white">
          <p className="eyebrow mb-3 text-mist">The update</p>
          <Tex math={info.rule} display />
        </div>
      </header>

      <section className="mt-14 grid gap-10 lg:grid-cols-[minmax(0,1fr)_260px]">
        <div>
          {text ? (
            <Markdown source={text} />
          ) : (
            <div className="panel flex items-start gap-4 border-dashed p-6">
              <PenLine className="mt-0.5 shrink-0 text-cyan" size={18} aria-hidden />
              <div>
                <p className="font-semibold text-white">The explanation is being written.</p>
                <p className="mt-1 text-sm text-mist">Meanwhile the lab below is fully working: train the agent, move the sliders, and point at a cell to read what it believes.</p>
              </div>
            </div>
          )}
        </div>
        <aside className="space-y-3 font-mono text-xs">
          <p className="eyebrow text-mist">Read the code</p>
          <a href={sourceUrl(py)} target="_blank" rel="noreferrer" className="panel flex items-center gap-2 p-3 text-bone/80 hover:border-crimson/50 hover:text-rose">
            <FileCode2 size={14} /> Python reference
          </a>
          <a href={sourceUrl(ts)} target="_blank" rel="noreferrer" className="panel flex items-center gap-2 p-3 text-bone/80 hover:border-crimson/50 hover:text-rose">
            <FileCode2 size={14} /> TypeScript, running on this page
          </a>
        </aside>
      </section>

      <section className="mt-16">
        <p className="eyebrow text-violet">Lab</p>
        <h2 className="mt-2 mb-6 text-2xl font-semibold text-crimson">Try it</h2>
        {info.kind === 'bandit' ? <BanditLab /> : <Lab algorithm={info.id} />}
      </section>

      <nav className="mt-20 grid gap-4 border-t border-line pt-8 sm:grid-cols-2">
        {prev ? (
          <Link href={`/learn/${prev.id}`} className="group">
            <span className="eyebrow text-mist">Previous</span>
            <span className="mt-1 flex items-center gap-2 text-lg text-white group-hover:text-rose">
              <ArrowLeft size={16} /> {prev.name}
            </span>
          </Link>
        ) : (
          <span />
        )}
        {next && (
          <Link href={`/learn/${next.id}`} className="group text-right">
            <span className="eyebrow text-mist">Next</span>
            <span className="mt-1 flex items-center justify-end gap-2 text-lg text-white group-hover:text-rose">
              {next.name} <ArrowRight size={16} />
            </span>
          </Link>
        )}
      </nav>
    </article>
  );
}
