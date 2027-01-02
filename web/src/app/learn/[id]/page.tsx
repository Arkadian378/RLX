import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound } from 'next/navigation';
import { ArrowLeft, ArrowRight, FileCode2, PenLine } from 'lucide-react';
import LessonQuiz from '@/components/journey/LessonQuiz';
import LessonSteps from '@/components/journey/LessonSteps';
import ReadingPlace from '@/components/journey/ReadingPlace';
import LessonLab from '@/components/lab/LessonLab';
import LiveFigure from '@/components/lab/LiveFigure';
import FitTex from '@/components/site/FitTex';
import Markdown from '@/components/site/Markdown';
import Tex from '@/components/site/Tex';
import { explanation, listings, quizOf } from '@/lib/content';
import { paperUrl } from '@/lib/papers';
import { SITE, preview, sourceUrl } from '@/lib/site';
import { ALGORITHMS, FAMILIES, LESSONS } from '@/rl/registry';

/** Where each algorithm lives in the repository: Python (null when there is only the TypeScript), then TypeScript. Upcoming ones have no code yet. */
const SOURCES: Record<string, [string | null, string]> = {
  bandits: ['python/rlx/algorithms/bandits/bandits.py', 'web/src/rl/algorithms/bandits.ts'],
  mdp: [null, 'web/src/rl/grid.ts'],
  policy_evaluation: ['python/rlx/algorithms/dp/policy_iteration.py', 'web/src/rl/algorithms/dp.ts'],
  policy_iteration: ['python/rlx/algorithms/dp/policy_iteration.py', 'web/src/rl/algorithms/dp.ts'],
  value_iteration: ['python/rlx/algorithms/dp/value_iteration.py', 'web/src/rl/algorithms/dp.ts'],
  mc_control: ['python/rlx/algorithms/mc/mc_control.py', 'web/src/rl/algorithms/mc.ts'],
  off_policy_mc: [null, 'web/src/rl/algorithms/off_policy.ts'],
  sarsa: ['python/rlx/algorithms/td/td_control.py', 'web/src/rl/algorithms/td.ts'],
  q_learning: ['python/rlx/algorithms/td/td_control.py', 'web/src/rl/algorithms/td.ts'],
  expected_sarsa: ['python/rlx/algorithms/td/td_control.py', 'web/src/rl/algorithms/td.ts'],
  td_prediction: [null, 'web/src/rl/algorithms/prediction.ts'],
  double_q_learning: [null, 'web/src/rl/algorithms/td.ts'],
  n_step_sarsa: ['python/rlx/algorithms/td/n_step.py', 'web/src/rl/algorithms/nstep.ts'],
  dyna_q: ['python/rlx/algorithms/planning/dyna_q.py', 'web/src/rl/algorithms/dyna.ts'],
  dyna_q_plus: [null, 'web/src/rl/algorithms/dyna.ts'],
  prioritized_sweeping: [null, 'web/src/rl/algorithms/sweeping.ts'],
  mcts: [null, 'web/src/rl/algorithms/mcts.ts'],
  semi_gradient_sarsa: [null, 'web/src/rl/algorithms/semi_gradient.ts'],
  deadly_triad: [null, 'web/src/rl/algorithms/triad.ts'],
  sarsa_lambda: [null, 'web/src/rl/algorithms/traces.ts'],
  q_lambda: [null, 'web/src/rl/algorithms/traces.ts'],
  dqn: [null, 'web/src/rl/algorithms/dqn.ts'],
  double_dqn: [null, 'web/src/rl/algorithms/dqn.ts'],
  reinforce: [null, 'web/src/rl/algorithms/reinforce.ts'],
  a2c: [null, 'web/src/rl/algorithms/a2c.ts'],
  ppo: [null, 'web/src/rl/algorithms/ppo.ts'],
  gaussian_ppo: [null, 'web/src/rl/algorithms/gaussian_ppo.ts'],
  sac: [null, 'web/src/rl/algorithms/sac.ts'],
  independent_learners: [null, 'web/src/rl/algorithms/iql.ts'],
  centralised_critics: [null, 'web/src/rl/algorithms/mappo.ts'],
  value_decomposition: [null, 'web/src/rl/algorithms/vdn.ts'],
  qmix: [null, 'web/src/rl/algorithms/qmix.ts'],
  vdn_vs_qmix: [null, 'web/src/rl/matrix.ts'],
  self_play: [null, 'web/src/rl/algorithms/self_play.ts'],
  muzero: [null, 'web/src/rl/algorithms/muzero.ts'],
};

/** The zero of the display font has a slash and reads like a theta: digits are set in the text font. */
function Title({ name }: { name: string }) {
  return name.split(/(\d)/).map((part, i) => (/\d/.test(part) ? <span key={i} className="font-sans">{part}</span> : part));
}

export function generateStaticParams() {
  return LESSONS.map((a) => ({ id: a.id }));
}

export async function generateMetadata({ params }: PageProps<'/learn/[id]'>): Promise<Metadata> {
  const { id } = await params;
  const info = LESSONS.find((a) => a.id === id);
  return info ? { title: info.name, description: info.summary, ...preview(info.name, info.summary, id) } : {};
}

export default async function AlgorithmPage({ params }: PageProps<'/learn/[id]'>) {
  const { id } = await params;
  const info = LESSONS.find((a) => a.id === id);
  if (!info) notFound();
  /** The algorithm behind the lab; missing while the lesson is upcoming. */
  const algorithm = ALGORITHMS.find((a) => a.id === id);
  const family = FAMILIES.find((f) => f.id === info.family);
  const [written, questions, code] = await Promise.all([explanation(id), quizOf(id), listings([id])]);
  const i = LESSONS.indexOf(info);
  const prev = LESSONS[i - 1];
  const next = LESSONS[i + 1];
  const sources = SOURCES[id];

  return (
    <article>
      <ReadingPlace />
      <LessonSteps lesson={id} quiz={questions.length > 0} />
      <div className="mx-auto max-w-7xl px-5 py-12">
      <Link href="/learn" className="eyebrow flex items-center gap-2 text-steel hover:text-blush">
        <ArrowLeft size={13} /> {family?.label}
      </Link>

      <header className="mt-8 grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:items-end">
        <div>
          <h1 className="font-display tracking-[-0.02em] text-4xl font-semibold text-frost md:text-6xl"><Title name={info.name} /></h1>
          <p className="mt-5 max-w-xl text-lg text-frost/80">{info.summary}</p>
        </div>
        <div className="panel min-w-0 px-4 py-5 sm:px-6 text-lg text-frost">
          <p className="eyebrow mb-3 text-steel">
            The update,{' '}
            <a href={paperUrl(info.reference)} target="_blank" rel="noreferrer" className="underline decoration-line underline-offset-4 hover:text-blush">
              {info.reference}
            </a>
          </p>
          <FitTex>
            <Tex math={info.rule} display />
          </FitTex>
        </div>
      </header>

      <section id="read" className={`mt-14 grid scroll-mt-32 gap-10 ${sources ? 'lg:grid-cols-[minmax(0,1fr)_260px]' : ''}`}>
        <div className="min-w-0">
          {written ? (
            <>
              <p className="mb-6 text-sm text-steel">
                {written.draft ? 'A short draft, to hold the place. The full explanation is by ' : 'Explained by '}
                <span className="text-frost">{SITE.author}</span>
                {written.draft && ', and is on its way.'}
              </p>
              <Markdown source={written.text} live={(live) => <LiveFigure lesson={id} live={live} />} />
            </>
          ) : (
            <div className="panel flex items-start gap-4 border-dashed p-6">
              <PenLine className="mt-0.5 shrink-0 text-blush" size={18} aria-hidden />
              <div>
                <p className="font-semibold text-frost">{SITE.author} is writing this explanation.</p>
                <p className="mt-1 text-sm text-steel">
                  {algorithm
                    ? 'Meanwhile the lab and the quiz below are fully working: train the agent, do its mission, then see what you got.'
                    : 'The box above already has its update rule.'}
                </p>
              </div>
            </div>
          )}
        </div>
        {sources && (
          <aside className="space-y-3 text-sm">
            <p className="eyebrow text-steel">Read the code</p>
            {sources[0] && (
              <a href={sourceUrl(sources[0])} target="_blank" rel="noreferrer" className="panel flex items-center gap-2 p-3 text-frost/80 hover:border-flare/60 hover:text-blush">
                <FileCode2 size={14} /> Python reference
              </a>
            )}
            <a href={sourceUrl(sources[1])} target="_blank" rel="noreferrer" className="panel flex items-center gap-2 p-3 text-frost/80 hover:border-flare/60 hover:text-blush">
              <FileCode2 size={14} /> TypeScript, running on this page
            </a>
          </aside>
        )}
      </section>

      <section id="train" className="mt-16 scroll-mt-32">
        <h2 className="mb-6 font-display text-3xl font-semibold tracking-[-0.02em] text-frost">Try it</h2>
        {!algorithm ? (
          <div className="panel p-6">
            <p className="font-semibold text-frost">The lab for {info.name} is not built yet.</p>
            <p className="mt-1 text-sm text-steel">
              Meanwhile, train the tabular methods in the{' '}
              <Link href="/lab" className="text-blush underline underline-offset-4">
                lab
              </Link>
              .
            </p>
          </div>
        ) : (
          <LessonLab algorithm={algorithm.id} listings={code} />
        )}
      </section>

      {questions.length > 0 && (
        <section id="quiz" className="mx-auto mt-20 max-w-3xl scroll-mt-32">
          <h2 className="mb-6 font-display text-3xl font-semibold tracking-[-0.02em] text-frost">What did you get?</h2>
          <LessonQuiz lesson={id} questions={questions} />
        </section>
      )}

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
      </div>
    </article>
  );
}
