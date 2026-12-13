import Link from 'next/link';
import { SITE } from '@/lib/site';

export default function Footer() {
  return (
    <footer className="border-t border-line/70">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-8 gap-y-3 px-5 py-8 font-mono text-xs text-mist">
        <span>
          <span className="text-white">RLX</span> · {SITE.tagline}
        </span>
        <span>Every run on this site is computed live in your browser. Nothing is pre-recorded.</span>
        <span className="ml-auto flex gap-5">
          <Link href="/learn" className="hover:text-rose">Learn</Link>
          <Link href="/lab" className="hover:text-rose">Lab</Link>
          <a href={SITE.repo} target="_blank" rel="noreferrer" className="hover:text-rose">GitHub</a>
        </span>
      </div>
    </footer>
  );
}
