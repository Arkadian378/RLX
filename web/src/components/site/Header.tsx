import Link from 'next/link';
import { Code } from 'lucide-react';
import { HeaderProgress, ReviewLink } from '@/components/journey/HeaderProgress';
import Logo from './Logo';
import { SITE } from '@/lib/site';

const NAV = [
  { href: '/learn', label: 'Learn' },
  { href: '/lab', label: 'Lab' },
];

export default function Header() {
  return (
    <header className="sticky top-0 z-40 border-b border-line/60 bg-ink/80 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-7xl items-center gap-5 px-5 sm:gap-8">
        <Link href="/" className="flex items-center gap-3" aria-label="RLX home">
          <Logo className="h-8 w-8" />
          <span className="font-display max-sm:hidden text-lg font-semibold tracking-tight text-frost">RLX</span>
        </Link>
        <nav className="flex items-center gap-4 sm:gap-6">
          {NAV.map((n) => (
            <Link key={n.href} href={n.href} className="text-sm font-medium text-steel transition-colors hover:text-blush">
              {n.label}
            </Link>
          ))}
          <ReviewLink />
        </nav>
        <HeaderProgress />
        <a
          href={SITE.repo}
          target="_blank"
          rel="noreferrer"
          aria-label="Source code on GitHub"
          className="flex items-center gap-2 rounded-md border border-line px-3 py-1.5 text-sm text-steel transition-colors hover:border-flare/60 hover:text-blush"
        >
          <Code size={14} aria-hidden /> <span className="max-sm:hidden">Source</span>
        </a>
      </div>
    </header>
  );
}
