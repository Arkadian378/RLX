'use client';

import { useEffect, useState } from 'react';
import { Check, Link2 } from 'lucide-react';

/** Copies a link to the experiment on screen, and puts it in the address bar. */
export default function ShareButton({ link }: { link: () => string }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const t = setTimeout(() => setCopied(false), 1800);
    return () => clearTimeout(t);
  }, [copied]);
  return (
    <button
      type="button"
      title="Copy a link to this exact experiment: world, agents, parameters and seed"
      onClick={async () => {
        // replaceState does not fire hashchange: the lab keeps running as it is.
        window.history.replaceState(window.history.state, '', `#${link()}`);
        try {
          await navigator.clipboard.writeText(window.location.href);
          setCopied(true);
        } catch {
          // No permission to write to the clipboard: the link is in the address bar.
        }
      }}
      className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs transition ${copied ? 'border-gold/60 text-gold' : 'border-line text-frost hover:border-flare/60 hover:text-blush'}`}
    >
      {copied ? <Check size={13} /> : <Link2 size={13} />}
      <span aria-live="polite">{copied ? 'Link copied' : 'Share'}</span>
    </button>
  );
}
