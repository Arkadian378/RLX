/** Small signs of progress: gold is what is done. */
import { Check } from 'lucide-react';

/** How much of something is done, as a ring. */
export function Ring({ value, size = 18, stroke = 2.5 }: { value: number; size?: number; stroke?: number }) {
  const r = (size - stroke) / 2;
  const around = 2 * Math.PI * r;
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden className="-rotate-90">
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" strokeWidth={stroke} className="stroke-line" />
      {value > 0 && (
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={`${value * around} ${around}`}
          className={`transition-[stroke-dasharray] duration-700 ${value >= 1 ? 'stroke-gold' : 'stroke-flare'}`}
        />
      )}
    </svg>
  );
}

/** How much of something is done, as a line. */
export function Bar({ value, label }: { value: number; label: string }) {
  return (
    <div role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(100 * value)} className="h-1.5 overflow-hidden rounded-full bg-line">
      <div className={`h-full rounded-full transition-[width] duration-700 ${value >= 1 ? 'bg-gold' : 'bg-gradient-to-r from-crimson to-flare'}`} style={{ width: `${100 * value}%` }} />
    </div>
  );
}

/** Something to do, done or not. */
export function Done({ done, children }: { done: boolean; children: React.ReactNode }) {
  return (
    <span className={`flex items-center gap-1.5 ${done ? 'text-gold' : 'text-steel'}`}>
      <span className={`grid h-4 w-4 shrink-0 place-items-center rounded-full border ${done ? 'border-gold bg-gold text-ink' : 'border-steel/60'}`}>{done && <Check size={11} strokeWidth={3} />}</span>
      {children}
      <span className="sr-only">{done ? ', done' : ', to do'}</span>
    </span>
  );
}
