'use client';

/** The controls every lab is made of: panels, buttons, chips, switches. */

export function NumberField({ label, value, onChange, min, max, step = 1 }: { label: string; value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number }) {
  return (
    <label className="space-y-1">
      <span className="block text-steel">{label}</span>
      <input
        type="number"
        className="w-full rounded border border-line bg-raised px-2 py-1 text-frost"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => {
          const v = Number(e.target.value);
          if (Number.isFinite(v) && e.target.value !== '') onChange(Math.min(max ?? Infinity, Math.max(min ?? -Infinity, v)));
        }}
      />
    </label>
  );
}

export function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="panel space-y-3 p-4">
      <h3 className="eyebrow text-frost">{title}</h3>
      {children}
    </div>
  );
}

export function Btn({
  children,
  onClick,
  disabled,
  primary,
  active,
  icon,
  title,
  className = '',
}: {
  children: React.ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  primary?: boolean;
  active?: boolean;
  icon?: React.ReactNode;
  title?: string;
  className?: string;
}) {
  const look = primary
    ? 'border-crimson bg-crimson text-frost hover:border-flare hover:bg-flare'
    : active
      ? 'border-flare/70 bg-crimson/10 text-blush'
      : 'border-line bg-raised text-frost hover:border-flare/60 hover:text-blush';
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      title={title}
      className={`flex items-center justify-center gap-2 rounded-md border px-3 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${look} ${className}`}
    >
      {icon}
      {children}
    </button>
  );
}

export function Chip({ children, active, onClick, title }: { children: React.ReactNode; active?: boolean; onClick?: () => void; title?: string }) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={title}
      aria-pressed={active}
      className={`rounded-md border px-2.5 py-1 text-xs transition ${
        active ? 'border-crimson bg-crimson/20 text-blush' : 'border-line text-steel hover:border-flare/50 hover:text-frost'
      }`}
    >
      {children}
    </button>
  );
}

export function Segmented<T extends string>({ value, options, onChange, icon }: { value: T; options: readonly (readonly [T, string])[]; onChange: (v: T) => void; icon?: React.ReactNode }) {
  return (
    <div className="flex w-fit items-center rounded-md border border-line bg-ink/60 p-0.5" role="group">
      {icon && <span className="px-1.5 text-steel">{icon}</span>}
      {options.map(([v, label]) => (
        <button
          key={v}
          type="button"
          aria-pressed={value === v}
          onClick={() => onChange(v)}
          className={`rounded px-2.5 py-1 text-xs transition ${value === v ? 'bg-crimson/25 text-blush' : 'text-steel hover:text-frost'}`}
        >
          {label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-center gap-1.5 px-1 text-[13px] text-steel">
      <input type="checkbox" className="accent-crimson" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}
