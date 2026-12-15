/** The RLX mark, the same drawing as app/icon.svg: an agent's path through three states to the goal. */
export default function Logo({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 64 64" fill="none" className={className} aria-hidden>
      <path d="M14 2H62V50L50 62H2V14Z" fill="#C1123F" />
      <path d="M16 47L26 27L41 37L48 17" stroke="#EEF1F5" strokeWidth="4" strokeLinejoin="round" />
      <circle cx="16" cy="47" r="6" fill="#EEF1F5" />
      <circle cx="26" cy="27" r="4.5" fill="#EEF1F5" />
      <circle cx="41" cy="37" r="4.5" fill="#EEF1F5" />
      <path d="M48 7L57 16L48 25L39 16Z" fill="#F6C2CF" />
    </svg>
  );
}
