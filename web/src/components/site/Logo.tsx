/** The RLX mark, the same drawing as app/icon.svg: an agent's path to the goal. */
export default function Logo({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 64 64" fill="none" className={className} aria-hidden>
      <path d="M12 2H62V52L52 62H2V12Z" fill="#000000" stroke="#DC143C" strokeWidth="3" />
      <path d="M15 47V31H31V17H49" stroke="#F6D7DC" strokeWidth="5" strokeLinejoin="miter" />
      <circle cx="15" cy="47" r="5" fill="#F6D7DC" />
      <path d="M49 11L55 17L49 23L43 17Z" fill="#F2B544" />
    </svg>
  );
}
