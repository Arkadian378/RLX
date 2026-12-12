import katex from 'katex';

/** A formula, rendered to HTML with KaTeX (also on the server, so it is there before any JavaScript). */
export default function Tex({ math, display = false, className }: { math: string; display?: boolean; className?: string }) {
  const html = katex.renderToString(math, { displayMode: display, throwOnError: false, strict: 'ignore' });
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}
