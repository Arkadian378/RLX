import ReactMarkdown from 'react-markdown';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

/** An explanation written in Markdown, with $inline$ and $$display$$ maths. Rendered at build time. */
export default function Markdown({ source }: { source: string }) {
  return (
    <div className="prose-rl">
      <ReactMarkdown remarkPlugins={[remarkMath]} rehypePlugins={[rehypeKatex]}>
        {source}
      </ReactMarkdown>
    </div>
  );
}
