import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { CALLOUTS, isCallout, parseLive, type Live } from '@/lib/explanation';

/** The little of a Markdown tree that is needed here. */
interface Node {
  type: string;
  value?: string;
  children?: Node[];
  data?: { hProperties?: Record<string, string> };
}

/** `> [!IDEA]` at the start of a quote makes it a box: take the mark away and remember the kind. */
function remarkCallouts() {
  const visit = (node: Node) => {
    const text = node.type === 'blockquote' ? node.children?.[0]?.children?.[0] : undefined;
    const mark = text?.type === 'text' && /^\[!(\w+)\][ \t]*\n?/.exec(text.value ?? '');
    if (text && mark && isCallout(mark[1].toLowerCase())) {
      text.value = text.value!.slice(mark[0].length);
      node.data = { hProperties: { 'data-callout': mark[1].toLowerCase() } };
    }
    node.children?.forEach(visit);
  };
  return visit;
}

/**
 * An explanation written in Markdown: maths, tables, footnotes, figures, boxes and live
 * experiments. Rendered at build time; `live` draws an experiment.
 */
export default function Markdown({ source, live }: { source: string; live: (block: Live) => React.ReactNode }) {
  const components: Components = {
    pre({ node, children }) {
      const code = node?.children[0];
      if (code?.type === 'element' && String(code.properties.className ?? '').includes('language-lab')) {
        const text = code.children[0];
        return live(parseLive(text?.type === 'text' ? text.value : ''));
      }
      return <pre>{children}</pre>;
    },
    p({ node, children }) {
      const only = node?.children.length === 1 ? node.children[0] : undefined;
      if (only?.type !== 'element' || only.tagName !== 'img') return <p>{children}</p>;
      const caption = String(only.properties.alt ?? '');
      return (
        <figure>
          {children}
          {caption && <figcaption>{caption}</figcaption>}
        </figure>
      );
    },
    img({ src, alt }) {
      // eslint-disable-next-line @next/next/no-img-element -- a static site: there is no server to resize it
      return <img src={typeof src === 'string' ? src : undefined} alt={alt ?? ''} loading="lazy" />;
    },
    table({ children }) {
      return (
        <div className="table">
          <table>{children}</table>
        </div>
      );
    },
    blockquote({ node, children }) {
      const kind = String(node?.properties.dataCallout ?? node?.properties['data-callout'] ?? '');
      if (!isCallout(kind)) return <blockquote>{children}</blockquote>;
      return (
        <aside data-callout={kind}>
          <p className="name">{CALLOUTS[kind]}</p>
          {children}
        </aside>
      );
    },
  };
  return (
    <div className="prose-rl">
      <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath, remarkCallouts]} rehypePlugins={[rehypeKatex]} components={components}>
        {source}
      </ReactMarkdown>
    </div>
  );
}
