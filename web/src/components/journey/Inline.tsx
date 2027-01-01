import { Fragment } from 'react';
import Tex from '@/components/site/Tex';

/** A line of text with $maths$, `code`, *emphasis*, **strong** and [links](/learn). Small enough for the browser, unlike a Markdown parser. */
export default function Inline({ text }: { text: string }) {
  return text.split(/(\$[^$]+\$|`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))/).map((part, i) => <Fragment key={i}>{piece(part)}</Fragment>);
}

function piece(part: string): React.ReactNode {
  if (part.length > 2 && part.startsWith('$') && part.endsWith('$')) return <Tex math={part.slice(1, -1)} />;
  if (part.startsWith('`') && part.endsWith('`')) return <code className="font-mono text-[0.92em]">{part.slice(1, -1)}</code>;
  if (/^\*\*.+\*\*$/.test(part)) return <strong className="font-semibold text-frost">{part.slice(2, -2)}</strong>;
  if (/^\*.+\*$/.test(part)) return <em>{part.slice(1, -1)}</em>;
  const link = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(part);
  if (link)
    return (
      <a href={link[2]} className="text-blush underline underline-offset-4 hover:text-frost">
        {link[1]}
      </a>
    );
  return part;
}
