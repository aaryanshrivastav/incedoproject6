import { useMemo, useRef } from "react";
import Markdown, { type Components } from "react-markdown";
import type { CitationItem } from "../../api/client";
import { Chip } from "../../components/ui/Chip";
import { transformCitations } from "./citations";

export interface MarkdownAnswerProps {
  text: string;
  streaming?: boolean;
  /** Dim the text while it is still provisional (only when the server streams raw model text). */
  provisional?: boolean;
  contextChunkIds?: string[];
  citations?: CitationItem[];
  activeChunkId?: string | null;
  onSelectCitation?: (chunkId: string, triggerEl: HTMLButtonElement) => void;
}

function isSafeHttpUrl(href: string): boolean {
  try {
    const parsed = new URL(href);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

export function MarkdownAnswer({
  text,
  streaming = false,
  provisional = streaming,
  contextChunkIds = [],
  citations = [],
  activeChunkId = null,
  onSelectCitation,
}: MarkdownAnswerProps) {
  const allowedIds = streaming
    ? new Set(contextChunkIds)
    : new Set(citations.map((c) => c.chunk_id));

  const { markdown, order } = transformCitations(text, {
    streaming,
    allowedIds,
    citations,
  });

  const stateRef = useRef({ order, activeChunkId, onSelectCitation });
  stateRef.current = { order, activeChunkId, onSelectCitation };

  const components = useMemo<Components>(
    () => ({
      p: ({ children }) => <p className="leading-6">{children}</p>,
      ul: ({ children }) => <ul className="list-disc space-y-1 pl-5">{children}</ul>,
      ol: ({ children }) => <ol className="list-decimal space-y-1 pl-5">{children}</ol>,
      code: ({ children }) => (
        <code className="rounded-sm bg-surface-2 px-1 py-0.5 font-mono text-xs text-ink-primary">
          {children}
        </code>
      ),
      pre: ({ children }) => (
        <pre className="overflow-x-auto rounded border border-border-subtle bg-surface-1 p-3 font-mono text-xs">
          {children}
        </pre>
      ),
      // Never render images: a browser fetches them with no click, so a URL written by the
      // model could carry data out (audit phase 5, F8). The server strips them as well.
      img: () => null,
      a: ({ href, children }) => {
        if (href && href.startsWith("cite:")) {
          const chunkId = href.slice(5);
          const { order: curOrder, activeChunkId: curActive, onSelectCitation: curSelect } =
            stateRef.current;
          const num = curOrder.get(chunkId);
          if (num !== undefined) {
            return (
              <Chip
                variant="citation"
                active={curActive === chunkId}
                onClick={(e) => curSelect?.(chunkId, e.currentTarget)}
                aria-label={`Inspect source ${num}`}
                className="mx-0.5 align-baseline"
              >
                [{num}]
              </Chip>
            );
          }
          return <span>{children}</span>;
        }
        if (href && isSafeHttpUrl(href)) {
          return (
            <a
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="text-accent-primary underline hover:text-accent-hover"
            >
              {children}
            </a>
          );
        }
        return <span>{children}</span>;
      },
    }),
    [],
  );

  return (
    <div
      className={`space-y-2 text-[15px] leading-6 text-ink-primary ${
        streaming && provisional ? "opacity-90" : ""
      }`}
    >
      <Markdown urlTransform={(url) => url} components={components}>
        {markdown}
      </Markdown>
    </div>
  );
}
