import type { CitationItem } from "../../api/client";

const CITATION_RE = /\[\[chunk:([a-zA-Z0-9_-]+)\]\]/g;

export interface CitationTransformResult {
  /** Markdown-safe text with valid markers converted to citation links and unknowns removed. */
  markdown: string;
  /** Ordered mapping of chunk_id -> 1-based display number by first appearance. */
  order: Map<string, number>;
}

/**
 * Transform `[[chunk:<id>]]` markers into numbered citation links (`[1](cite:<id>)`).
 * - While streaming, buffers any trailing incomplete `[[...` marker so raw syntax never flickers.
 * - Unknown IDs (not in `allowedIds`) are removed silently.
 * - Repeated IDs reuse their first-appearance number.
 */
export function transformCitations(
  rawText: string,
  options: {
    streaming: boolean;
    allowedIds: Set<string>;
    citations?: CitationItem[];
  },
): CitationTransformResult {
  let text = rawText;

  if (options.streaming) {
    const lastOpen = text.lastIndexOf("[[");
    if (lastOpen !== -1) {
      const closingAfter = text.indexOf("]]", lastOpen);
      if (closingAfter === -1) {
        text = text.slice(0, lastOpen);
      }
    }
  }

  const order = new Map<string, number>();

  const markdown = text.replace(CITATION_RE, (_match, rawId: string) => {
    if (!options.allowedIds.has(rawId)) {
      return "";
    }
    let num = order.get(rawId);
    if (num === undefined) {
      num = order.size + 1;
      order.set(rawId, num);
    }
    return `[${num}](cite:${rawId})`;
  });

  return { markdown: markdown.replace(/\s+([.,;:!?])/g, "$1"), order };
}
