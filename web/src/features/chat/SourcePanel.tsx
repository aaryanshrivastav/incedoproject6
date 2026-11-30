import { useEffect, useState } from "react";
import type { CitationItem } from "../../api/client";
import { FileTextIcon } from "../../components/icons";
import { Badge } from "../../components/ui/Badge";
import { BottomSheet } from "../../components/ui/BottomSheet";
import { Chip } from "../../components/ui/Chip";
import { Drawer } from "../../components/ui/Drawer";

function useIsDesktopMd(): boolean {
  const [isMd, setIsMd] = useState(() =>
    typeof window !== "undefined" && typeof window.matchMedia === "function"
      ? window.matchMedia("(min-width: 768px)").matches
      : true,
  );
  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(min-width: 768px)");
    const onChange = () => setIsMd(mq.matches);
    onChange();
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);
  return isMd;
}

export interface SourcePanelProps {
  open: boolean;
  onClose: () => void;
  citations: CitationItem[];
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string) => void;
}

function SourceEvidenceBody({
  citations,
  selectedChunkId,
  onSelectChunk,
}: {
  citations: CitationItem[];
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string) => void;
}) {
  const activeIndex = Math.max(
    0,
    citations.findIndex((c) => c.chunk_id === selectedChunkId),
  );
  const current = citations[activeIndex] ?? citations[0];

  if (!current) {
    return <p className="text-sm text-ink-secondary">No citations for this message.</p>;
  }

  return (
    <div className="space-y-4">
      <div className="space-y-1.5 rounded border border-border-subtle bg-surface-1 p-3">
        <div className="flex items-start gap-2">
          <FileTextIcon className="mt-0.5 h-4 w-4 shrink-0 text-accent-primary" />
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-semibold text-ink-primary">
              {current.document_title}
            </p>
            <p className="font-mono text-xs text-ink-secondary">
              {current.section ? `Section: ${current.section}` : "Section: —"}
            </p>
            <p className="font-mono text-xs text-ink-secondary tabular-nums">
              {current.page !== null && current.page !== undefined ? `Page ${current.page}` : "Page —"}
            </p>
          </div>
        </div>
      </div>

      <div className="space-y-1.5">
        <div className="flex items-center justify-between">
          <span className="font-mono text-[11px] font-medium uppercase tracking-wider text-ink-secondary">
            Verbatim Snippet
          </span>
          {current.snippet_truncated && <Badge tone="neutral">Truncated</Badge>}
        </div>
        <div className="rounded border border-border-dark bg-surface-dark p-3 font-mono text-xs leading-[18px] text-ink-inverse">
          {current.snippet}
        </div>
      </div>

      {citations.length > 1 && (
        <div className="space-y-2 border-t border-border-subtle pt-3">
          <p className="font-mono text-[11px] font-medium uppercase tracking-wider text-ink-secondary">
            All Citations ({citations.length})
          </p>
          <div className="space-y-1.5">
            {citations.map((cit, idx) => (
              <button
                key={cit.chunk_id}
                type="button"
                onClick={() => onSelectChunk(cit.chunk_id)}
                className={`flex w-full items-center justify-between rounded border px-2.5 py-2 text-left text-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-focus ${
                  cit.chunk_id === current.chunk_id
                    ? "border-accent-primary bg-accent-soft text-ink-primary"
                    : "border-border-subtle bg-canvas text-ink-secondary hover:bg-surface-1"
                }`}
              >
                <span className="flex min-w-0 items-center gap-2">
                  <Chip variant="citation" active={cit.chunk_id === current.chunk_id}>
                    [{idx + 1}]
                  </Chip>
                  <span className="truncate font-medium text-ink-primary">
                    {cit.document_title}
                  </span>
                </span>
                {cit.page !== null && cit.page !== undefined && (
                  <span className="ml-2 shrink-0 font-mono text-[11px] tabular-nums">
                    p.{cit.page}
                  </span>
                )}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function SourcePanel({
  open,
  onClose,
  citations,
  selectedChunkId,
  onSelectChunk,
}: SourcePanelProps) {
  const isMd = useIsDesktopMd();
  const activeIndex = Math.max(
    0,
    citations.findIndex((c) => c.chunk_id === selectedChunkId),
  );

  const titleNode = (
    <>
      <Badge tone="accent">[{activeIndex + 1}]</Badge>
      <span>Source Evidence</span>
    </>
  );

  if (isMd) {
    return (
      <Drawer open={open} onClose={onClose} title={titleNode}>
        <SourceEvidenceBody
          citations={citations}
          selectedChunkId={selectedChunkId}
          onSelectChunk={onSelectChunk}
        />
      </Drawer>
    );
  }

  return (
    <BottomSheet open={open} onClose={onClose} title={titleNode}>
      <SourceEvidenceBody
        citations={citations}
        selectedChunkId={selectedChunkId}
        onSelectChunk={onSelectChunk}
      />
    </BottomSheet>
  );
}
