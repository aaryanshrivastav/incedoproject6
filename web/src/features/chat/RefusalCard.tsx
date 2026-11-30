import type { RefusalReason } from "../../api/client";
import { SparklesIcon } from "../../components/icons";
import { Badge } from "../../components/ui/Badge";

export interface RefusalCardProps {
  reason: RefusalReason | null | undefined;
  answer: string;
}

const REFUSAL_COPY: Record<RefusalReason, { heading: string; detail: string }> = {
  no_context: {
    heading: "No accessible evidence found",
    detail: "No matching documents were found in your accessible hub and ACL scope.",
  },
  low_relevance: {
    heading: "Insufficient evidence confidence",
    detail: "Retrieved passages fell below the required relevance threshold.",
  },
  model_declined: {
    heading: "Insufficient evidence in retrieved documents",
    detail: "The available passages do not contain enough information to answer safely.",
  },
  uncited_answer: {
    heading: "Unable to verify citations",
    detail: "The generated response could not be grounded to specific source chunks.",
  },
  invalid_model_output: {
    heading: "Invalid synthesis output",
    detail: "The model did not produce a valid structured citation response.",
  },
};

export function RefusalCard({ reason, answer }: RefusalCardProps) {
  const info = reason ? REFUSAL_COPY[reason] : REFUSAL_COPY.model_declined;

  return (
    <div
      role="status"
      className="rounded border border-border-subtle bg-surface-1 p-3.5"
    >
      <div className="mb-2 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <SparklesIcon className="h-4 w-4 text-accent-primary" />
          <span className="text-sm font-semibold text-ink-primary">{info.heading}</span>
        </div>
        <Badge tone="neutral">REFUSAL</Badge>
      </div>
      <p className="text-sm text-ink-primary">{answer}</p>
      <p className="mt-1.5 text-xs text-ink-secondary">{info.detail}</p>
    </div>
  );
}
