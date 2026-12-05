import type { RefusalReason } from "../../api/client";
import { SparklesIcon } from "../../components/icons";
import { Badge } from "../../components/ui/Badge";

export interface RefusalCardProps {
  reason: RefusalReason | null | undefined;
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
    heading: "Invalid answer format",
    detail: "The model did not produce a valid structured citation response.",
  },
  policy_blocked: {
    heading: "Request not supported",
    detail: "I can't help with that request here.",
  },
  out_of_scope: {
    heading: "Outside this hub",
    detail: "I can only help with questions about the documents in your knowledge hub.",
  },
  ungrounded: {
    heading: "Answer could not be verified",
    detail: "The response could not be checked against the source documents, so it was withheld.",
  },
};

/** The one refusal presentation: a card. The server's refusal text is not repeated beside it. */
export function RefusalCard({ reason }: RefusalCardProps) {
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
      <p className="text-sm text-ink-secondary">{info.detail}</p>
    </div>
  );
}
