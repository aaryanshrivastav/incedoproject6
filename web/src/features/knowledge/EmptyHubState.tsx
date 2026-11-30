import { BookOpenIcon, LockIcon } from "../../components/icons";
import { Badge } from "../../components/ui/Badge";
import { Card } from "../../components/ui/Card";

export function EmptyHubState({ canEdit }: { canEdit: boolean }) {
  return (
    <Card surface="muted" className="p-6 text-center">
      <div className="mx-auto mb-2 flex h-9 w-9 items-center justify-center rounded-sm bg-surface-2 text-ink-secondary">
        {canEdit ? <BookOpenIcon className="h-4 w-4" /> : <LockIcon className="h-4 w-4" />}
      </div>
      <div className="mb-2 flex justify-center">
        <Badge tone={canEdit ? "accent" : "neutral"}>
          {canEdit ? "ROLE: EDITOR+" : "ROLE: READER"}
        </Badge>
      </div>
      <h2 className="text-sm font-semibold text-ink-primary">
        {canEdit ? "No documents indexed yet" : "No documents available"}
      </h2>
      <p className="mt-1 text-xs text-ink-secondary">
        {canEdit
          ? "Upload PDF, DOCX, HTML, CSV, or XLSX files above to index documents in this hub."
          : "This hub has no indexed documents visible to your permission tier."}
      </p>
    </Card>
  );
}
