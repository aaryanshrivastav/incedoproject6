import type { DocumentItem } from "../../api/client";
import { FileTextIcon, GlobeIcon, LockIcon } from "../../components/icons";
import { Badge } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { Chip } from "../../components/ui/Chip";
import { Table, type TableColumn } from "../../components/ui/Table";

export interface DocumentsTableProps {
  items: DocumentItem[];
  canEdit: boolean;
  onEditAccess: (doc: DocumentItem) => void;
  onDelete: (doc: DocumentItem) => void;
  hasPrevious: boolean;
  hasNext: boolean;
  onPrevious: () => void;
  onNext: () => void;
}

function formatExtension(sourceName: string): string {
  const idx = sourceName.lastIndexOf(".");
  if (idx === -1) return "DOC";
  return sourceName.slice(idx + 1).toUpperCase();
}

/** Partial only when the API reports both counts and fewer pages were indexed than exist. */
function isPartial(doc: DocumentItem): boolean {
  return (
    typeof doc.pages_total === "number" &&
    typeof doc.pages_ingested === "number" &&
    doc.pages_ingested < doc.pages_total
  );
}

export function DocumentsTable({
  items,
  canEdit,
  onEditAccess,
  onDelete,
  hasPrevious,
  hasNext,
  onPrevious,
  onNext,
}: DocumentsTableProps) {
  const columns: TableColumn<DocumentItem>[] = [
    {
      key: "name",
      header: "Document",
      render: (doc) => (
        <div className="flex items-start gap-2.5">
          <FileTextIcon className="mt-0.5 h-4 w-4 shrink-0 text-accent-primary" />
          <div className="min-w-0">
            <p className="truncate font-medium text-ink-primary">{doc.title}</p>
            <p className="truncate font-mono text-[11px] text-ink-secondary">
              {doc.source_name} · v{doc.version} ·{" "}
              <span className="tabular-nums">{doc.chunk_count}</span> chunks
            </p>
            {isPartial(doc) && (
              <div className="mt-1">
                <Badge tone="warning">
                  <span className="tabular-nums">
                    {doc.pages_ingested} of {doc.pages_total}
                  </span>{" "}
                  pages indexed
                </Badge>
              </div>
            )}
            {canEdit && doc.acl_tags && doc.acl_tags.length > 0 && (
              <div className="mt-1 flex flex-wrap gap-1">
                {doc.acl_tags.map((t) => (
                  <Chip key={t} variant="tag">
                    #{t}
                  </Chip>
                ))}
              </div>
            )}
          </div>
        </div>
      ),
    },
    {
      key: "format",
      header: "Format",
      render: (doc) => <Badge tone="neutral">{formatExtension(doc.source_name)}</Badge>,
    },
    {
      key: "scope",
      header: "Visibility",
      render: (doc) => (
        <span className="inline-flex items-center gap-1 text-xs text-ink-primary">
          <GlobeIcon className="h-3.5 w-3.5 text-ink-secondary" />
          {doc.scope === "global" ? "All hubs" : "This hub"}
        </span>
      ),
    },
    {
      key: "access",
      header: "Access",
      render: (doc) =>
        doc.restricted ? (
          <Badge tone="warning">
            <LockIcon className="h-3 w-3" />
            Restricted
          </Badge>
        ) : (
          <Badge tone="success">Open</Badge>
        ),
    },
  ];

  if (canEdit) {
    columns.push({
      key: "actions",
      header: "Actions",
      align: "right",
      render: (doc) => (
        <div className="flex items-center justify-end gap-2">
          <Button variant="secondary" size="sm" onClick={() => onEditAccess(doc)}>
            Edit access
          </Button>
          <Button variant="ghost" size="sm" onClick={() => onDelete(doc)}>
            Delete
          </Button>
        </div>
      ),
    });
  }

  return (
    <div className="space-y-3">
      <Table caption="Hub documents" columns={columns} rows={items} rowKey={(d) => d.id} />
      <div className="flex items-center justify-between">
        <span className="font-mono text-xs text-ink-secondary tabular-nums">
          Showing {items.length} document{items.length === 1 ? "" : "s"}
        </span>
        <div className="flex items-center gap-2">
          <Button variant="secondary" size="sm" disabled={!hasPrevious} onClick={onPrevious}>
            Previous
          </Button>
          <Button variant="secondary" size="sm" disabled={!hasNext} onClick={onNext}>
            Next
          </Button>
        </div>
      </div>
    </div>
  );
}
