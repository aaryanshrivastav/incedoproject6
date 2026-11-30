import { useRef, useState, type DragEvent } from "react";
import { api, ApiError, type DocumentScope, type DocumentUploadResponse } from "../../api/client";
import { UploadCloudIcon } from "../../components/icons";
import { Badge } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { Card } from "../../components/ui/Card";
import { Chip } from "../../components/ui/Chip";
import { Input } from "../../components/ui/Input";
import { Tooltip } from "../../components/ui/Tooltip";

export interface UploadQueueEntry {
  id: string;
  fileName: string;
  status: "uploading" | "created" | "updated" | "skipped" | "metadata_updated" | "failed";
  chunksCreated?: number;
  version?: number;
  reason?: string | null;
}

export interface UploadDropzoneProps {
  hubId: string;
  isAdmin: boolean;
  callerTags: string[];
  onUploaded: () => void;
}

function mapUploadError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 413) return "File exceeds maximum upload size (413).";
    if (err.status === 415) return "Unsupported file type (415). Allowed: PDF, DOCX, HTML, CSV, XLSX.";
    if (err.status === 422) return `Document could not be processed: ${err.message}`;
    if (err.status === 504) return "Document ingestion timed out (504).";
    return err.message;
  }
  return "Upload failed.";
}

export function UploadDropzone({
  hubId,
  isAdmin,
  callerTags,
  onUploaded,
}: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [scope, setScope] = useState<DocumentScope>("hub");
  const [selectedTags, setSelectedTags] = useState<string[]>([]);
  const [customTag, setCustomTag] = useState("");
  const [queue, setQueue] = useState<UploadQueueEntry[]>([]);

  const toggleTag = (tag: string) => {
    setSelectedTags((prev) =>
      prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag],
    );
  };

  const addCustomTag = () => {
    const trimmed = customTag.trim();
    if (!trimmed || !isAdmin) return;
    if (!selectedTags.includes(trimmed)) {
      setSelectedTags((prev) => [...prev, trimmed]);
    }
    setCustomTag("");
  };

  const processFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    for (const file of Array.from(files)) {
      const entryId = `${file.name}-${Date.now()}-${Math.random()}`;
      setQueue((prev) => [
        { id: entryId, fileName: file.name, status: "uploading" },
        ...prev,
      ]);

      try {
        const res: DocumentUploadResponse = await api.uploadDocument(hubId, {
          file,
          scope,
          aclTags: selectedTags,
        });
        const mapped =
          res.status === "created" ||
          res.status === "updated" ||
          res.status === "skipped" ||
          res.status === "metadata_updated"
            ? res.status
            : "failed";
        setQueue((prev) =>
          prev.map((q) =>
            q.id === entryId
              ? {
                  ...q,
                  status: mapped,
                  chunksCreated: res.chunks_created,
                  version: res.version,
                  reason: res.reason,
                }
              : q,
          ),
        );
        onUploaded();
      } catch (err) {
        setQueue((prev) =>
          prev.map((q) =>
            q.id === entryId
              ? { ...q, status: "failed", reason: mapUploadError(err) }
              : q,
          ),
        );
      }
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    void processFiles(e.dataTransfer.files);
  };

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card className="space-y-4">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={`flex flex-col items-center justify-center rounded border border-dashed p-6 text-center transition-colors ${
            dragging ? "border-accent-primary bg-accent-soft" : "border-border-subtle bg-surface-1"
          }`}
        >
          <UploadCloudIcon className="mb-2 h-6 w-6 text-accent-primary" />
          <p className="text-sm font-medium text-ink-primary">Drag files here or click to browse</p>
          <p className="mt-1 font-mono text-[11px] text-ink-secondary">
            PDF, DOCX, HTML, CSV, XLSX
          </p>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.html,.htm,.csv,.xlsx"
            aria-label="Choose files to upload"
            className="sr-only"
            onChange={(e) => {
              void processFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <Button
            variant="primary"
            size="sm"
            className="mt-3"
            onClick={() => inputRef.current?.click()}
          >
            Upload Document
          </Button>
        </div>

        <div className="space-y-3">
          <div>
            <p className="mb-1.5 text-xs font-medium text-ink-primary">Visibility scope</p>
            <div className="flex gap-2">
              <Button
                variant={scope === "hub" ? "primary" : "secondary"}
                size="sm"
                onClick={() => setScope("hub")}
              >
                This hub
              </Button>
              {isAdmin ? (
                <Button
                  variant={scope === "global" ? "primary" : "secondary"}
                  size="sm"
                  onClick={() => setScope("global")}
                >
                  All hubs
                </Button>
              ) : (
                <Tooltip content="Admins only">
                  <Button variant="secondary" size="sm" disabled>
                    All hubs
                  </Button>
                </Tooltip>
              )}
            </div>
          </div>

          <div>
            <p className="mb-1.5 text-xs font-medium text-ink-primary">ACL classification tags</p>
            {callerTags.length === 0 && !isAdmin ? (
              <p className="text-xs text-ink-secondary">
                No ACL tags assigned to your account. Documents will be open to hub readers.
              </p>
            ) : (
              <div className="flex flex-wrap gap-1.5">
                {callerTags.map((tag) => (
                  <Chip
                    key={tag}
                    variant="tag"
                    active={selectedTags.includes(tag)}
                    onClick={() => toggleTag(tag)}
                  >
                    #{tag}
                  </Chip>
                ))}
                {isAdmin &&
                  selectedTags
                    .filter((t) => !callerTags.includes(t))
                    .map((tag) => (
                      <Chip
                        key={tag}
                        variant="tag"
                        active
                        onRemove={() => toggleTag(tag)}
                      >
                        #{tag}
                      </Chip>
                    ))}
              </div>
            )}

            {isAdmin && (
              <div className="mt-2 flex gap-2">
                <Input
                  aria-label="Custom ACL tag"
                  placeholder="Add tag (admin)"
                  value={customTag}
                  onChange={(e) => setCustomTag(e.target.value)}
                />
                <Button variant="secondary" size="sm" onClick={addCustomTag}>
                  Add
                </Button>
              </div>
            )}
          </div>
        </div>
      </Card>

      <Card
        header={
          <div className="flex items-center justify-between">
            <span className="font-mono text-xs font-semibold uppercase tracking-wide text-ink-primary">
              Ingestion Queue
            </span>
            {queue.length > 0 && (
              <Button variant="ghost" size="sm" onClick={() => setQueue([])}>
                Clear
              </Button>
            )}
          </div>
        }
      >
        {queue.length === 0 ? (
          <p className="text-xs text-ink-secondary">
            Uploaded files will show server ingestion status here.
          </p>
        ) : (
          <ul className="space-y-2">
            {queue.map((item) => (
              <li
                key={item.id}
                className="flex items-center justify-between gap-2 rounded border border-border-subtle bg-surface-1 px-3 py-2"
              >
                <div className="min-w-0">
                  <p className="truncate text-xs font-medium text-ink-primary">{item.fileName}</p>
                  {item.reason && (
                    <p className="text-[11px] text-status-error">{item.reason}</p>
                  )}
                </div>
                <div className="shrink-0">
                  {item.status === "uploading" && <Badge tone="accent">Uploading</Badge>}
                  {item.status === "created" && (
                    <Badge tone="success">Created · {item.chunksCreated} chunks</Badge>
                  )}
                  {item.status === "updated" && (
                    <Badge tone="info">Updated · v{item.version}</Badge>
                  )}
                  {(item.status === "skipped" || item.status === "metadata_updated") && (
                    <Badge tone="neutral">Unchanged</Badge>
                  )}
                  {item.status === "failed" && <Badge tone="error">Failed</Badge>}
                </div>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </div>
  );
}
