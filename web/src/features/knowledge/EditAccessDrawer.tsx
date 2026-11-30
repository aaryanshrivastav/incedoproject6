import { useEffect, useState } from "react";
import { api, ApiError, type DocumentItem, type DocumentScope } from "../../api/client";
import { Banner } from "../../components/ui/Banner";
import { Button } from "../../components/ui/Button";
import { Chip } from "../../components/ui/Chip";
import { Drawer } from "../../components/ui/Drawer";
import { Input } from "../../components/ui/Input";
import { Tooltip } from "../../components/ui/Tooltip";

export interface EditAccessDrawerProps {
  document: DocumentItem | null;
  onClose: () => void;
  isAdmin: boolean;
  callerTags: string[];
  onSaved: () => void;
}

export function EditAccessDrawer({
  document,
  onClose,
  isAdmin,
  callerTags,
  onSaved,
}: EditAccessDrawerProps) {
  const [scope, setScope] = useState<DocumentScope>("hub");
  const [tags, setTags] = useState<string[]>([]);
  const [customTag, setCustomTag] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (document) {
      setScope(document.scope === "global" ? "global" : "hub");
      setTags(document.acl_tags ?? []);
      setError(null);
    }
  }, [document]);

  const toggleTag = (tag: string) => {
    setTags((prev) => (prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]));
  };

  const handleSave = async () => {
    if (!document) return;
    setSaving(true);
    setError(null);
    try {
      await api.patchDocument(document.id, {
        scope,
        acl_tags: tags,
      });
      onSaved();
      onClose();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to update document access.");
    } finally {
      setSaving(false);
    }
  };

  const allDisplayTags = Array.from(new Set([...callerTags, ...tags]));

  return (
    <Drawer
      open={Boolean(document)}
      onClose={onClose}
      title="Edit Document Access"
      footer={
        <>
          <Button variant="ghost" size="sm" onClick={onClose}>
            Cancel
          </Button>
          <Button variant="primary" size="sm" disabled={saving} onClick={handleSave}>
            {saving ? "Saving..." : "Save Access Rules"}
          </Button>
        </>
      }
    >
      {document && (
        <div className="space-y-4">
          <div className="rounded border border-border-subtle bg-surface-1 p-3">
            <p className="text-sm font-semibold text-ink-primary">{document.title}</p>
            <p className="font-mono text-xs text-ink-secondary">
              {document.source_name} · v{document.version}
            </p>
          </div>

          {error && <Banner tone="error" title="Update failed" description={error} />}

          <div className="space-y-1.5">
            <p className="text-xs font-medium text-ink-primary">Visibility scope</p>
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

          <div className="space-y-2">
            <p className="text-xs font-medium text-ink-primary">ACL tags</p>
            <div className="flex flex-wrap gap-1.5">
              {allDisplayTags.map((tag) => {
                const allowed = isAdmin || callerTags.includes(tag);
                return (
                  <Chip
                    key={tag}
                    variant="tag"
                    active={tags.includes(tag)}
                    disabled={!allowed}
                    onClick={() => allowed && toggleTag(tag)}
                  >
                    #{tag}
                  </Chip>
                );
              })}
            </div>
            {isAdmin && (
              <div className="flex gap-2 pt-1">
                <Input
                  aria-label="Add ACL tag"
                  placeholder="New tag"
                  value={customTag}
                  onChange={(e) => setCustomTag(e.target.value)}
                />
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    const t = customTag.trim();
                    if (t && !tags.includes(t)) setTags((prev) => [...prev, t]);
                    setCustomTag("");
                  }}
                >
                  Add
                </Button>
              </div>
            )}
          </div>
        </div>
      )}
    </Drawer>
  );
}
