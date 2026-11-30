import { useState, type FormEvent } from "react";
import { api, ApiError } from "../../api/client";
import { Button } from "../../components/ui/Button";
import { Dialog } from "../../components/ui/Dialog";
import { Input } from "../../components/ui/Input";

export interface CreateHubDialogProps {
  open: boolean;
  onClose: () => void;
  onCreated: (hubId: string) => void;
}

export function CreateHubDialog({ open, onClose, onCreated }: CreateHubDialogProps) {
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = name.trim();
    if (!trimmed) {
      setError("Hub name is required.");
      return;
    }
    setSaving(true);
    setError(null);
    try {
      const created = await api.createHub(trimmed);
      setName("");
      onCreated(created.id);
      onClose();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not create hub.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Create Hub"
      footer={
        <>
          <Button variant="ghost" size="sm" onClick={onClose}>
            Cancel
          </Button>
          <Button
            type="submit"
            form="create-hub-form"
            variant="primary"
            size="sm"
            disabled={saving || !name.trim()}
          >
            {saving ? "Creating..." : "Create"}
          </Button>
        </>
      }
    >
      <form id="create-hub-form" onSubmit={handleSubmit}>
        <Input
          label="Hub name"
          placeholder="engineering"
          maxLength={100}
          value={name}
          onChange={(e) => setName(e.target.value)}
          error={error ?? undefined}
        />
      </form>
    </Dialog>
  );
}
