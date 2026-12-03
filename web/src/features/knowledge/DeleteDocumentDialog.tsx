import { useState } from "react";
import { api, ApiError, type DocumentItem } from "../../api/client";
import { Button } from "../../components/ui/Button";
import { Dialog } from "../../components/ui/Dialog";

export interface DeleteDocumentDialogProps {
  hubId: string;
  document: DocumentItem | null;
  onClose: () => void;
  onDeleted: () => void;
}

export function DeleteDocumentDialog({
  hubId,
  document: doc,
  onClose,
  onDeleted,
}: DeleteDocumentDialogProps) {
  const [error, setError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  const close = () => {
    setError(null);
    onClose();
  };

  const confirm = async () => {
    if (!doc) return;
    setDeleting(true);
    setError(null);
    try {
      await api.deleteDocument(hubId, doc.id);
      onDeleted();
      close();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not delete document.");
    } finally {
      setDeleting(false);
    }
  };

  return (
    <Dialog
      open={doc !== null}
      onClose={close}
      title="Delete document"
      footer={
        <>
          <Button variant="ghost" size="sm" onClick={close}>
            Cancel
          </Button>
          <Button variant="danger" size="sm" disabled={deleting} onClick={() => void confirm()}>
            {deleting ? "Deleting..." : "Delete"}
          </Button>
        </>
      }
    >
      <p className="text-sm text-ink-primary">
        Delete <span className="font-medium">{doc?.title}</span>? It will no longer be used to
        answer questions. Past conversations keep their history.
      </p>
      {error && (
        <p role="alert" className="mt-2 text-xs text-status-error">
          {error}
        </p>
      )}
    </Dialog>
  );
}
