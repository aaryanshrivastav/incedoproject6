import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { ApiError, type ConversationSummary } from "../../api/client";
import { CheckIcon, CloseIcon, PencilIcon } from "../../components/icons";
import { IconButton } from "../../components/ui/IconButton";

/** Mirrors the API limit (`CONVERSATION_TITLE_MAX_LEN`); the server is the authority. */
const TITLE_MAX_LENGTH = 120;

export interface ConversationRowProps {
  conversation: ConversationSummary;
  isActive: boolean;
  onSelect: () => void;
  /** When omitted the row is not renameable. Rejects with an `ApiError` on failure. */
  onRename?: (title: string) => Promise<void>;
}

export function ConversationRow({
  conversation,
  isActive,
  onSelect,
  onRename,
}: ConversationRowProps) {
  const displayTitle = conversation.title || "Untitled conversation";
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (editing) {
      inputRef.current?.focus();
      inputRef.current?.select();
    }
  }, [editing]);

  const startEditing = () => {
    setDraft(conversation.title ?? "");
    setError(null);
    setEditing(true);
  };

  const cancel = () => {
    setEditing(false);
    setError(null);
  };

  const save = async () => {
    const title = draft.trim();
    if (!onRename || saving) return;
    if (!title) {
      setError("Enter a name.");
      return;
    }
    if (title === (conversation.title ?? "")) {
      cancel();
      return;
    }
    setSaving(true);
    setError(null);
    try {
      await onRename(title);
      setEditing(false);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not rename the conversation.");
    } finally {
      setSaving(false);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") {
      e.preventDefault();
      void save();
    } else if (e.key === "Escape") {
      e.preventDefault();
      cancel();
    }
  };

  if (editing) {
    return (
      <div className="px-1 py-0.5">
        <div className="flex items-center gap-1">
          <input
            ref={inputRef}
            aria-label="Conversation name"
            aria-invalid={error ? true : undefined}
            value={draft}
            maxLength={TITLE_MAX_LENGTH}
            disabled={saving}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={handleKeyDown}
            className="h-7 min-w-0 flex-1 rounded border border-border-subtle bg-canvas px-2 text-xs text-ink-primary focus-visible:border-accent-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-focus disabled:opacity-60"
          />
          <IconButton aria-label="Save name" size="sm" disabled={saving} onClick={() => void save()}>
            <CheckIcon className="h-3.5 w-3.5" />
          </IconButton>
          <IconButton aria-label="Cancel rename" size="sm" disabled={saving} onClick={cancel}>
            <CloseIcon className="h-3.5 w-3.5" />
          </IconButton>
        </div>
        {error && (
          <p role="alert" className="px-1 pt-1 text-[11px] text-status-error">
            {error}
          </p>
        )}
      </div>
    );
  }

  return (
    <div
      className={`group flex items-center rounded transition-colors ${
        isActive ? "bg-surface-2" : "hover:bg-surface-2"
      }`}
    >
      <button
        type="button"
        onClick={onSelect}
        className={`flex min-w-0 flex-1 items-center justify-between rounded px-2.5 py-1.5 text-left text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-focus ${
          isActive
            ? "font-medium text-ink-primary"
            : "text-ink-secondary group-hover:text-ink-primary"
        }`}
      >
        <span className="truncate">{displayTitle}</span>
        {isActive && (
          <span
            className="ml-2 h-1.5 w-1.5 shrink-0 rounded-full bg-accent-primary"
            aria-hidden="true"
          />
        )}
      </button>
      {onRename && (
        <IconButton
          aria-label={`Rename ${displayTitle}`}
          size="sm"
          onClick={startEditing}
          className="mr-1 shrink-0 opacity-0 focus-visible:opacity-100 group-hover:opacity-100"
        >
          <PencilIcon className="h-3.5 w-3.5" />
        </IconButton>
      )}
    </div>
  );
}
