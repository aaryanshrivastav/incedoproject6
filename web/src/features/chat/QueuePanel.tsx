import { CloseIcon } from "../../components/icons";
import { Button } from "../../components/ui/Button";
import { IconButton } from "../../components/ui/IconButton";
import type { QueuedMessage } from "./queueStorage";

export interface QueuePanelProps {
  /** Messages waiting their turn (the one being answered is not listed). */
  items: QueuedMessage[];
  /** True after a reload or after leaving the conversation: nothing runs until Resume. */
  paused: boolean;
  onRemove: (id: string) => void;
  onClear: () => void;
  onResume: () => void;
}

export function QueuePanel({ items, paused, onRemove, onClear, onResume }: QueuePanelProps) {
  if (items.length === 0) return null;

  return (
    <section
      aria-label="Queued messages"
      className="rounded border border-border-subtle bg-surface-1 p-2.5"
    >
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs font-medium text-ink-primary">
          {paused ? `Queue paused (${items.length})` : `Queued (${items.length})`}
        </p>
        <div className="flex items-center gap-1.5">
          {paused && (
            <Button variant="primary" size="sm" onClick={onResume}>
              Resume
            </Button>
          )}
          <Button variant="secondary" size="sm" onClick={onClear}>
            Clear queue
          </Button>
        </div>
      </div>

      <ul className="mt-2 space-y-1">
        {items.map((item) => (
          <li
            key={item.id}
            className="flex items-center gap-2 rounded border border-border-subtle bg-canvas px-2.5 py-1.5"
          >
            <span className="min-w-0 flex-1 truncate text-xs text-ink-primary">{item.text}</span>
            <IconButton
              aria-label={`Remove queued message: ${item.text.slice(0, 40)}`}
              size="sm"
              onClick={() => onRemove(item.id)}
            >
              <CloseIcon className="h-3.5 w-3.5" />
            </IconButton>
          </li>
        ))}
      </ul>
    </section>
  );
}
