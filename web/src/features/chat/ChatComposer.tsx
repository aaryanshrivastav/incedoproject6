import type { KeyboardEvent, ReactNode } from "react";
import { ArrowUpIcon, ClockIcon, StopCircleIcon } from "../../components/icons";
import { Banner } from "../../components/ui/Banner";
import { Button } from "../../components/ui/Button";

export interface ChatComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  onStop: () => void;
  streaming: boolean;
  disabled?: boolean;
  cooldownSeconds?: number;
  /** True when the queue already holds its maximum number of waiting messages. */
  queueFull?: boolean;
  maxQueued?: number;
  /** Shown above the input, e.g. the queue panel. */
  children?: ReactNode;
}

const MAX_QUESTION_CHARS = 2000;

export function ChatComposer({
  value,
  onChange,
  onSend,
  onStop,
  streaming,
  disabled = false,
  cooldownSeconds = 0,
  queueFull = false,
  maxQueued = 3,
  children,
}: ChatComposerProps) {
  const trimmedLen = value.trim().length;
  const overLimit = trimmedLen > MAX_QUESTION_CHARS;
  // While an answer streams (or a rate limit is cooling down) a message is queued, not blocked.
  const canSend = !disabled && trimmedLen > 0 && !overLimit && !queueFull;

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (canSend) {
        onSend();
      }
    }
  };

  return (
    <div className="border-t border-border-subtle bg-canvas px-4 py-3">
      <div className="mx-auto max-w-3xl space-y-2">
        {cooldownSeconds > 0 && (
          <Banner
            tone="warning"
            title="Rate limit reached"
            description={`Too many queries. The next message sends in ${cooldownSeconds}s.`}
            action={
              <span className="inline-flex items-center gap-1 font-mono text-xs tabular-nums text-status-warning">
                <ClockIcon className="h-3.5 w-3.5" />
                {cooldownSeconds}s
              </span>
            }
          />
        )}

        {children}

        <div className="rounded border border-border-subtle bg-canvas p-2.5 focus-within:border-accent-primary focus-within:ring-2 focus-within:ring-accent-focus focus-within:ring-offset-1">
          <label htmlFor="chat-composer-input" className="sr-only">
            Ask a question
          </label>
          <textarea
            id="chat-composer-input"
            rows={2}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={disabled}
            placeholder="Ask a question about documents in this hub..."
            className="w-full resize-none bg-transparent text-sm text-ink-primary placeholder:text-ink-secondary focus:outline-none disabled:opacity-50"
          />

          <div className="mt-2 flex items-center justify-between gap-2 border-t border-border-subtle pt-2">
            <span
              className={`font-mono text-[11px] tabular-nums ${
                overLimit ? "text-status-error" : "text-ink-secondary"
              }`}
            >
              {trimmedLen} / {MAX_QUESTION_CHARS}
            </span>

            <div className="flex items-center gap-2">
              {queueFull && (
                <span className="text-[11px] text-ink-secondary">Queue full ({maxQueued})</span>
              )}
              {streaming && (
                <Button variant="secondary" size="sm" onClick={onStop}>
                  <StopCircleIcon className="h-4 w-4 text-status-error" />
                  <span>Stop</span>
                </Button>
              )}
              <Button
                variant="primary"
                size="sm"
                disabled={!canSend}
                onClick={onSend}
                aria-label={streaming ? "Add to queue" : "Send question"}
              >
                <span>{streaming ? "Queue" : "Send"}</span>
                <ArrowUpIcon className="h-3.5 w-3.5" />
              </Button>
            </div>
          </div>
        </div>

        <p className="text-center font-mono text-[11px] text-ink-secondary">
          Answers are grounded in accessible hub documents with verifiable citations.
        </p>
      </div>
    </div>
  );
}
