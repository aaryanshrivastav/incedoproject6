import { useState } from "react";
import { api } from "../../api/client";
import { CheckIcon, CopyIcon, ThumbDownIcon, ThumbUpIcon } from "../../components/icons";
import { Button } from "../../components/ui/Button";
import { IconButton } from "../../components/ui/IconButton";
import { Textarea } from "../../components/ui/Textarea";

export interface FeedbackActionsProps {
  messageId: string;
  answerText: string;
}

export function FeedbackActions({ messageId, answerText }: FeedbackActionsProps) {
  const [rating, setRating] = useState<"up" | "down" | null>(null);
  const [showComment, setShowComment] = useState(false);
  const [comment, setComment] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [saving, setSaving] = useState(false);

  const submit = async (nextRating: "up" | "down", nextComment?: string) => {
    const prev = rating;
    setRating(nextRating);
    setError(null);
    setSaving(true);
    try {
      await api.submitFeedback({
        message_id: messageId,
        rating: nextRating,
        comment: nextComment?.trim() ? nextComment.trim() : null,
      });
      if (nextRating === "up") {
        setShowComment(false);
      } else if (nextComment !== undefined) {
        setShowComment(false);
      }
    } catch {
      setRating(prev);
      setError("Could not save feedback.");
    } finally {
      setSaving(false);
    }
  };

  const copyAnswer = async () => {
    try {
      await navigator.clipboard.writeText(answerText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard failures in restricted environments
    }
  };

  return (
    <div className="space-y-2 pt-2">
      <div className="flex items-center gap-1.5">
        <IconButton
          aria-label="Thumbs up"
          aria-pressed={rating === "up"}
          active={rating === "up"}
          size="sm"
          disabled={saving}
          onClick={() => submit("up")}
        >
          <ThumbUpIcon className="h-3.5 w-3.5" />
        </IconButton>
        <IconButton
          aria-label="Thumbs down"
          aria-pressed={rating === "down"}
          active={rating === "down"}
          size="sm"
          disabled={saving}
          onClick={() => {
            setShowComment(true);
            void submit("down");
          }}
        >
          <ThumbDownIcon className="h-3.5 w-3.5" />
        </IconButton>
        <IconButton aria-label="Copy answer" size="sm" onClick={copyAnswer}>
          {copied ? <CheckIcon className="h-3.5 w-3.5" /> : <CopyIcon className="h-3.5 w-3.5" />}
        </IconButton>
        {error && (
          <span role="alert" className="ml-2 text-xs text-status-error">
            {error}
          </span>
        )}
      </div>

      {showComment && rating === "down" && (
        <div className="max-w-md space-y-2 rounded border border-border-subtle bg-surface-1 p-2.5">
          <Textarea
            label="Optional feedback note"
            rows={2}
            maxLength={1000}
            value={comment}
            onChange={(e) => setComment(e.target.value)}
            placeholder="What was inaccurate or missing?"
          />
          <div className="flex justify-end gap-2">
            <Button variant="ghost" size="sm" onClick={() => setShowComment(false)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={saving}
              onClick={() => submit("down", comment)}
            >
              Submit note
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
