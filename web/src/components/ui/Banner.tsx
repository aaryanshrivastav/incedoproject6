import { useState, type ReactNode } from "react";
import { AlertTriangleIcon, CheckIcon, CopyIcon, SparklesIcon, WifiOffIcon } from "../icons";
import { Button } from "./Button";

export type BannerTone = "error" | "warning" | "info" | "offline";

export interface BannerProps {
  tone?: BannerTone;
  title: string;
  description?: string;
  requestId?: string;
  action?: ReactNode;
  className?: string;
}

const TONE_MAP: Record<BannerTone, string> = {
  error: "border-status-error-border bg-status-error-bg text-ink-primary",
  warning: "border-status-warning-border bg-status-warning-bg text-ink-primary",
  info: "border-border-subtle bg-surface-1 text-ink-primary",
  offline: "border-border-subtle bg-surface-2 text-ink-primary",
};

export function Banner({
  tone = "info",
  title,
  description,
  requestId,
  action,
  className = "",
}: BannerProps) {
  const [copied, setCopied] = useState(false);

  const Icon =
    tone === "offline"
      ? WifiOffIcon
      : tone === "error" || tone === "warning"
        ? AlertTriangleIcon
        : SparklesIcon;

  const iconColor =
    tone === "error"
      ? "text-status-error"
      : tone === "warning"
        ? "text-status-warning"
        : "text-accent-primary";

  const copyId = async () => {
    if (!requestId) return;
    try {
      await navigator.clipboard.writeText(requestId);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard may be unavailable in non-secure test contexts
    }
  };

  return (
    <div
      role={tone === "error" ? "alert" : "status"}
      className={`rounded border p-3 ${TONE_MAP[tone]} ${className}`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${iconColor}`} />
          <div className="space-y-1">
            <p className="text-sm font-medium text-ink-primary">{title}</p>
            {description && <p className="text-xs text-ink-secondary">{description}</p>}
            {requestId && (
              <div className="flex items-center gap-2 pt-1">
                <span className="font-mono text-[11px] text-ink-secondary">
                  REQ_ID: {requestId}
                </span>
                <Button variant="ghost" size="sm" onClick={copyId} className="h-6 px-1.5 text-[11px]">
                  {copied ? <CheckIcon className="h-3 w-3" /> : <CopyIcon className="h-3 w-3" />}
                  {copied ? "Copied" : "Copy ID"}
                </Button>
              </div>
            )}
          </div>
        </div>
        {action && <div className="shrink-0">{action}</div>}
      </div>
    </div>
  );
}
