import type { ReactNode } from "react";

export type BadgeTone = "neutral" | "accent" | "success" | "warning" | "error" | "info";

export interface BadgeProps {
  tone?: BadgeTone;
  mono?: boolean;
  className?: string;
  children: ReactNode;
}

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral: "border-border-subtle bg-surface-1 text-ink-secondary",
  accent: "border-accent-soft-border bg-accent-soft text-accent-primary",
  success: "border-status-success-border bg-status-success-bg text-status-success",
  warning: "border-status-warning-border bg-status-warning-bg text-status-warning",
  error: "border-status-error-border bg-status-error-bg text-status-error",
  info: "border-status-info-border bg-status-info-bg text-status-info",
};

export function Badge({
  tone = "neutral",
  mono = true,
  className = "",
  children,
}: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 text-[11px] font-medium leading-tight ${mono ? "font-mono" : "font-sans"} ${TONE_CLASSES[tone]} ${className}`}
    >
      {children}
    </span>
  );
}
