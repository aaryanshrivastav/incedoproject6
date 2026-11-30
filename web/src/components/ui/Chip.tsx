import type { ButtonHTMLAttributes, ReactNode } from "react";
import { CloseIcon } from "../icons";

export interface ChipProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "citation" | "tag" | "neutral";
  active?: boolean;
  onRemove?: () => void;
  children: ReactNode;
}

export function Chip({
  variant = "neutral",
  active = false,
  onRemove,
  className = "",
  children,
  type = "button",
  ...rest
}: ChipProps) {
  const base =
    "inline-flex items-center gap-1 rounded-sm font-mono text-[11px] leading-none transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-focus";

  let colors = "border border-border-subtle bg-surface-1 text-ink-secondary hover:bg-surface-2";
  if (variant === "citation") {
    colors = active
      ? "border border-accent-primary bg-accent-primary text-accent-foreground px-1.5 py-0.5 font-medium"
      : "border border-accent-soft-border bg-accent-soft text-accent-primary hover:bg-accent-primary hover:text-accent-foreground px-1.5 py-0.5 font-medium";
  } else if (variant === "tag") {
    colors = active
      ? "border border-accent-primary bg-accent-soft text-accent-primary px-2 py-1"
      : "border border-border-subtle bg-surface-1 text-ink-primary px-2 py-1 hover:bg-surface-2";
  } else {
    colors = `${colors} px-2 py-1`;
  }

  if (onRemove) {
    return (
      <span className={`${base} ${colors} ${className}`}>
        <span>{children}</span>
        <button
          type="button"
          onClick={onRemove}
          aria-label="Remove"
          className="ml-0.5 rounded-sm p-0.5 hover:bg-surface-2 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent-focus"
        >
          <CloseIcon className="h-3 w-3" />
        </button>
      </span>
    );
  }

  return (
    <button type={type} className={`${base} ${colors} ${className}`} {...rest}>
      {children}
    </button>
  );
}
