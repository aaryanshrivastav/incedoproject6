import type { ButtonHTMLAttributes, ReactNode } from "react";

export interface IconButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  "aria-label": string;
  active?: boolean;
  size?: "sm" | "md";
  children: ReactNode;
}

export function IconButton({
  active = false,
  size = "md",
  className = "",
  type = "button",
  children,
  ...rest
}: IconButtonProps) {
  const dims = size === "sm" ? "h-7 w-7" : "h-8 w-8";
  const stateClass = active
    ? "bg-accent-soft text-accent-primary border-accent-soft-border"
    : "bg-transparent text-ink-secondary border-transparent hover:bg-surface-2 hover:text-ink-primary";

  return (
    <button
      type={type}
      className={`inline-flex items-center justify-center rounded-sm border transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-focus focus-visible:ring-offset-1 disabled:cursor-not-allowed disabled:opacity-40 ${dims} ${stateClass} ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}
