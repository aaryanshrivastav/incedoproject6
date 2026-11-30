import type { ReactNode } from "react";

export interface CardProps {
  header?: ReactNode;
  footer?: ReactNode;
  surface?: "canvas" | "muted";
  className?: string;
  children: ReactNode;
}

export function Card({
  header,
  footer,
  surface = "canvas",
  className = "",
  children,
}: CardProps) {
  const bg = surface === "muted" ? "bg-surface-1" : "bg-canvas";
  return (
    <div className={`rounded border border-border-subtle ${bg} ${className}`}>
      {header && (
        <div className="border-b border-border-subtle px-3 py-2.5">{header}</div>
      )}
      <div className="p-3">{children}</div>
      {footer && (
        <div className="border-t border-border-subtle px-3 py-2">{footer}</div>
      )}
    </div>
  );
}
