import { useEffect, useId, useRef, type ReactNode } from "react";
import { CloseIcon } from "../icons";
import { IconButton } from "./IconButton";

export interface DrawerProps {
  open: boolean;
  onClose: () => void;
  title: ReactNode;
  ariaLabel?: string;
  children: ReactNode;
  footer?: ReactNode;
}

const FOCUSABLE =
  'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function Drawer({
  open,
  onClose,
  title,
  ariaLabel,
  children,
  footer,
}: DrawerProps) {
  const titleId = useId();
  const panelRef = useRef<HTMLElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;
    previousFocusRef.current = document.activeElement as HTMLElement | null;

    const panel = panelRef.current;
    if (panel) {
      const first = panel.querySelector<HTMLElement>(FOCUSABLE);
      (first ?? panel).focus();
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key === "Tab" && panel) {
        const items = Array.from(panel.querySelectorAll<HTMLElement>(FOCUSABLE));
        if (items.length === 0) return;
        const first = items[0]!;
        const last = items[items.length - 1]!;
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      previousFocusRef.current?.focus();
    };
  }, [open, onClose]);

  if (!open) return null;

  return (
    <aside
      ref={panelRef}
      role="dialog"
      aria-modal="true"
      aria-labelledby={ariaLabel ? undefined : titleId}
      aria-label={ariaLabel}
      tabIndex={-1}
      className="fixed inset-y-0 right-0 z-40 flex w-full max-w-sm flex-col border-l border-border-subtle bg-canvas shadow-keyline focus:outline-none xl:static xl:z-auto xl:w-inspector xl:max-w-none xl:shadow-none"
    >
      <div className="flex items-center justify-between border-b border-border-subtle px-4 py-3">
        <div id={titleId} className="flex items-center gap-2 text-sm font-semibold text-ink-primary">
          {title}
        </div>
        <IconButton aria-label="Close panel" size="sm" onClick={onClose}>
          <CloseIcon className="h-4 w-4" />
        </IconButton>
      </div>
      <div className="flex-1 overflow-y-auto p-4">{children}</div>
      {footer && (
        <div className="flex items-center justify-end gap-2 border-t border-border-subtle bg-surface-1 px-4 py-3">
          {footer}
        </div>
      )}
    </aside>
  );
}
