import type { ReactNode } from "react";

export interface TabItem {
  id: string;
  label: string;
  badge?: ReactNode;
}

export interface TabsProps {
  items: TabItem[];
  activeId: string;
  onSelect: (id: string) => void;
  ariaLabel?: string;
}

export function Tabs({ items, activeId, onSelect, ariaLabel = "Navigation tabs" }: TabsProps) {
  return (
    <div role="tablist" aria-label={ariaLabel} className="flex items-center gap-4">
      {items.map((item) => {
        const selected = item.id === activeId;
        return (
          <button
            key={item.id}
            role="tab"
            type="button"
            aria-selected={selected}
            onClick={() => onSelect(item.id)}
            className={`inline-flex items-center gap-1.5 border-b-2 py-2 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-focus ${
              selected
                ? "border-accent-primary text-ink-primary"
                : "border-transparent text-ink-secondary hover:text-ink-primary"
            }`}
          >
            <span>{item.label}</span>
            {item.badge}
          </button>
        );
      })}
    </div>
  );
}
