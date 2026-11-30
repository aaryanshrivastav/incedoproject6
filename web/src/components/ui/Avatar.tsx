export interface AvatarProps {
  name: string;
  size?: "sm" | "md";
}

function getInitials(name: string): string {
  const parts = name.trim().split(/[\s._-]+/).filter(Boolean);
  if (parts.length === 0) return "U";
  if (parts.length === 1) return parts[0]!.slice(0, 2).toUpperCase();
  return `${parts[0]![0]}${parts[1]![0]}`.toUpperCase();
}

export function Avatar({ name, size = "md" }: AvatarProps) {
  const dims = size === "sm" ? "h-6 w-6 text-[10px]" : "h-7 w-7 text-xs";
  return (
    <span
      aria-hidden="true"
      className={`inline-flex shrink-0 items-center justify-center rounded-sm bg-accent-primary font-mono font-semibold text-accent-foreground ${dims}`}
    >
      {getInitials(name)}
    </span>
  );
}
