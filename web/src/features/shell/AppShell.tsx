import { useMemo, useState, type ReactNode } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { chatPathFor, type ConversationSummary, type HubItem } from "../../api/client";
import {
  BookOpenIcon,
  ChatBubbleIcon,
  LogOutIcon,
  LogoMarkIcon,
  MenuIcon,
  PlusIcon,
} from "../../components/icons";
import { Avatar } from "../../components/ui/Avatar";
import { Badge } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { IconButton } from "../../components/ui/IconButton";
import { Select } from "../../components/ui/Select";
import { Skeleton } from "../../components/ui/Skeleton";
import { Tabs } from "../../components/ui/Tabs";
import { APP_NAME, GUEST_USER_PREFIX } from "../../config";
import { useAuth } from "../auth/AuthContext";
import { ConversationRow } from "./ConversationRow";
import { OfflineBanner } from "./OfflineBanner";

export interface AppShellProps {
  hubs: HubItem[];
  hubsLoading?: boolean;
  activeHubId: string | null;
  onSelectHub: (hubId: string) => void;
  conversations: ConversationSummary[];
  conversationsLoading?: boolean;
  activeConversationId?: string | null;
  onNewChat: () => void;
  onSelectConversation: (conversationId: string) => void;
  /** Renames a conversation; omit to hide the rename control. Rejects on failure. */
  onRenameConversation?: (conversationId: string, title: string) => Promise<void>;
  rightPanel?: ReactNode;
  mobileSourceCount?: number;
  onOpenMobileSources?: () => void;
  children: ReactNode;
}

function groupConversations(
  items: ConversationSummary[],
): Array<{ label: string; items: ConversationSummary[] }> {
  const now = new Date();
  const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const yesterdayStart = todayStart - 86_400_000;

  const today: ConversationSummary[] = [];
  const yesterday: ConversationSummary[] = [];
  const earlier: ConversationSummary[] = [];

  for (const c of items) {
    const ts = new Date(c.updated_at).getTime();
    if (ts >= todayStart) {
      today.push(c);
    } else if (ts >= yesterdayStart) {
      yesterday.push(c);
    } else {
      earlier.push(c);
    }
  }

  return [
    { label: "TODAY", items: today },
    { label: "YESTERDAY", items: yesterday },
    { label: "EARLIER", items: earlier },
  ].filter((g) => g.items.length > 0);
}

export function AppShell({
  hubs,
  hubsLoading = false,
  activeHubId,
  onSelectHub,
  conversations,
  conversationsLoading = false,
  activeConversationId,
  onNewChat,
  onSelectConversation,
  onRenameConversation,
  rightPanel,
  mobileSourceCount = 0,
  onOpenMobileSources,
  children,
}: AppShellProps) {
  const { me, signOut } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const activeTab = location.pathname.startsWith("/knowledge") ? "knowledge" : "chat";
  const activeHub = hubs.find((h) => h.id === activeHubId) ?? hubs[0] ?? null;
  const grouped = useMemo(() => groupConversations(conversations), [conversations]);
  const primaryRole = me?.roles?.[0] ?? "reader";
  // A guest has exactly one private hub, so there is nothing to switch between.
  const isGuest = me?.user_id.startsWith(GUEST_USER_PREFIX) ?? false;
  // Show a friendly name, never the raw user id: "Guest", the Google first name, or "Account".
  const accountLabel = isGuest ? "Guest" : (me?.display_name ?? "Account");

  const sidebarContent = (
    <div className="flex h-full flex-col bg-surface-1">
      <div className="flex h-12 items-center justify-between border-b border-border-subtle px-3">
        <div className="flex items-center gap-2">
          <span className="flex h-6 w-6 items-center justify-center rounded-sm bg-accent-primary text-accent-foreground">
            <LogoMarkIcon className="h-3.5 w-3.5" />
          </span>
          <span className="font-mono text-xs font-semibold uppercase tracking-wide text-ink-primary">
            {APP_NAME}
          </span>
        </div>
      </div>

      {!isGuest && (
      <div className="border-b border-border-subtle p-3">
        {hubsLoading ? (
          <Skeleton lines={1} />
        ) : (
          <Select
            aria-label="Active hub"
            value={activeHub?.id ?? ""}
            onChange={(e) => {
              onSelectHub(e.target.value);
              setMobileNavOpen(false);
            }}
            options={
              hubs.length > 0
                ? hubs.map((h) => ({ value: h.id, label: h.name }))
                : [{ value: "", label: "No accessible hubs", disabled: true }]
            }
          />
        )}
      </div>
      )}

      <nav aria-label="Workspace sections" className="space-y-1 border-b border-border-subtle p-2">
        <button
          type="button"
          onClick={() => {
            navigate(chatPathFor(activeHub?.id));
            setMobileNavOpen(false);
          }}
          className={`flex w-full items-center gap-2 rounded px-2.5 py-1.5 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-focus ${
            activeTab === "chat"
              ? "bg-accent-primary text-accent-foreground"
              : "text-ink-primary hover:bg-surface-2"
          }`}
        >
          <ChatBubbleIcon className="h-4 w-4" />
          <span>Chat</span>
        </button>
        <button
          type="button"
          onClick={() => {
            navigate("/knowledge");
            setMobileNavOpen(false);
          }}
          className={`flex w-full items-center gap-2 rounded px-2.5 py-1.5 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-focus ${
            activeTab === "knowledge"
              ? "bg-accent-primary text-accent-foreground"
              : "text-ink-primary hover:bg-surface-2"
          }`}
        >
          <BookOpenIcon className="h-4 w-4" />
          <span>Knowledge</span>
        </button>
      </nav>

      <div className="flex items-center justify-between px-3 py-2.5">
        <Button
          variant="secondary"
          size="sm"
          onClick={() => {
            onNewChat();
            setMobileNavOpen(false);
          }}
          className="w-full justify-start"
        >
          <PlusIcon className="h-3.5 w-3.5" />
          <span>New chat</span>
        </Button>
      </div>

      <div className="flex-1 overflow-y-auto px-2 pb-3">
        {conversationsLoading ? (
          <div className="px-2 py-2">
            <Skeleton lines={4} />
          </div>
        ) : grouped.length === 0 ? (
          <p className="px-2.5 py-2 text-xs text-ink-secondary">No conversations yet.</p>
        ) : (
          <div className="space-y-4">
            {grouped.map((group) => (
              <div key={group.label}>
                <p className="px-2.5 pb-1 font-mono text-[10px] font-medium uppercase tracking-wider text-ink-secondary">
                  {group.label}
                </p>
                <ul className="space-y-0.5">
                  {group.items.map((conv) => {
                    const isActive = conv.id === activeConversationId;
                    return (
                      <li key={conv.id}>
                        <ConversationRow
                          conversation={conv}
                          isActive={isActive}
                          onSelect={() => {
                            onSelectConversation(conv.id);
                            setMobileNavOpen(false);
                          }}
                          onRename={
                            onRenameConversation
                              ? (title) => onRenameConversation(conv.id, title)
                              : undefined
                          }
                        />
                      </li>
                    );
                  })}
                </ul>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="flex items-center justify-between border-t border-border-subtle p-3">
        <div className="flex min-w-0 items-center gap-2">
          <Avatar name={accountLabel} size="sm" />
          <div className="min-w-0">
            <p className="truncate text-xs font-medium text-ink-primary">{accountLabel}</p>
            {!isGuest && (
              <Badge tone={primaryRole === "admin" ? "accent" : "neutral"} className="mt-0.5">
                {primaryRole}
              </Badge>
            )}
          </div>
        </div>
        <IconButton
          aria-label="Sign out"
          size="sm"
          onClick={() => {
            signOut();
            navigate("/signin", { replace: true });
          }}
        >
          <LogOutIcon className="h-4 w-4" />
        </IconButton>
      </div>
    </div>
  );

  // `relative` keeps absolutely positioned descendants (the sr-only live regions) inside this
  // clipped box. Without it they anchor to the page, and a long chat leaves blank scroll space
  // below the screen.
  return (
    <div className="relative flex h-screen flex-col overflow-hidden bg-canvas">
      <div className="flex min-h-0 flex-1">
        {/* Desktop sidebar */}
        <aside
          aria-label="Navigation sidebar"
          className="hidden w-sidebar-conv shrink-0 border-r border-border-subtle xl:block"
        >
          {sidebarContent}
        </aside>

        {/* Tablet/mobile slide-over sidebar */}
        {mobileNavOpen && (
          <div className="fixed inset-0 z-40 flex xl:hidden">
            <div className="w-sidebar-conv border-r border-border-subtle bg-surface-1 shadow-keyline">
              {sidebarContent}
            </div>
            <button
              type="button"
              aria-label="Close navigation menu"
              className="flex-1 bg-surface-dark/40"
              onClick={() => setMobileNavOpen(false)}
            />
          </div>
        )}

        {/* Main workspace column */}
        <div className="flex min-w-0 flex-1 flex-col">
          <header className="flex h-12 shrink-0 items-center justify-between border-b border-border-subtle px-4">
            <div className="flex items-center gap-3">
              <div className="xl:hidden">
                <IconButton
                  aria-label="Open navigation menu"
                  size="sm"
                  onClick={() => setMobileNavOpen(true)}
                >
                  <MenuIcon className="h-4 w-4" />
                </IconButton>
              </div>
              <span className="text-sm font-semibold text-ink-primary">
                {activeHub?.name ?? APP_NAME}
              </span>
              <div className="hidden sm:block">
                <Tabs
                  activeId={activeTab}
                  onSelect={(id) => navigate(id === "knowledge" ? "/knowledge" : chatPathFor(activeHub?.id))}
                  items={[
                    { id: "chat", label: "Chat" },
                    { id: "knowledge", label: "Knowledge" },
                  ]}
                />
              </div>
            </div>

            {onOpenMobileSources && mobileSourceCount > 0 && (
              <div className="xl:hidden">
                <Button variant="secondary" size="sm" onClick={onOpenMobileSources}>
                  Sources ({mobileSourceCount})
                </Button>
              </div>
            )}
          </header>

          <OfflineBanner />

          <div className="flex min-h-0 flex-1">
            <main className="min-w-0 flex-1 overflow-y-auto">{children}</main>
            {rightPanel}
          </div>
        </div>
      </div>

      {/* Mobile bottom navigation */}
      <nav
        aria-label="Mobile navigation"
        className="flex h-12 shrink-0 items-center justify-around border-t border-border-subtle bg-canvas sm:hidden"
      >
        <button
          type="button"
          onClick={() => navigate(chatPathFor(activeHub?.id))}
          className={`flex flex-col items-center gap-0.5 text-[11px] font-medium ${
            activeTab === "chat" ? "text-accent-primary" : "text-ink-secondary"
          }`}
        >
          <ChatBubbleIcon className="h-4 w-4" />
          <span>Ask</span>
        </button>
        {onOpenMobileSources && (
          <button
            type="button"
            disabled={mobileSourceCount === 0}
            onClick={onOpenMobileSources}
            className="flex flex-col items-center gap-0.5 text-[11px] font-medium text-ink-secondary disabled:opacity-40"
          >
            <BookOpenIcon className="h-4 w-4" />
            <span>Sources ({mobileSourceCount})</span>
          </button>
        )}
        <button
          type="button"
          onClick={() => navigate("/knowledge")}
          className={`flex flex-col items-center gap-0.5 text-[11px] font-medium ${
            activeTab === "knowledge" ? "text-accent-primary" : "text-ink-secondary"
          }`}
        >
          <BookOpenIcon className="h-4 w-4" />
          <span>Knowledge</span>
        </button>
      </nav>
    </div>
  );
}
