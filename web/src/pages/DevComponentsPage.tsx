import { useState } from "react";
import { Avatar } from "../components/ui/Avatar";
import { Badge } from "../components/ui/Badge";
import { Banner } from "../components/ui/Banner";
import { BottomSheet } from "../components/ui/BottomSheet";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";
import { Chip } from "../components/ui/Chip";
import { Dialog } from "../components/ui/Dialog";
import { Drawer } from "../components/ui/Drawer";
import { IconButton } from "../components/ui/IconButton";
import { Input } from "../components/ui/Input";
import { Select } from "../components/ui/Select";
import { Skeleton } from "../components/ui/Skeleton";
import { Table } from "../components/ui/Table";
import { Tabs } from "../components/ui/Tabs";
import { Textarea } from "../components/ui/Textarea";
import { Tooltip } from "../components/ui/Tooltip";
import { PlusIcon, ThumbUpIcon } from "../components/icons";

export function DevComponentsPage() {
  const [dialogOpen, setDialogOpen] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [sheetOpen, setSheetOpen] = useState(false);
  const [activeTab, setActiveTab] = useState("chat");

  return (
    <main className="mx-auto max-w-5xl space-y-8 p-6">
      <header className="border-b border-border-subtle pb-4">
        <h1 className="text-xl font-semibold text-ink-primary">
          Component &amp; State Showcase (Dev Only)
        </h1>
        <p className="text-sm text-ink-secondary">
          Visual review of all UI primitives and required system states.
        </p>
      </header>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold text-ink-primary">Buttons &amp; Controls</h2>
        <Card className="flex flex-wrap items-center gap-3">
          <Button variant="primary">Default Primary</Button>
          <Button variant="primary" className="bg-accent-hover">
            Hover-like
          </Button>
          <Button variant="secondary" className="ring-2 ring-accent-focus ring-offset-1">
            Focus Ring
          </Button>
          <Button variant="primary" disabled>
            Disabled
          </Button>
          <Button variant="danger" size="sm">
            Danger
          </Button>
          <IconButton aria-label="Add item">
            <PlusIcon className="h-4 w-4" />
          </IconButton>
          <IconButton aria-label="Liked" active>
            <ThumbUpIcon className="h-4 w-4" />
          </IconButton>
          <Tooltip content="Admins only">
            <Button variant="secondary" disabled>
              Tooltip Target
            </Button>
          </Tooltip>
        </Card>
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold text-ink-primary">Chips, Badges, Avatar &amp; Tabs</h2>
        <Card className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Chip variant="citation">[1]</Chip>
            <Chip variant="citation" active>
              [2] Active
            </Chip>
            <Chip variant="tag" onRemove={() => undefined}>
              #policy
            </Chip>
            <Badge tone="neutral">Reader</Badge>
            <Badge tone="accent">Admin</Badge>
            <Badge tone="success">Created</Badge>
            <Badge tone="warning">Restricted</Badge>
            <Badge tone="error">Failed</Badge>
            <Avatar name="Dev User" />
          </div>
          <Tabs
            activeId={activeTab}
            onSelect={setActiveTab}
            items={[
              { id: "chat", label: "Chat" },
              { id: "knowledge", label: "Knowledge", badge: <Badge>12</Badge> },
            ]}
          />
        </Card>
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold text-ink-primary">Inputs, Select &amp; Table</h2>
        <Card className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <Input label="Hub Name" placeholder="Enter hub name" />
            <Input label="Error Input" error="Validation failed" defaultValue="invalid" />
            <Textarea label="Token Input" rows={2} placeholder="Paste JWT..." />
            <Select
              label="Scope"
              options={[
                { value: "hub", label: "This hub" },
                { value: "global", label: "All hubs (Admin)", disabled: true },
              ]}
            />
          </div>
          <Table
            caption="Sample documents"
            rowKey={(r) => r.id}
            rows={[{ id: "1", name: "Handbook", scope: "This hub", status: "Active" }]}
            columns={[
              { key: "name", header: "Document", render: (r) => r.name },
              { key: "scope", header: "Scope", render: (r) => r.scope },
              { key: "status", header: "Status", align: "right", render: (r) => r.status },
            ]}
          />
        </Card>
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold text-ink-primary">
          Required States (Loading, Error, Empty, Streaming, Refusal)
        </h2>
        <div className="grid gap-4 md:grid-cols-2">
          <Card header={<span className="text-xs font-medium">Loading (Skeleton)</span>}>
            <Skeleton lines={3} />
          </Card>
          <Card header={<span className="text-xs font-medium">Empty State</span>} surface="muted">
            <p className="text-sm text-ink-secondary">No documents indexed in this hub yet.</p>
          </Card>
          <Banner
            tone="error"
            title="Request failed"
            description="Generation timed out after 60s."
            requestId="req-showcase-001"
          />
          <Banner
            tone="info"
            title="Insufficient evidence"
            description="No relevant documents were found in your accessible knowledge base."
          />
          <Banner
            tone="offline"
            title="Working offline"
            description="Network connection lost. Actions paused until reconnected."
          />
          <Card
            header={
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium">Streaming (Provisional)</span>
                <Badge tone="accent">Streaming</Badge>
              </div>
            }
          >
            <p className="text-sm text-ink-secondary">
              Generating grounded synthesis from accessible context...
            </p>
          </Card>
        </div>
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold text-ink-primary">Overlays</h2>
        <div className="flex flex-wrap gap-2">
          <Button variant="secondary" onClick={() => setDialogOpen(true)}>
            Open Dialog
          </Button>
          <Button variant="secondary" onClick={() => setDrawerOpen(true)}>
            Open Drawer
          </Button>
          <Button variant="secondary" onClick={() => setSheetOpen(true)}>
            Open BottomSheet (mobile)
          </Button>
        </div>
      </section>

      <Dialog open={dialogOpen} onClose={() => setDialogOpen(false)} title="Create Hub">
        <Input label="Name" placeholder="engineering" />
      </Dialog>
      <Drawer open={drawerOpen} onClose={() => setDrawerOpen(false)} title="Source Evidence">
        <p className="text-sm text-ink-secondary">Verbatim chunk snippet preview.</p>
      </Drawer>
      <BottomSheet open={sheetOpen} onClose={() => setSheetOpen(false)} title="Source Evidence">
        <p className="text-sm text-ink-secondary">Mobile bottom sheet evidence preview.</p>
      </BottomSheet>
    </main>
  );
}
