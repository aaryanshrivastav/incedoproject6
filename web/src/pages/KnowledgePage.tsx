import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, ApiError, getStoredHubId, setStoredHubId, type DocumentItem } from "../api/client";
import { PlusIcon } from "../components/icons";
import { Banner } from "../components/ui/Banner";
import { Button } from "../components/ui/Button";
import { Skeleton } from "../components/ui/Skeleton";
import { APP_NAME } from "../config";
import { useAuth } from "../features/auth/AuthContext";
import { CreateHubDialog } from "../features/knowledge/CreateHubDialog";
import { DeleteDocumentDialog } from "../features/knowledge/DeleteDocumentDialog";
import { DocumentsTable } from "../features/knowledge/DocumentsTable";
import { EditAccessDrawer } from "../features/knowledge/EditAccessDrawer";
import { EmptyHubState } from "../features/knowledge/EmptyHubState";
import { UploadDropzone } from "../features/knowledge/UploadDropzone";
import { AppShell } from "../features/shell/AppShell";

export function KnowledgePage() {
  const { me, hasRole } = useAuth();
  const navigate = useNavigate();
  const queryClient = useQueryClient();

  const [activeHubId, setActiveHubId] = useState<string | null>(() => getStoredHubId());
  const [cursorStack, setCursorStack] = useState<string[]>([]);
  const [currentCursor, setCurrentCursor] = useState<string | null>(null);
  const [editingDoc, setEditingDoc] = useState<DocumentItem | null>(null);
  const [deletingDoc, setDeletingDoc] = useState<DocumentItem | null>(null);
  const [createHubOpen, setCreateHubOpen] = useState(false);

  const canEdit = hasRole("editor");
  const isAdmin = hasRole("admin");

  useEffect(() => {
    document.title = `Knowledge — ${APP_NAME}`;
  }, []);

  const hubsQuery = useQuery({
    queryKey: ["hubs"],
    queryFn: () => api.listHubs(),
  });

  const hubs = hubsQuery.data ?? [];
  const effectiveHubId =
    hubs.find((h) => h.id === activeHubId)?.id ?? hubs[0]?.id ?? null;

  useEffect(() => {
    if (effectiveHubId) setStoredHubId(effectiveHubId);
  }, [effectiveHubId]);

  const conversationsQuery = useQuery({
    queryKey: ["conversations", effectiveHubId],
    queryFn: () => api.listConversations(effectiveHubId!),
    enabled: Boolean(effectiveHubId),
  });

  const docsQuery = useQuery({
    queryKey: ["documents", effectiveHubId, currentCursor],
    queryFn: () => api.listDocuments(effectiveHubId!, { limit: 25, cursor: currentCursor }),
    enabled: Boolean(effectiveHubId),
  });

  const docs = docsQuery.data?.items ?? [];
  const nextCursor = docsQuery.data?.next_cursor ?? null;

  const refreshDocs = () => {
    void queryClient.invalidateQueries({ queryKey: ["documents", effectiveHubId] });
  };

  return (
    <AppShell
      hubs={hubs}
      hubsLoading={hubsQuery.isLoading}
      activeHubId={effectiveHubId}
      onSelectHub={(hid) => {
        setActiveHubId(hid);
        setStoredHubId(hid);
        setCursorStack([]);
        setCurrentCursor(null);
      }}
      conversations={conversationsQuery.data?.items ?? []}
      conversationsLoading={conversationsQuery.isLoading}
      onNewChat={() => navigate("/chat")}
      onSelectConversation={(cid) => navigate(`/chat/${cid}`)}
      rightPanel={
        <EditAccessDrawer
          document={editingDoc}
          onClose={() => setEditingDoc(null)}
          isAdmin={isAdmin}
          callerTags={me?.tags ?? []}
          onSaved={refreshDocs}
        />
      }
    >
      <div className="mx-auto max-w-5xl space-y-6 px-4 py-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-lg font-semibold text-ink-primary">Knowledge Repository</h1>
            <p className="text-xs text-ink-secondary">
              Indexed documents scoped to your active hub and ACL permissions.
            </p>
          </div>
          {isAdmin && (
            <Button variant="primary" size="sm" onClick={() => setCreateHubOpen(true)}>
              <PlusIcon className="h-3.5 w-3.5" />
              <span>Create Hub</span>
            </Button>
          )}
        </div>

        {canEdit && effectiveHubId && (
          <UploadDropzone
            hubId={effectiveHubId}
            isAdmin={isAdmin}
            callerTags={me?.tags ?? []}
            onUploaded={refreshDocs}
          />
        )}

        {docsQuery.isLoading ? (
          <Skeleton lines={5} />
        ) : docsQuery.isError ? (
          <Banner
            tone="error"
            title="Could not load documents"
            description={
              docsQuery.error instanceof ApiError
                ? docsQuery.error.message
                : "Failed to fetch documents."
            }
            requestId={docsQuery.error instanceof ApiError ? docsQuery.error.requestId : undefined}
          />
        ) : docs.length === 0 ? (
          <EmptyHubState canEdit={canEdit} />
        ) : (
          <DocumentsTable
            items={docs}
            canEdit={canEdit}
            onEditAccess={setEditingDoc}
            onDelete={setDeletingDoc}
            hasPrevious={cursorStack.length > 0}
            hasNext={Boolean(nextCursor)}
            onPrevious={() => {
              const prev = [...cursorStack];
              const last = prev.pop() ?? null;
              setCursorStack(prev);
              setCurrentCursor(last === "__ROOT__" ? null : last);
            }}
            onNext={() => {
              if (!nextCursor) return;
              setCursorStack((prev) => [...prev, currentCursor ?? "__ROOT__"]);
              setCurrentCursor(nextCursor);
            }}
          />
        )}
      </div>

      {effectiveHubId && (
        <DeleteDocumentDialog
          hubId={effectiveHubId}
          document={deletingDoc}
          onClose={() => setDeletingDoc(null)}
          onDeleted={refreshDocs}
        />
      )}

      <CreateHubDialog
        open={createHubOpen}
        onClose={() => setCreateHubOpen(false)}
        onCreated={(newHubId) => {
          setActiveHubId(newHubId);
          setStoredHubId(newHubId);
          void queryClient.invalidateQueries({ queryKey: ["hubs"] });
        }}
      />
    </AppShell>
  );
}
