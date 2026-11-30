import { useEffect, useReducer, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  api,
  ApiError,
  getStoredHubId,
  setStoredHubId,
  type CitationItem,
  type MessageItem,
} from "../api/client";
import { streamHubQuery } from "../api/sse";
import { SparklesIcon } from "../components/icons";
import { Badge } from "../components/ui/Badge";
import { Banner } from "../components/ui/Banner";
import { Chip } from "../components/ui/Chip";
import { Skeleton } from "../components/ui/Skeleton";
import { APP_NAME } from "../config";
import { useAuth } from "../features/auth/AuthContext";
import { ChatComposer } from "../features/chat/ChatComposer";
import { EmptyChatState } from "../features/chat/EmptyChatState";
import { FeedbackActions } from "../features/chat/FeedbackActions";
import { MarkdownAnswer } from "../features/chat/MarkdownAnswer";
import { RefusalCard } from "../features/chat/RefusalCard";
import { SourcePanel } from "../features/chat/SourcePanel";
import { INITIAL_STREAM_STATE, streamReducer } from "../features/chat/streamReducer";
import { AppShell } from "../features/shell/AppShell";

export function ChatPage() {
  const { conversationId } = useParams<{ conversationId?: string }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { signOut } = useAuth();

  const [activeHubId, setActiveHubId] = useState<string | null>(() => getStoredHubId());
  const [composerValue, setComposerValue] = useState("");
  const [cooldownSeconds, setCooldownSeconds] = useState(0);
  const [streamState, dispatch] = useReducer(streamReducer, INITIAL_STREAM_STATE);
  const [liveAnnouncement, setLiveAnnouncement] = useState("");

  const [panelCitations, setPanelCitations] = useState<CitationItem[]>([]);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [panelOpen, setPanelOpen] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    document.title = `Chat — ${APP_NAME}`;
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

  const detailQuery = useQuery({
    queryKey: ["conversation", conversationId],
    queryFn: () => api.getConversation(conversationId!),
    enabled: Boolean(conversationId),
  });

  // Countdown timer for 429 Retry-After
  useEffect(() => {
    if (cooldownSeconds <= 0) return;
    const timer = window.setTimeout(() => {
      setCooldownSeconds((s) => Math.max(0, s - 1));
    }, 1000);
    return () => window.clearTimeout(timer);
  }, [cooldownSeconds]);

  // Throttle aria-live updates to ~1s during streaming
  useEffect(() => {
    if (streamState.status !== "streaming") return;
    const timer = window.setInterval(() => {
      setLiveAnnouncement(streamState.provisionalText);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [streamState.status, streamState.provisionalText]);

  useEffect(() => {
    if (streamState.status === "completed" && streamState.finalResponse) {
      setLiveAnnouncement(streamState.finalResponse.answer);
    }
  }, [streamState.status, streamState.finalResponse]);

  const handleOpenCitation = (
    citations: CitationItem[],
    chunkId: string,
    triggerEl?: HTMLButtonElement,
  ) => {
    if (triggerEl) triggerRef.current = triggerEl;
    setPanelCitations(citations);
    setSelectedChunkId(chunkId);
    setPanelOpen(true);
  };

  const handleClosePanel = () => {
    setPanelOpen(false);
    triggerRef.current?.focus();
  };

  const handleSend = async (overrideQuestion?: string) => {
    const q = (overrideQuestion ?? composerValue).trim();
    if (!q || !effectiveHubId || streamState.status === "streaming") return;

    setComposerValue("");
    const controller = new AbortController();
    abortRef.current = controller;

    dispatch({
      type: "start",
      question: q,
      conversationId: conversationId ?? null,
    });

    try {
      await streamHubQuery({
        hubId: effectiveHubId,
        question: q,
        conversationId: conversationId ?? null,
        signal: controller.signal,
        onUnauthorized: () => {
          signOut();
          navigate("/signin", { replace: true });
        },
        onEvent: (ev) => {
          if (ev.type === "meta") {
            dispatch({
              type: "meta",
              conversationId: ev.conversation_id,
              contextChunkIds: ev.context_chunk_ids,
            });
          } else if (ev.type === "token") {
            dispatch({ type: "token", text: ev.text });
          } else if (ev.type === "final") {
            dispatch({ type: "final", response: ev.response });
            const finalCitations = ev.response.citations ?? [];
            if (finalCitations.length > 0) {
              setPanelCitations(finalCitations);
            }
            void queryClient.invalidateQueries({ queryKey: ["conversations", effectiveHubId] });
            void queryClient.invalidateQueries({
              queryKey: ["conversation", ev.response.conversation_id],
            });
            if (conversationId !== ev.response.conversation_id) {
              navigate(`/chat/${ev.response.conversation_id}`, { replace: true });
            }
          } else if (ev.type === "error") {
            dispatch({
              type: "error",
              error: {
                code: ev.code,
                message: ev.message,
                requestId: ev.request_id,
              },
            });
          }
        },
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        dispatch({ type: "abort" });
        return;
      }
      if (err instanceof ApiError) {
        if (err.status === 429) {
          setCooldownSeconds(err.retryAfterSeconds ?? 10);
        }
        dispatch({
          type: "error",
          error: {
            code: err.code,
            message: err.message,
            requestId: err.requestId,
          },
        });
      } else {
        dispatch({
          type: "error",
          error: {
            code: "internal_error",
            message: "Failed to stream answer.",
            requestId: "",
          },
        });
      }
    } finally {
      abortRef.current = null;
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
    dispatch({ type: "abort" });
  };

  const persistedMessages: MessageItem[] = detailQuery.data?.messages ?? [];
  const activeHubName = hubs.find((h) => h.id === effectiveHubId)?.name ?? null;

  const showStreamOverlay =
    streamState.status === "streaming" ||
    streamState.status === "stopped" ||
    streamState.status === "error" ||
    (streamState.status === "completed" &&
      !persistedMessages.some((m) => m.id === streamState.finalResponse?.message_id));

  const lastMessageCitations = (() => {
    if (panelCitations.length > 0) return panelCitations;
    const lastAsst = [...persistedMessages].reverse().find((m) => m.role === "assistant");
    return lastAsst?.citations ?? [];
  })();

  return (
    <AppShell
      hubs={hubs}
      hubsLoading={hubsQuery.isLoading}
      activeHubId={effectiveHubId}
      onSelectHub={(hid) => {
        setActiveHubId(hid);
        setStoredHubId(hid);
        dispatch({ type: "reset" });
        setPanelOpen(false);
        navigate("/chat");
      }}
      conversations={conversationsQuery.data?.items ?? []}
      conversationsLoading={conversationsQuery.isLoading}
      activeConversationId={conversationId}
      onNewChat={() => {
        dispatch({ type: "reset" });
        setPanelOpen(false);
        navigate("/chat");
      }}
      onSelectConversation={(cid) => {
        dispatch({ type: "reset" });
        navigate(`/chat/${cid}`);
      }}
      mobileSourceCount={lastMessageCitations.length}
      onOpenMobileSources={() => {
        if (lastMessageCitations.length > 0) {
          handleOpenCitation(lastMessageCitations, lastMessageCitations[0]!.chunk_id);
        }
      }}
      rightPanel={
        <SourcePanel
          open={panelOpen}
          onClose={handleClosePanel}
          citations={panelCitations}
          selectedChunkId={selectedChunkId}
          onSelectChunk={setSelectedChunkId}
        />
      }
    >
      <div className="flex h-full flex-col">
        <div className="flex-1 overflow-y-auto px-4 py-6">
          <div className="mx-auto max-w-3xl space-y-6">
            {detailQuery.isLoading && conversationId && <Skeleton lines={5} />}

            {detailQuery.isError && (
              <Banner
                tone="error"
                title="Could not load conversation"
                description={
                  detailQuery.error instanceof ApiError
                    ? detailQuery.error.message
                    : "Conversation may not exist or you no longer have access."
                }
                requestId={
                  detailQuery.error instanceof ApiError ? detailQuery.error.requestId : undefined
                }
              />
            )}

            {!conversationId && persistedMessages.length === 0 && !showStreamOverlay && (
              <EmptyChatState
                hubName={activeHubName}
                onSelectPrompt={(prompt) => void handleSend(prompt)}
              />
            )}

            {persistedMessages.map((msg) =>
              msg.role === "user" ? (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-xl rounded border border-border-subtle bg-surface-1 px-4 py-2.5 text-sm text-ink-primary">
                    {msg.content}
                  </div>
                </div>
              ) : (
                <article key={msg.id} className="space-y-3 border-b border-border-subtle pb-5">
                  <div className="flex items-center gap-2">
                    <span className="flex h-6 w-6 items-center justify-center rounded-sm bg-accent-primary text-accent-foreground">
                      <SparklesIcon className="h-3.5 w-3.5" />
                    </span>
                    <span className="text-sm font-semibold text-ink-primary">
                      Synthesis Engine
                    </span>
                    {msg.prompt_version && <Badge>v{msg.prompt_version}</Badge>}
                  </div>

                  {msg.citations && msg.citations.length === 0 && msg.content.startsWith("I cannot answer") ? (
                    <RefusalCard reason={null} answer={msg.content} />
                  ) : (
                    <MarkdownAnswer
                      text={msg.content}
                      citations={msg.citations ?? []}
                      activeChunkId={selectedChunkId}
                      onSelectCitation={(cid, el) =>
                        handleOpenCitation(msg.citations ?? [], cid, el)
                      }
                    />
                  )}

                  {msg.citations && msg.citations.length > 0 && (
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {msg.citations.map((cit, idx) => (
                        <Chip
                          key={cit.chunk_id}
                          variant="citation"
                          active={selectedChunkId === cit.chunk_id && panelOpen}
                          onClick={(e) =>
                            handleOpenCitation(msg.citations ?? [], cit.chunk_id, e.currentTarget)
                          }
                        >
                          [{idx + 1}] {cit.document_title}
                          {cit.page !== null && cit.page !== undefined ? ` · p.${cit.page}` : ""}
                        </Chip>
                      ))}
                    </div>
                  )}

                  <FeedbackActions messageId={msg.id} answerText={msg.content} />
                </article>
              ),
            )}

            {showStreamOverlay && (
              <div className="space-y-4">
                <div className="flex justify-end">
                  <div className="max-w-xl rounded border border-border-subtle bg-surface-1 px-4 py-2.5 text-sm text-ink-primary">
                    {streamState.question}
                  </div>
                </div>

                {streamState.status === "error" && streamState.error ? (
                  <Banner
                    tone="error"
                    title="Synthesis failed"
                    description={streamState.error.message}
                    requestId={streamState.error.requestId || undefined}
                  />
                ) : streamState.finalResponse?.refusal ? (
                  <RefusalCard
                    reason={streamState.finalResponse.refusal_reason}
                    answer={streamState.finalResponse.answer}
                  />
                ) : (
                  <article className="space-y-3 border-b border-border-subtle pb-5">
                    <div className="flex items-center gap-2">
                      <span className="flex h-6 w-6 items-center justify-center rounded-sm bg-accent-primary text-accent-foreground">
                        <SparklesIcon className="h-3.5 w-3.5" />
                      </span>
                      <span className="text-sm font-semibold text-ink-primary">
                        Synthesis Engine
                      </span>
                      {streamState.status === "streaming" && (
                        <Badge tone="accent">Streaming (provisional)</Badge>
                      )}
                      {streamState.status === "stopped" && <Badge tone="warning">Stopped</Badge>}
                    </div>

                    <MarkdownAnswer
                      text={
                        streamState.finalResponse
                          ? streamState.finalResponse.answer
                          : streamState.provisionalText || "Retrieving accessible context..."
                      }
                      streaming={streamState.status === "streaming"}
                      contextChunkIds={streamState.contextChunkIds}
                      citations={streamState.finalResponse?.citations ?? []}
                      activeChunkId={selectedChunkId}
                      onSelectCitation={(cid, el) => {
                        const cits = streamState.finalResponse?.citations ?? [];
                        if (cits.length > 0) handleOpenCitation(cits, cid, el);
                      }}
                    />

                    {streamState.finalResponse && (
                      <FeedbackActions
                        messageId={streamState.finalResponse.message_id}
                        answerText={streamState.finalResponse.answer}
                      />
                    )}
                  </article>
                )}
              </div>
            )}

            <div className="sr-only" aria-live="polite">
              {liveAnnouncement}
            </div>
          </div>
        </div>

        <ChatComposer
          value={composerValue}
          onChange={setComposerValue}
          onSend={() => void handleSend()}
          onStop={handleStop}
          streaming={streamState.status === "streaming"}
          disabled={!effectiveHubId}
          cooldownSeconds={cooldownSeconds}
        />
      </div>
    </AppShell>
  );
}
