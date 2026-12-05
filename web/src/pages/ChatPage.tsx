import { Fragment, useEffect, useLayoutEffect, useReducer, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  api,
  ApiError,
  getStoredHubId,
  setLastConversationId,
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
import { QueuePanel } from "../features/chat/QueuePanel";
import {
  clearHubQueues,
  loadQueue,
  MAX_QUEUED_MESSAGES,
  newQueueId,
  saveQueue,
  type QueuedMessage,
  type QueueScope,
} from "../features/chat/queueStorage";
import {
  INITIAL_STREAM_STATE,
  streamReducer,
  type StreamErrorInfo,
} from "../features/chat/streamReducer";
import { AppShell } from "../features/shell/AppShell";

/** A question that got no answer (it failed or was stopped); kept on screen for this visit only. */
interface UnansweredTurn {
  id: string;
  question: string;
  /** How many saved messages existed when it happened, to show it in the right place. */
  afterCount: number;
  kind: "error" | "stopped";
  partialText: string;
  error: StreamErrorInfo | null;
}

export function ChatPage() {
  const { conversationId } = useParams<{ conversationId?: string }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { me, signOut } = useAuth();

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

  // Message queue: every question goes through it. `queue` holds the waiting questions plus
  // the one being answered (`activeId`) until its answer arrives, mirrored in sessionStorage.
  const [queue, setQueue] = useState<QueuedMessage[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [paused, setPaused] = useState(false);
  const [awaitingRefresh, setAwaitingRefresh] = useState(false);
  const [unansweredTurns, setUnansweredTurns] = useState<UnansweredTurn[]>([]);
  const queueRef = useRef<QueuedMessage[]>([]);
  const scopeRef = useRef<QueueScope | null>(null);
  const suspendRef = useRef(false);
  const stopRef = useRef(false);
  const migrateRef = useRef(false);
  const streamStateRef = useRef(INITIAL_STREAM_STATE);
  const persistedCountRef = useRef(0);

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

  const userId = me?.user_id ?? null;
  const queueScope: QueueScope | null =
    userId && effectiveHubId
      ? { userId, hubId: effectiveHubId, conversationKey: conversationId ?? "new" }
      : null;
  const queueScopeKey = queueScope
    ? `${queueScope.userId}:${queueScope.hubId}:${queueScope.conversationKey}`
    : null;
  streamStateRef.current = streamState;

  // Remember the open conversation so Chat -> Knowledge -> Chat resumes it.
  useEffect(() => {
    if (effectiveHubId && conversationId) setLastConversationId(effectiveHubId, conversationId);
  }, [effectiveHubId, conversationId]);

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

  // A remembered conversation that no longer exists (or is no longer ours) is forgotten.
  const detailNotFound =
    detailQuery.error instanceof ApiError && detailQuery.error.status === 404;
  useEffect(() => {
    if (!detailNotFound || !effectiveHubId) return;
    setLastConversationId(effectiveHubId, null);
    navigate("/chat", { replace: true });
  }, [detailNotFound, effectiveHubId, navigate]);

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

  /** Replace the queue (state, ref and sessionStorage together). */
  const commitQueue = (next: QueuedMessage[]) => {
    queueRef.current = next;
    setQueue(next);
    if (scopeRef.current) saveQueue(scopeRef.current, next);
  };

  // Load the queue for the open conversation. After a reload, or on returning to a conversation,
  // a non-empty queue is paused until the user resumes it; the move from a new chat to its real
  // conversation (first answer) keeps running.
  useLayoutEffect(() => {
    scopeRef.current = queueScope;
    const loaded = queueScope ? loadQueue(queueScope) : [];
    queueRef.current = loaded;
    setQueue(loaded);
    setActiveId(null);
    setPaused(!migrateRef.current && loaded.length > 0);
    if (!migrateRef.current) setUnansweredTurns([]);
    migrateRef.current = false;
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the scope's identity
  }, [queueScopeKey]);

  /** Stop the in-flight request without losing its question: it stays queued, paused. */
  const suspendStream = () => {
    if (!abortRef.current) return;
    suspendRef.current = true;
    abortRef.current.abort();
    dispatch({ type: "reset" });
  };

  // Leaving the page cancels the in-flight request; its question stays in the stored queue.
  useEffect(
    () => () => {
      suspendRef.current = true;
      abortRef.current?.abort();
    },
    [],
  );

  // A reload or tab close makes the browser kill the open request, which would otherwise look
  // like a failed answer and drop the question. Mark it as an interruption first, so the
  // question stays stored and comes back (paused) after the reload.
  useEffect(() => {
    const markInterrupted = () => {
      suspendRef.current = true;
    };
    window.addEventListener("beforeunload", markInterrupted);
    window.addEventListener("pagehide", markInterrupted);
    return () => {
      window.removeEventListener("beforeunload", markInterrupted);
      window.removeEventListener("pagehide", markInterrupted);
    };
  }, []);

  const removeFromQueue = (id: string) => commitQueue(queueRef.current.filter((m) => m.id !== id));

  const addUnanswered = (
    question: string,
    kind: UnansweredTurn["kind"],
    error: StreamErrorInfo | null,
    partialText: string,
  ) =>
    setUnansweredTurns((turns) => [
      ...turns,
      {
        id: newQueueId(),
        question,
        afterCount: persistedCountRef.current,
        kind,
        partialText,
        error,
      },
    ]);

  const runQueuedMessage = async (item: QueuedMessage) => {
    if (!effectiveHubId) return;
    suspendRef.current = false;
    stopRef.current = false;
    setActiveId(item.id);
    const controller = new AbortController();
    abortRef.current = controller;
    const scopeAtStart = scopeRef.current;

    dispatch({ type: "start", question: item.text, conversationId: conversationId ?? null });

    let answered = false;
    let failure: StreamErrorInfo | null = null;
    let aborted = false;

    try {
      await streamHubQuery({
        hubId: effectiveHubId,
        question: item.text,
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
              streamMode: ev.stream_mode,
            });
          } else if (ev.type === "status") {
            dispatch({ type: "status", stage: ev.stage });
          } else if (ev.type === "token") {
            dispatch({ type: "token", text: ev.text });
          } else if (ev.type === "final") {
            answered = true;
            dispatch({ type: "final", response: ev.response });
            const finalCitations = ev.response.citations ?? [];
            if (finalCitations.length > 0) {
              setPanelCitations(finalCitations);
            }
            // Answered: the question leaves the queue. Waiting questions follow the chat to its
            // real conversation (a new chat only gets an id with its first answer).
            const remaining = queueRef.current.filter((m) => m.id !== item.id);
            const newId = ev.response.conversation_id;
            if (scopeAtStart && scopeAtStart.conversationKey !== newId) {
              saveQueue(scopeAtStart, []);
              scopeRef.current = { ...scopeAtStart, conversationKey: newId };
              migrateRef.current = true;
            }
            commitQueue(remaining);
            setAwaitingRefresh(true);
            void Promise.all([
              queryClient.invalidateQueries({ queryKey: ["conversations", effectiveHubId] }),
              queryClient.invalidateQueries({ queryKey: ["conversation", newId] }),
            ]).finally(() => setAwaitingRefresh(false));
            if (conversationId !== newId) {
              navigate(`/chat/${newId}`, { replace: true });
            }
          } else if (ev.type === "error") {
            failure = { code: ev.code, message: ev.message, requestId: ev.request_id };
          }
        },
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        aborted = true;
      } else if (err instanceof ApiError) {
        if (err.status === 429 || err.status === 503) {
          setCooldownSeconds(err.retryAfterSeconds ?? 10);
        }
        failure = { code: err.code, message: err.message, requestId: err.requestId };
      } else {
        failure = { code: "internal_error", message: "Failed to stream answer.", requestId: "" };
      }
    } finally {
      abortRef.current = null;
    }

    if (answered) {
      setActiveId(null);
      return;
    }
    if (suspendRef.current) {
      // Left the conversation or the page (any error then is just the cancelled request): keep
      // the question queued, paused.
      setActiveId(null);
      setPaused(true);
      return;
    }
    if (aborted && stopRef.current) {
      addUnanswered(item.text, "stopped", null, streamStateRef.current.provisionalText);
    } else {
      failure ??= {
        code: "internal_error",
        message: "The answer stream ended unexpectedly.",
        requestId: "",
      };
      addUnanswered(item.text, "error", failure, "");
    }
    dispatch({ type: "reset" });
    removeFromQueue(item.id);
    setActiveId(null);
  };

  // Advance the queue: start the next waiting question once nothing is running, the queue is not
  // paused, any rate-limit cooldown is over, and the previous answer is on screen.
  useLayoutEffect(() => {
    if (paused || activeId || cooldownSeconds > 0 || awaitingRefresh) return;
    if (streamState.status === "streaming" || detailQuery.isFetching) return;
    const next = queue[0];
    if (next) void runQueuedMessage(next);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- runQueuedMessage is recreated each render
  }, [queue, paused, activeId, cooldownSeconds, awaitingRefresh, streamState.status, detailQuery.isFetching]);

  const handleSend = () => {
    const q = composerValue.trim();
    const waiting = queueRef.current.length - (activeId ? 1 : 0);
    if (!q || !effectiveHubId || waiting >= MAX_QUEUED_MESSAGES) return;
    setComposerValue("");
    commitQueue([...queueRef.current, { id: newQueueId(), text: q }]);
  };

  const handleStop = () => {
    // Stops the current answer only; the next queued question then starts.
    stopRef.current = true;
    abortRef.current?.abort();
  };

  const handleClearQueue = () => {
    // Keep the question being answered; clear only the ones waiting.
    commitQueue(queueRef.current.filter((m) => m.id === activeId));
    setPaused(false);
  };

  const handleResumeQueue = () => setPaused(false);

  const persistedMessages: MessageItem[] = detailQuery.data?.messages ?? [];
  persistedCountRef.current = persistedMessages.length;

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

  const renderUnanswered = (turn: UnansweredTurn) => (
    <div key={turn.id} className="space-y-4">
      <div className="flex justify-end">
        <div className="max-w-xl rounded border border-border-subtle bg-surface-1 px-4 py-2.5 text-sm text-ink-primary">
          {turn.question}
        </div>
      </div>
      {turn.kind === "error" && turn.error ? (
        <Banner
          tone="error"
          title="Could not generate an answer"
          description={turn.error.message}
          requestId={turn.error.requestId || undefined}
        />
      ) : (
        <article className="space-y-3 border-b border-border-subtle pb-5">
          <div className="flex items-center gap-2">
            <span className="text-sm font-semibold text-ink-primary">{APP_NAME}</span>
            <Badge tone="warning">Stopped</Badge>
          </div>
          {turn.partialText && (
            <p className="whitespace-pre-wrap text-sm text-ink-secondary">{turn.partialText}</p>
          )}
        </article>
      )}
    </div>
  );

  const waitingMessages = queue.filter((m) => m.id !== activeId);

  return (
    <AppShell
      hubs={hubs}
      hubsLoading={hubsQuery.isLoading}
      activeHubId={effectiveHubId}
      onSelectHub={(hid) => {
        // Switching hubs clears the queue (and cancels the answer in progress).
        if (userId && effectiveHubId) clearHubQueues(userId, effectiveHubId);
        commitQueue([]);
        setPaused(false);
        suspendStream();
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
        if (effectiveHubId) setLastConversationId(effectiveHubId, null);
        suspendStream();
        dispatch({ type: "reset" });
        setPanelOpen(false);
        navigate("/chat");
      }}
      onSelectConversation={(cid) => {
        suspendStream();
        dispatch({ type: "reset" });
        navigate(`/chat/${cid}`);
      }}
      onRenameConversation={async (cid, title) => {
        await api.renameConversation(cid, title);
        await queryClient.invalidateQueries({ queryKey: ["conversations", effectiveHubId] });
        await queryClient.invalidateQueries({ queryKey: ["conversation", cid] });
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
          <div className="relative mx-auto max-w-3xl space-y-6">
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

            {!conversationId &&
              persistedMessages.length === 0 &&
              unansweredTurns.length === 0 &&
              !showStreamOverlay && (
              <EmptyChatState />
            )}

            {persistedMessages.map((msg, idx) => (
              <Fragment key={msg.id}>
                {unansweredTurns.filter((t) => t.afterCount === idx).map(renderUnanswered)}
              {msg.role === "user" ? (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-xl rounded border border-border-subtle bg-surface-1 px-4 py-2.5 text-sm text-ink-primary">
                    {msg.content}
                  </div>
                </div>
              ) : msg.refusal ? (
                <RefusalCard key={msg.id} reason={msg.refusal_reason} />
              ) : (
                <article key={msg.id} className="space-y-3 border-b border-border-subtle pb-5">
                  <div className="flex items-center gap-2">
                    <span className="flex h-6 w-6 items-center justify-center rounded-sm bg-accent-primary text-accent-foreground">
                      <SparklesIcon className="h-3.5 w-3.5" />
                    </span>
                    <span className="text-sm font-semibold text-ink-primary">
                      {APP_NAME}
                    </span>
                  </div>

                  <MarkdownAnswer
                    text={msg.content}
                    citations={msg.citations ?? []}
                    activeChunkId={selectedChunkId}
                    onSelectCitation={(cid, el) =>
                      handleOpenCitation(msg.citations ?? [], cid, el)
                    }
                  />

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
              )}
              </Fragment>
            ))}
            {unansweredTurns
              .filter((t) => t.afterCount >= persistedMessages.length)
              .map(renderUnanswered)}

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
                    title="Could not generate an answer"
                    description={streamState.error.message}
                    requestId={streamState.error.requestId || undefined}
                  />
                ) : streamState.finalResponse?.refusal ? (
                  <RefusalCard reason={streamState.finalResponse.refusal_reason} />
                ) : (
                  <article className="space-y-3 border-b border-border-subtle pb-5">
                    <div className="flex items-center gap-2">
                      <span className="flex h-6 w-6 items-center justify-center rounded-sm bg-accent-primary text-accent-foreground">
                        <SparklesIcon className="h-3.5 w-3.5" />
                      </span>
                      <span className="text-sm font-semibold text-ink-primary">
                        {APP_NAME}
                      </span>
                      {streamState.status === "stopped" && <Badge tone="warning">Stopped</Badge>}
                    </div>

                    {!streamState.finalResponse && !streamState.provisionalText ? (
                      streamState.status === "streaming" && (
                        <p className="text-sm text-ink-secondary motion-safe:animate-pulse">
                          {streamState.stage === "checking"
                            ? "Checking the answer…"
                            : streamState.contextReady
                              ? "Generating answer…"
                              : "Searching your documents…"}
                        </p>
                      )
                    ) : (
                    <MarkdownAnswer
                      text={
                        streamState.finalResponse
                          ? streamState.finalResponse.answer
                          : streamState.provisionalText
                      }
                      streaming={streamState.status === "streaming"}
                      provisional={streamState.streamMode !== "validated"}
                      contextChunkIds={streamState.contextChunkIds}
                      citations={streamState.finalResponse?.citations ?? []}
                      activeChunkId={selectedChunkId}
                      onSelectCitation={(cid, el) => {
                        const cits = streamState.finalResponse?.citations ?? [];
                        if (cits.length > 0) handleOpenCitation(cits, cid, el);
                      }}
                    />
                    )}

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
          onSend={handleSend}
          onStop={handleStop}
          streaming={streamState.status === "streaming"}
          disabled={!effectiveHubId}
          cooldownSeconds={cooldownSeconds}
          queueFull={waitingMessages.length >= MAX_QUEUED_MESSAGES}
          maxQueued={MAX_QUEUED_MESSAGES}
        >
          <QueuePanel
            items={waitingMessages}
            paused={paused}
            onRemove={removeFromQueue}
            onClear={handleClearQueue}
            onResume={handleResumeQueue}
          />
        </ChatComposer>
      </div>
    </AppShell>
  );
}
