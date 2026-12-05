import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, setStoredToken } from "../api/client";
import { streamHubQuery } from "../api/sse";
import { AuthProvider } from "../features/auth/AuthContext";
import { loadQueue } from "../features/chat/queueStorage";
import { ChatPage } from "../pages/ChatPage";

vi.mock("../api/sse", () => ({ streamHubQuery: vi.fn() }));

type StreamParams = Parameters<typeof streamHubQuery>[0];
interface PendingStream {
  params: StreamParams;
  resolve: () => void;
  reject: (err: unknown) => void;
}

let pending: PendingStream[] = [];
const SCOPE_NEW = { userId: "u1", hubId: "h1", conversationKey: "new" };

function finalResponse(conversationId: string, n: number) {
  return {
    answer: `Answer ${n}`,
    citations: [],
    conversation_id: conversationId,
    message_id: `m${n}`,
    refusal: false,
    refusal_reason: null,
    kind: "answer" as const,
    guardrail_action: "none" as const,
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    prompt_version: "2.0.0",
  };
}

/** Finish the nth started stream with an answer, as the server's `final` event would. */
async function answer(index: number, conversationId = "c1") {
  const entry = pending[index]!;
  await act(async () => {
    entry.params.onEvent({
      type: "final",
      response: finalResponse(conversationId, index + 1),
    } as Parameters<StreamParams["onEvent"]>[0]);
    entry.resolve();
  });
}

function mockApi(hubs: Array<{ id: string; name: string }> = [{ id: "h1", name: "Main hub" }]) {
  vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
    const url = String(input);
    const json = (body: unknown) =>
      Promise.resolve(new Response(JSON.stringify(body), { status: 200 }));
    if (url.endsWith("/v1/me")) {
      return json({
        user_id: "u1",
        org_id: "o1",
        roles: ["editor"],
        tags: [],
        hub_ids: hubs.map((h) => h.id),
        display_name: "Una",
      });
    }
    if (url.endsWith("/v1/hubs")) return json(hubs);
    if (/\/v1\/conversations\/[^/]+$/.test(url)) {
      const id = url.split("/").pop();
      return json({
        id,
        hub_id: "h1",
        title: "t",
        created_at: "2026-12-05T10:00:00Z",
        updated_at: "2026-12-05T10:00:00Z",
        messages: [],
      });
    }
    if (url.includes("/conversations")) return json({ items: [], next_cursor: null });
    return Promise.resolve(new Response("{}", { status: 404 }));
  });
}

function renderChat(path = "/chat") {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <AuthProvider>
        <MemoryRouter initialEntries={[path]}>
          <Routes>
            <Route path="/chat/:conversationId?" element={<ChatPage />} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>
    </QueryClientProvider>,
  );
}

async function ask(user: ReturnType<typeof userEvent.setup>, text: string) {
  const box = await screen.findByLabelText("Ask a question");
  await user.type(box, text);
  await user.keyboard("{Enter}");
}

beforeEach(() => {
  pending = [];
  setStoredToken("tok-u1");
  vi.mocked(streamHubQuery).mockImplementation(
    (params) =>
      new Promise<void>((resolve, reject) => {
        pending.push({ params, resolve, reject });
        params.signal?.addEventListener("abort", () =>
          reject(new DOMException("Aborted", "AbortError")),
        );
      }),
  );
});

afterEach(() => {
  vi.restoreAllMocks();
  sessionStorage.clear();
});

describe("message queue", () => {
  it("sends the first question at once and queues the next while it answers", async () => {
    mockApi();
    const user = userEvent.setup();
    renderChat();

    await ask(user, "First question");
    await waitFor(() => expect(pending).toHaveLength(1));
    expect(pending[0]!.params.question).toBe("First question");

    await ask(user, "Second question");

    expect(pending).toHaveLength(1);
    const panel = await screen.findByRole("region", { name: "Queued messages" });
    expect(within(panel).getByText("Second question")).toBeInTheDocument();
    expect(within(panel).queryByText("First question")).not.toBeInTheDocument();
  });

  it("starts the queued question after the answer arrives, in the same conversation", async () => {
    mockApi();
    const user = userEvent.setup();
    renderChat();
    await ask(user, "First question");
    await waitFor(() => expect(pending).toHaveLength(1));
    await ask(user, "Second question");

    await answer(0, "c1");

    await waitFor(() => expect(pending).toHaveLength(2));
    expect(pending[1]!.params.question).toBe("Second question");
    expect(pending[1]!.params.conversationId).toBe("c1");
    expect(screen.queryByRole("region", { name: "Queued messages" })).not.toBeInTheDocument();
  });

  it("keeps the running question in browser storage until its answer, then removes it", async () => {
    mockApi();
    const user = userEvent.setup();
    renderChat();
    await ask(user, "First question");
    await waitFor(() => expect(pending).toHaveLength(1));
    await ask(user, "Second question");

    expect(loadQueue(SCOPE_NEW).map((m) => m.text)).toEqual(["First question", "Second question"]);

    await answer(0, "c1");
    await waitFor(() => expect(pending).toHaveLength(2));

    // First was answered and left the storage; the second now runs under the real conversation.
    expect(loadQueue(SCOPE_NEW)).toEqual([]);
    expect(loadQueue({ ...SCOPE_NEW, conversationKey: "c1" }).map((m) => m.text)).toEqual([
      "Second question",
    ]);

    await answer(1, "c1");
    await waitFor(() =>
      expect(loadQueue({ ...SCOPE_NEW, conversationKey: "c1" })).toEqual([]),
    );
  });

  it("removes one queued message with its X and all waiting ones with Clear queue", async () => {
    mockApi();
    const user = userEvent.setup();
    renderChat();
    await ask(user, "Running");
    await waitFor(() => expect(pending).toHaveLength(1));
    await ask(user, "Waiting A");
    await ask(user, "Waiting B");
    await ask(user, "Waiting C");

    await user.click(screen.getByRole("button", { name: /Remove queued message: Waiting B/ }));
    expect(screen.queryByText("Waiting B")).not.toBeInTheDocument();
    expect(screen.getByText("Waiting A")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Clear queue" }));

    expect(screen.queryByRole("region", { name: "Queued messages" })).not.toBeInTheDocument();
    // The answer in progress is untouched and still stored.
    expect(loadQueue(SCOPE_NEW).map((m) => m.text)).toEqual(["Running"]);
    expect(pending).toHaveLength(1);
  });

  it("limits the queue to three waiting messages", async () => {
    mockApi();
    const user = userEvent.setup();
    renderChat();
    await ask(user, "Running");
    await waitFor(() => expect(pending).toHaveLength(1));
    for (const text of ["A", "B", "C"]) await ask(user, text);

    expect(await screen.findByText("Queue full (3)")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add to queue" })).toBeDisabled();
  });

  it("Stop cancels only the current answer; the next queued question then starts", async () => {
    mockApi();
    const user = userEvent.setup();
    renderChat();
    await ask(user, "First question");
    await waitFor(() => expect(pending).toHaveLength(1));
    await ask(user, "Second question");

    await user.click(screen.getByRole("button", { name: "Stop" }));

    await waitFor(() => expect(pending).toHaveLength(2));
    expect(pending[1]!.params.question).toBe("Second question");
    expect(screen.getByText("Stopped")).toBeInTheDocument();
    expect(screen.getByText("First question")).toBeInTheDocument();
  });

  it("shows the error for a failed answer and moves on to the next question", async () => {
    mockApi();
    const user = userEvent.setup();
    renderChat();
    await ask(user, "First question");
    await waitFor(() => expect(pending).toHaveLength(1));
    await ask(user, "Second question");

    await act(async () => {
      pending[0]!.reject(
        new ApiError({ status: 504, code: "timeout", message: "Query generation timed out." }),
      );
    });

    expect(await screen.findByText("Query generation timed out.")).toBeInTheDocument();
    expect(screen.getByText("Could not generate an answer")).toBeInTheDocument();
    await waitFor(() => expect(pending).toHaveLength(2));
    expect(pending[1]!.params.question).toBe("Second question");
    expect(loadQueue(SCOPE_NEW).map((m) => m.text)).toEqual(["Second question"]);
  });
});

describe("message queue when the page is reloaded mid-answer", () => {
  it("keeps the running question stored when the browser kills the request on unload", async () => {
    mockApi();
    const user = userEvent.setup();
    renderChat();
    await ask(user, "Answer in progress");
    await waitFor(() => expect(pending).toHaveLength(1));

    // On reload the browser fires pagehide, then fails the open request with a network error.
    await act(async () => {
      window.dispatchEvent(new Event("pagehide"));
      pending[0]!.reject(new TypeError("network error"));
    });

    expect(loadQueue(SCOPE_NEW).map((m) => m.text)).toEqual(["Answer in progress"]);
    expect(screen.queryByText("Could not generate an answer")).not.toBeInTheDocument();
  });

  it("still treats a failure with no unload as a failed answer and drops the question", async () => {
    mockApi();
    const user = userEvent.setup();
    renderChat();
    await ask(user, "Will fail");
    await waitFor(() => expect(pending).toHaveLength(1));

    await act(async () => {
      pending[0]!.reject(new TypeError("network error"));
    });

    expect(await screen.findByText("Could not generate an answer")).toBeInTheDocument();
    expect(loadQueue(SCOPE_NEW)).toEqual([]);
  });
});

describe("message queue after a reload or a hub switch", () => {
  it("restores stored messages paused, and runs them only after Resume", async () => {
    sessionStorage.setItem(
      "kb_queue:u1:h1:new",
      JSON.stringify([
        { id: "a", text: "Interrupted question" },
        { id: "b", text: "Next question" },
      ]),
    );
    mockApi();
    const user = userEvent.setup();
    renderChat();

    expect(await screen.findByText("Queue paused (2)")).toBeInTheDocument();
    expect(pending).toHaveLength(0);

    await user.click(screen.getByRole("button", { name: "Resume" }));

    await waitFor(() => expect(pending).toHaveLength(1));
    expect(pending[0]!.params.question).toBe("Interrupted question");
  });

  it("Clear queue on a restored queue empties it and starts nothing", async () => {
    sessionStorage.setItem("kb_queue:u1:h1:new", JSON.stringify([{ id: "a", text: "Old" }]));
    mockApi();
    const user = userEvent.setup();
    renderChat();

    await user.click(await screen.findByRole("button", { name: "Clear queue" }));

    expect(pending).toHaveLength(0);
    expect(sessionStorage.getItem("kb_queue:u1:h1:new")).toBeNull();
  });

  it("clears the queue when the hub is switched", async () => {
    sessionStorage.setItem("kb_queue:u1:h1:new", JSON.stringify([{ id: "a", text: "Old" }]));
    mockApi([
      { id: "h1", name: "Main hub" },
      { id: "h2", name: "Other hub" },
    ]);
    const user = userEvent.setup();
    renderChat();
    expect(await screen.findByText("Queue paused (1)")).toBeInTheDocument();

    const select = screen.getAllByLabelText("Active hub")[0]!;
    await user.selectOptions(select, "h2");

    await waitFor(() =>
      expect(screen.queryByRole("region", { name: "Queued messages" })).not.toBeInTheDocument(),
    );
    expect(sessionStorage.getItem("kb_queue:u1:h1:new")).toBeNull();
    expect(pending).toHaveLength(0);
  });
});
