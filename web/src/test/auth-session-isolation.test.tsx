import { act, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { setStoredToken } from "../api/client";
import { AuthProvider, useAuth } from "../features/auth/AuthContext";
import { saveQueue } from "../features/chat/queueStorage";

afterEach(() => {
  vi.restoreAllMocks();
  sessionStorage.clear();
});

function mockMe(userId: string) {
  vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
    if (String(input).endsWith("/v1/me")) {
      return Promise.resolve(
        new Response(
          JSON.stringify({
            user_id: userId,
            org_id: "o",
            roles: ["editor"],
            tags: [],
            hub_ids: [],
          }),
          { status: 200 },
        ),
      );
    }
    return Promise.resolve(new Response("{}", { status: 404 }));
  });
}

/** Seed what a signed-in session leaves behind: cached data and per-session browser storage. */
function seedPreviousSession(qc: QueryClient) {
  qc.setQueryData(["hubs"], [{ id: "h-finance", name: "Finance Hub" }]);
  qc.setQueryData(["documents", "h-finance"], { items: [{ id: "d1", title: "Payroll.pdf" }] });
  qc.setQueryData(["conversations", "h-finance"], { items: [{ id: "c1", title: "Salaries" }] });
  sessionStorage.setItem("kb_active_hub_id", "h-finance");
  sessionStorage.setItem("kb_last_conversation:h-finance", "c1");
  saveQueue({ userId: "google:1", hubId: "h-finance", conversationKey: "new" }, [
    { id: "q", text: "What are the salaries?" },
  ]);
}

let controls: ReturnType<typeof useAuth> | null = null;

function Probe() {
  controls = useAuth();
  return <span>{controls.me?.user_id ?? "signed out"}</span>;
}

function renderAuth(qc: QueryClient) {
  return render(
    <QueryClientProvider client={qc}>
      <AuthProvider>
        <Probe />
      </AuthProvider>
    </QueryClientProvider>,
  );
}

function expectNothingLeft(qc: QueryClient) {
  expect(qc.getQueryCache().getAll()).toHaveLength(0);
  expect(qc.getQueryData(["hubs"])).toBeUndefined();
  expect(qc.getQueryData(["documents", "h-finance"])).toBeUndefined();
  expect(sessionStorage.getItem("kb_active_hub_id")).toBeNull();
  expect(sessionStorage.getItem("kb_last_conversation:h-finance")).toBeNull();
  expect(sessionStorage.getItem("kb_queue:google:1:h-finance:new")).toBeNull();
}

describe("a new session never sees the previous account's data", () => {
  it("empties the query cache and per-session storage on sign-out", async () => {
    mockMe("google:1");
    setStoredToken("tok-google");
    const qc = new QueryClient();
    renderAuth(qc);
    await screen.findByText("google:1");
    seedPreviousSession(qc);

    act(() => controls!.signOut());

    expectNothingLeft(qc);
    await waitFor(() => expect(screen.getByText("signed out")).toBeInTheDocument());
  });

  it("empties them again on sign-in, even if the previous session never signed out", async () => {
    mockMe("guest:2");
    const qc = new QueryClient();
    renderAuth(qc);
    seedPreviousSession(qc);

    await act(async () => {
      await controls!.signInWithToken("tok-guest");
    });

    expectNothingLeft(qc);
    // The new identity's own token is kept.
    expect(sessionStorage.getItem("kb_access_token")).toBe("tok-guest");
  });

  it("empties them when a stored token turns out to be invalid", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("{}", { status: 401 }));
    setStoredToken("tok-expired");
    const qc = new QueryClient();
    seedPreviousSession(qc);

    renderAuth(qc);

    await waitFor(() => expect(sessionStorage.getItem("kb_access_token")).toBeNull());
    expectNothingLeft(qc);
  });
});
