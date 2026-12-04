import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { setStoredToken } from "../api/client";
import { BottomSheet } from "../components/ui/BottomSheet";
import { Drawer } from "../components/ui/Drawer";
import { AuthProvider } from "../features/auth/AuthContext";
import { UploadDropzone } from "../features/knowledge/UploadDropzone";
import { ChatPage } from "../pages/ChatPage";
import { KnowledgePage } from "../pages/KnowledgePage";
import { SignInPage } from "../pages/SignInPage";

afterEach(() => {
  vi.restoreAllMocks();
  sessionStorage.clear();
});

function renderWithProviders(ui: React.ReactElement, initialPath = "/chat") {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <AuthProvider>
        <MemoryRouter initialEntries={[initialPath]}>
          <Routes>
            <Route path="/signin" element={<SignInPage />} />
            <Route path="/chat/:conversationId?" element={ui} />
            <Route path="/knowledge" element={ui} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>
    </QueryClientProvider>,
  );
}

describe("Role gating and page landmarks", () => {
  it("hides upload for reader, disables All hubs for editor, and limits ACL chips to caller tags", () => {
    const { rerender } = render(
      <UploadDropzone
        hubId="h1"
        isAdmin={false}
        callerTags={["eng"]}
        onUploaded={() => undefined}
      />,
    );
    expect(screen.getByRole("button", { name: "All hubs" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "#eng" })).toBeInTheDocument();
    expect(screen.queryByLabelText("Custom ACL tag")).toBeNull();

    rerender(
      <UploadDropzone
        hubId="h1"
        isAdmin={true}
        callerTags={["eng"]}
        onUploaded={() => undefined}
      />,
    );
    expect(screen.getByRole("button", { name: "All hubs" })).toBeEnabled();
    expect(screen.getByLabelText("Custom ACL tag")).toBeInTheDocument();
  });

  it("renders ChatPage and KnowledgePage landmarks from typed API fixtures", async () => {
    setStoredToken("tok-test");
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.endsWith("/v1/me")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              user_id: "u1",
              org_id: "o1",
              roles: ["reader"],
              tags: [],
              hubs: ["h1"],
            }),
            { status: 200 },
          ),
        );
      }
      if (url.endsWith("/v1/hubs")) {
        return Promise.resolve(
          new Response(JSON.stringify([{ id: "h1", name: "Default Hub" }]), { status: 200 }),
        );
      }
      if (url.includes("/conversations")) {
        return Promise.resolve(
          new Response(JSON.stringify({ items: [], next_cursor: null }), { status: 200 }),
        );
      }
      if (url.includes("/documents")) {
        return Promise.resolve(
          new Response(JSON.stringify({ items: [], next_cursor: null }), { status: 200 }),
        );
      }
      return Promise.resolve(new Response("{}", { status: 404 }));
    });

    renderWithProviders(<ChatPage />, "/chat");
    await waitFor(() => {
      expect(screen.getByRole("main")).toBeInTheDocument();
      expect(
        screen.getByRole("heading", { name: "Welcome to KnowledgeHubris" }),
      ).toBeInTheDocument();
    });
    expect(screen.queryByText(/ACTIVE HUB/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Synthesize hub knowledge/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Summarize the key policies/i)).not.toBeInTheDocument();

    renderWithProviders(<KnowledgePage />, "/knowledge");
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Knowledge Repository" })).toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: "Upload Document" })).toBeNull();
  });
});

describe("Drawer and BottomSheet accessibility", () => {
  it("Drawer closes on Escape and BottomSheet exposes labelled dialog", () => {
    const onCloseDrawer = vi.fn();
    render(
      <Drawer open={true} onClose={onCloseDrawer} title="Source Evidence">
        <button type="button">Inside</button>
      </Drawer>,
    );
    expect(screen.getByRole("dialog", { name: "Source Evidence" })).toBeInTheDocument();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(onCloseDrawer).toHaveBeenCalledTimes(1);

    render(
      <BottomSheet open={true} onClose={() => undefined} title="Mobile Evidence">
        <p>Snippet</p>
      </BottomSheet>,
    );
    expect(screen.getByRole("dialog", { name: "Mobile Evidence" })).toBeInTheDocument();
  });
});

describe("SignInPage guest flow", () => {
  it("Continue as Guest calls POST /v1/auth/guest and stores session token", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.endsWith("/openapi.json")) {
        return Promise.resolve(new Response(JSON.stringify({ paths: {} }), { status: 200 }));
      }
      if (url.endsWith("/v1/auth/guest")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({ access_token: "guest-jwt", token_type: "bearer", expires_in: 3600 }),
            { status: 200 },
          ),
        );
      }
      if (url.endsWith("/v1/me")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              user_id: "guest:1",
              org_id: "org-1",
              roles: ["editor"],
              tags: [],
              hubs: ["hub-1"],
            }),
            { status: 200 },
          ),
        );
      }
      return Promise.resolve(new Response("{}", { status: 404 }));
    });

    renderWithProviders(<SignInPage />, "/signin");
    const guestBtn = screen.getByRole("button", { name: /Continue as Guest/i });
    fireEvent.click(guestBtn);

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        expect.stringContaining("/v1/auth/guest"),
        expect.objectContaining({ method: "POST" }),
      );
      expect(sessionStorage.getItem("kb_access_token")).toBe("guest-jwt");
    });
  });
});

describe("SignInPage options", () => {
  it("offers only Google and Guest: no token paste box, dev-token form or DEV badge", () => {
    renderWithProviders(<SignInPage />, "/signin");

    expect(screen.getByRole("button", { name: /Continue as Guest/i })).toBeInTheDocument();
    expect(screen.queryByLabelText(/Paste access token/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Local dev token generator/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Generate & Sign In/i)).not.toBeInTheDocument();
    expect(screen.queryByText("DEV")).not.toBeInTheDocument();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
  });

  it("does not probe /openapi.json for a dev-token route", () => {
    const fetchMock = vi.spyOn(globalThis, "fetch");

    renderWithProviders(<SignInPage />, "/signin");

    expect(fetchMock).not.toHaveBeenCalledWith(
      expect.stringContaining("/openapi.json"),
      expect.anything(),
    );
  });

  it("shows no API endpoint badge and no logo inside the sign-in card", () => {
    renderWithProviders(<SignInPage />, "/signin");

    expect(screen.queryByText(/^API:/)).not.toBeInTheDocument();
    const heading = screen.getByRole("heading", { name: "KnowledgeHubris" });
    expect(heading.parentElement?.querySelector("svg")).toBeNull();
  });

  it("gives the guest button the same height and width class as the Google button slot", () => {
    renderWithProviders(<SignInPage />, "/signin");

    const guest = screen.getByRole("button", { name: /Continue as Guest/i });
    expect(guest).toHaveClass("h-10", "w-full");
  });
});

describe("Hub selector", () => {
  function mockApi(userId: string, displayName?: string) {
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      const json = (body: unknown) =>
        Promise.resolve(new Response(JSON.stringify(body), { status: 200 }));
      if (url.endsWith("/v1/me")) {
        return json({
          user_id: userId,
          org_id: "o1",
          roles: ["editor"],
          tags: [],
          hubs: ["h1"],
          display_name: displayName,
        });
      }
      if (url.endsWith("/v1/hubs")) return json([{ id: "h1", name: "Main hub" }]);
      if (url.includes("/conversations")) return json({ items: [], next_cursor: null });
      return Promise.resolve(new Response("{}", { status: 404 }));
    });
  }

  it("is hidden for a guest, who has a single private hub", async () => {
    setStoredToken("tok-guest");
    mockApi("guest:abc");

    renderWithProviders(<ChatPage />, "/chat");

    await waitFor(() => {
      expect(screen.getByText("Guest")).toBeInTheDocument();
    });
    expect(screen.queryByText("guest:abc")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Active hub")).not.toBeInTheDocument();
  });

  it("hides the role badge for a guest but shows it for a signed-in user", async () => {
    setStoredToken("tok-guest");
    mockApi("guest:abc");
    const guest = renderWithProviders(<ChatPage />, "/chat");
    await waitFor(() => expect(screen.getByText("Guest")).toBeInTheDocument());
    expect(screen.queryByText("editor")).not.toBeInTheDocument();
    guest.unmount();

    vi.restoreAllMocks();
    mockApi("google:u1");
    renderWithProviders(<ChatPage />, "/chat");
    expect(await screen.findByText("editor")).toBeInTheDocument();
  });

  it("is shown for a signed-in user so they can switch hubs", async () => {
    setStoredToken("tok-user");
    mockApi("google:u1");

    renderWithProviders(<ChatPage />, "/chat");

    expect(await screen.findByLabelText("Active hub")).toBeInTheDocument();
  });
});

describe("Reopened conversation refusals", () => {
  it("shows a saved refusal as the card, whatever words the model used", async () => {
    setStoredToken("tok-user");
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      const json = (body: unknown) =>
        Promise.resolve(new Response(JSON.stringify(body), { status: 200 }));
      if (url.endsWith("/v1/me")) {
        return json({ user_id: "u1", org_id: "o1", roles: ["reader"], tags: [], hubs: ["h1"] });
      }
      if (url.endsWith("/v1/hubs")) return json([{ id: "h1", name: "Default Hub" }]);
      if (url.endsWith("/v1/conversations/c1")) {
        return json({
          id: "c1",
          hub_id: "h1",
          title: "Leave",
          created_at: "2026-12-05T10:00:00Z",
          updated_at: "2026-12-05T10:00:00Z",
          messages: [
            { id: "m1", role: "user", content: "Q?", created_at: "2026-12-05T10:00:00Z" },
            {
              id: "m2",
              role: "assistant",
              content: "The model's own words about not knowing.",
              citations: [],
              refusal: true,
              refusal_reason: "model_declined",
              created_at: "2026-12-05T10:00:01Z",
            },
          ],
        });
      }
      if (url.includes("/conversations")) return json({ items: [], next_cursor: null });
      return Promise.resolve(new Response("{}", { status: 404 }));
    });

    renderWithProviders(<ChatPage />, "/chat/c1");

    expect(
      await screen.findByText("Insufficient evidence in retrieved documents"),
    ).toBeInTheDocument();
    expect(screen.getByText("REFUSAL")).toBeInTheDocument();
    expect(screen.queryByText(/The model's own words/i)).not.toBeInTheDocument();
  });
});


describe("Account name in the sidebar", () => {
  function mockMe(userId: string, displayName?: string) {
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      const json = (body: unknown) =>
        Promise.resolve(new Response(JSON.stringify(body), { status: 200 }));
      if (url.endsWith("/v1/me")) {
        return json({
          user_id: userId,
          org_id: "o1",
          roles: ["reader"],
          tags: [],
          hubs: ["h1"],
          display_name: displayName,
        });
      }
      if (url.endsWith("/v1/hubs")) return json([{ id: "h1", name: "Main hub" }]);
      if (url.includes("/conversations")) return json({ items: [], next_cursor: null });
      return Promise.resolve(new Response("{}", { status: 404 }));
    });
  }

  it("shows the Google first name, never the raw user id", async () => {
    setStoredToken("tok-user");
    mockMe("google:1234567890", "Aaryan");

    renderWithProviders(<ChatPage />, "/chat");

    expect(await screen.findByText("Aaryan")).toBeInTheDocument();
    expect(screen.queryByText(/google:1234567890/)).not.toBeInTheDocument();
  });

  it("falls back to a neutral label when the token carries no name", async () => {
    setStoredToken("tok-user");
    mockMe("u-7f3a9c21-0000-4000-8000-123456789abc");

    renderWithProviders(<ChatPage />, "/chat");

    expect(await screen.findByText("Account")).toBeInTheDocument();
    expect(screen.queryByText(/7f3a9c21/)).not.toBeInTheDocument();
  });
});
