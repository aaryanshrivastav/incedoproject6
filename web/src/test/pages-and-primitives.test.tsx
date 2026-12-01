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
      expect(screen.getByRole("heading", { name: "Synthesize hub knowledge" })).toBeInTheDocument();
    });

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
