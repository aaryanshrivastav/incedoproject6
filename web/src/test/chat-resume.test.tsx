import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { afterEach, describe, expect, it } from "vitest";
import {
  chatPathFor,
  clearStoredToken,
  getLastConversationId,
  setLastConversationId,
} from "../api/client";
import { AuthProvider } from "../features/auth/AuthContext";
import { AppShell } from "../features/shell/AppShell";

afterEach(() => sessionStorage.clear());

describe("last conversation memory", () => {
  it("opens a new chat when nothing is remembered", () => {
    expect(chatPathFor("h1")).toBe("/chat");
    expect(chatPathFor(null)).toBe("/chat");
  });

  it("remembers one conversation per hub", () => {
    setLastConversationId("h1", "c1");
    setLastConversationId("h2", "c2");

    expect(chatPathFor("h1")).toBe("/chat/c1");
    expect(chatPathFor("h2")).toBe("/chat/c2");
    expect(getLastConversationId("h3")).toBeNull();
  });

  it("forgets a conversation when told to (New chat)", () => {
    setLastConversationId("h1", "c1");
    setLastConversationId("h1", null);

    expect(chatPathFor("h1")).toBe("/chat");
  });

  it("is wiped on sign-out so the next user never resumes someone else's chat", () => {
    setLastConversationId("h1", "c1");
    clearStoredToken();

    expect(chatPathFor("h1")).toBe("/chat");
  });
});

function Probe() {
  return <div data-testid="path">{useLocation().pathname}</div>;
}

function renderShellOnKnowledge() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <AuthProvider>
        <MemoryRouter initialEntries={["/knowledge"]}>
          <Routes>
            <Route
              path="*"
              element={
                <AppShell
                  hubs={[{ id: "h1", name: "Main hub" }]}
                  activeHubId="h1"
                  onSelectHub={() => undefined}
                  conversations={[]}
                  onNewChat={() => undefined}
                  onSelectConversation={() => undefined}
                >
                  <Probe />
                </AppShell>
              }
            />
          </Routes>
        </MemoryRouter>
      </AuthProvider>
    </QueryClientProvider>,
  );
}

describe("Chat navigation resumes the conversation", () => {
  it("returns to the remembered conversation from the sidebar Chat button", async () => {
    setLastConversationId("h1", "c1");
    renderShellOnKnowledge();

    await userEvent.click(screen.getAllByRole("button", { name: "Chat" })[0]!);

    expect(screen.getByTestId("path")).toHaveTextContent("/chat/c1");
  });

  it("opens a new chat when none is remembered", async () => {
    renderShellOnKnowledge();

    await userEvent.click(screen.getAllByRole("button", { name: "Chat" })[0]!);

    expect(screen.getByTestId("path")).toHaveTextContent(/^\/chat$/);
  });
});

describe("Shell layout", () => {
  it("is a positioned, clipped box so sr-only live regions cannot add page scroll", () => {
    const { container } = renderShellOnKnowledge();

    // Regression: without `relative`, a sr-only live region anchored to the page and a long
    // chat left blank scrollable space below the screen.
    const shell = container.querySelector(".h-screen");
    expect(shell).toHaveClass("relative", "overflow-hidden");
  });
});
