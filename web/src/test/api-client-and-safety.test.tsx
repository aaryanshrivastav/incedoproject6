import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  apiFetch,
  clearStoredToken,
  getStoredToken,
  setStoredToken,
  setUnauthorizedHandler,
} from "../api/client";
import { ChatComposer } from "../features/chat/ChatComposer";
import { FeedbackActions } from "../features/chat/FeedbackActions";
import { MarkdownAnswer } from "../features/chat/MarkdownAnswer";
import { DocumentsTable } from "../features/knowledge/DocumentsTable";

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
  clearStoredToken();
  setUnauthorizedHandler(null);
});

describe("apiFetch", () => {
  it("attaches bearer token, parses error envelope, handles 401/429 and network failure", async () => {
    setStoredToken("tok-123");
    const fetchMock = vi.spyOn(globalThis, "fetch");

    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ ok: true }), { status: 200 }),
    );
    await apiFetch("/v1/me");
    const callHeaders = fetchMock.mock.calls[0]?.[1]?.headers as Headers;
    expect(callHeaders.get("Authorization")).toBe("Bearer tok-123");

    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          error: { code: "rate_limited", message: "Slow down", request_id: "req-429" },
        }),
        { status: 429, headers: { "Retry-After": "12" } },
      ),
    );
    await expect(apiFetch("/v1/hubs")).rejects.toMatchObject({
      status: 429,
      code: "rate_limited",
      requestId: "req-429",
      retryAfterSeconds: 12,
    });

    const onUnauth = vi.fn();
    setUnauthorizedHandler(onUnauth);
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          error: { code: "unauthorized", message: "Expired", request_id: "req-401" },
        }),
        { status: 401 },
      ),
    );
    await expect(apiFetch("/v1/me")).rejects.toBeInstanceOf(ApiError);
    expect(getStoredToken()).toBeNull();
    expect(onUnauth).toHaveBeenCalledTimes(1);

    fetchMock.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    await expect(apiFetch("/v1/me")).rejects.toMatchObject({
      status: 0,
      code: "network_error",
    });
  });
});

describe("XSS safety and no invented scores", () => {
  it("renders dangerous markup and javascript links as inert text, and allows safe https links", () => {
    const { container } = render(
      <MarkdownAnswer
        text={
          'Hello <script>alert(1)</script> <img src=x onerror=alert(1)> [bad](javascript:alert(1)) [safe](https://example.com)'
        }
      />,
    );
    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();
    const badLink = container.querySelector('a[href^="javascript:"]');
    expect(badLink).toBeNull();
    const safeLink = screen.getByRole("link", { name: "safe" });
    expect(safeLink).toHaveAttribute("href", "https://example.com");
    expect(safeLink).toHaveAttribute("target", "_blank");
    expect(safeLink).toHaveAttribute("rel", "noopener noreferrer");
  });

  it("renders document title with markup as text and renders no invented score elements", () => {
    const { container } = render(
      <DocumentsTable
        items={[
          {
            id: "doc-1",
            title: "<img src=x onerror=alert(1)> Policy",
            source_name: "policy.pdf",
            scope: "hub",
            version: 1,
            status: "active",
            restricted: false,
            chunk_count: 3,
            created_at: "2026-11-30T00:00:00Z",
            updated_at: "2026-11-30T00:00:00Z",
          },
        ]}
        canEdit={false}
        onEditAccess={() => undefined}
        hasPrevious={false}
        hasNext={false}
        onPrevious={() => undefined}
        onNext={() => undefined}
      />,
    );
    expect(container.querySelector("img")).toBeNull();
    expect(screen.getByText(/<img src=x onerror=alert\(1\)> Policy/)).toBeInTheDocument();
    expect(container.textContent).not.toMatch(/%|Match|Confidence|Cosine/i);
  });
});

describe("Feedback rollback and 429 countdown", () => {
  it("rolls back optimistic feedback rating on API failure", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ error: { code: "internal_error", message: "fail" } }), {
        status: 500,
      }),
    );

    render(<FeedbackActions messageId="m-1" answerText="Answer" />);
    const upBtn = screen.getByRole("button", { name: "Thumbs up" });
    fireEvent.click(upBtn);

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Could not save feedback.");
    });
    expect(upBtn).toHaveAttribute("aria-pressed", "false");
  });

  it("disables Send during 429 cooldown and re-enables at zero", () => {
    vi.useFakeTimers();
    const { rerender } = render(
      <ChatComposer
        value="What is policy?"
        onChange={() => undefined}
        onSend={() => undefined}
        onStop={() => undefined}
        streaming={false}
        cooldownSeconds={2}
      />,
    );
    expect(screen.getByRole("button", { name: "Send question" })).toBeDisabled();

    act(() => {
      vi.advanceTimersByTime(2000);
    });
    rerender(
      <ChatComposer
        value="What is policy?"
        onChange={() => undefined}
        onSend={() => undefined}
        onStop={() => undefined}
        streaming={false}
        cooldownSeconds={0}
      />,
    );
    expect(screen.getByRole("button", { name: "Send question" })).toBeEnabled();
  });
});
