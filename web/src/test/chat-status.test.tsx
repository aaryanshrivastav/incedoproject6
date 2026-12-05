import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { RefusalCard } from "../features/chat/RefusalCard";
import { INITIAL_STREAM_STATE, streamReducer } from "../features/chat/streamReducer";

describe("stream phase tracking", () => {
  it("marks the context ready only after the server's meta event", () => {
    const started = streamReducer(INITIAL_STREAM_STATE, {
      type: "start",
      question: "q",
      conversationId: null,
    });
    expect(started.contextReady).toBe(false);

    const afterMeta = streamReducer(started, {
      type: "meta",
      conversationId: "c1",
      contextChunkIds: [],
    });
    expect(afterMeta.contextReady).toBe(true);
  });

  it("resets the phase when a new question starts", () => {
    const ready = { ...INITIAL_STREAM_STATE, status: "streaming" as const, contextReady: true };
    const restarted = streamReducer(ready, { type: "start", question: "q2", conversationId: null });
    expect(restarted.contextReady).toBe(false);
  });
});

describe("RefusalCard", () => {
  it("is the only refusal presentation: a heading and its detail, no second answer text", () => {
    const { container } = render(<RefusalCard reason="no_context" />);

    expect(screen.getByText("No accessible evidence found")).toBeInTheDocument();
    expect(screen.getByText("REFUSAL")).toBeInTheDocument();
    expect(container.querySelectorAll("p")).toHaveLength(1);
    expect(screen.queryByText(/I cannot answer/i)).not.toBeInTheDocument();
  });

  it("falls back to the model-declined wording when no reason is given", () => {
    render(<RefusalCard reason={null} />);

    expect(
      screen.getByText("Insufficient evidence in retrieved documents"),
    ).toBeInTheDocument();
  });
});

describe("RefusalCard guard reasons", () => {
  it.each([
    ["policy_blocked", "I can't help with that request here."],
    ["out_of_scope", "I can only help with questions about the documents in your knowledge hub."],
    ["ungrounded", "The response could not be checked against the source documents, so it was withheld."],
  ] as const)("shows neutral wording for %s", (reason, detail) => {
    const { container } = render(<RefusalCard reason={reason} />);

    expect(screen.getByText(detail)).toBeInTheDocument();
    expect(screen.getByText("REFUSAL")).toBeInTheDocument();
    // No hint about rules, categories, scores or detection.
    expect(container.textContent).not.toMatch(/injection|rule|score|filter|detected|classif/i);
  });
});
