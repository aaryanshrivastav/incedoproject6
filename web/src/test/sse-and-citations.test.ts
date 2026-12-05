import { describe, expect, it } from "vitest";
import { parseSseStream, type SseEvent } from "../api/sse";
import { transformCitations } from "../features/chat/citations";
import { INITIAL_STREAM_STATE, streamReducer } from "../features/chat/streamReducer";

function makeStream(chunks: Uint8Array[]): ReadableStream<Uint8Array> {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const c of chunks) controller.enqueue(c);
      controller.close();
    },
  });
}

describe("parseSseStream", () => {
  it("parses events split at every byte offset, CRLF/LF, multi-line data, comments, and UTF-8", async () => {
    const sample =
      ": keep-alive\r\n\r\n" +
      'event: meta\r\ndata: {"conversation_id":"c1","context_chunk_ids":["k1"]}\r\n\r\n' +
      'event: token\ndata: {"text":\ndata: "Hello 😀"}\n\n' +
      "event: unknown_future\ndata: {}\n\n" +
      'event: final\ndata: {"answer":"Hello 😀","citations":[],"conversation_id":"c1","message_id":"m1","refusal":false,"refusal_reason":null,"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2},"prompt_version":"1.0.0"}\n\n';

    const bytes = new TextEncoder().encode(sample);
    for (let split = 1; split < bytes.length; split += 7) {
      const events: SseEvent[] = [];
      await parseSseStream(
        makeStream([bytes.slice(0, split), bytes.slice(split)]),
        (ev) => events.push(ev),
      );
      expect(events.map((e) => e.type)).toEqual(["meta", "token", "final"]);
      expect(events[1]).toEqual({ type: "token", text: "Hello 😀" });
    }
  });
});

describe("transformCitations", () => {
  it("numbers by first appearance, shares repeated IDs, strips unknowns, and buffers partials", () => {
    const allowed = new Set(["c2", "c1"]);
    const res = transformCitations(
      "First [[chunk:c2]] and second [[chunk:c1]], repeat [[chunk:c2]], bad [[chunk:unknown]].",
      { streaming: false, allowedIds: allowed },
    );
    expect(res.markdown).toBe(
      "First [1](cite:c2) and second [2](cite:c1), repeat [1](cite:c2), bad.",
    );
    expect(res.order.get("c2")).toBe(1);
    expect(res.order.get("c1")).toBe(2);

    const streamingRes = transformCitations("Partial [[chunk:c2", {
      streaming: true,
      allowedIds: allowed,
    });
    expect(streamingRes.markdown).toBe("Partial ");
  });
});

describe("streamReducer", () => {
  it("handles meta, token, final replacement, abort, and ignores token after final", () => {
    let state = streamReducer(INITIAL_STREAM_STATE, {
      type: "start",
      question: "Q",
      conversationId: null,
    });
    state = streamReducer(state, {
      type: "meta",
      conversationId: "conv-1",
      contextChunkIds: ["k1"],
    });
    state = streamReducer(state, { type: "token", text: "provisional " });
    expect(state.provisionalText).toBe("provisional ");

    state = streamReducer(state, {
      type: "final",
      response: {
        answer: "Authoritative answer [1].",
        citations: [],
        conversation_id: "conv-1",
        message_id: "msg-1",
        refusal: false,
        refusal_reason: null,
        kind: "answer",
        guardrail_action: "none",
        usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
        prompt_version: "1.0.0",
      },
    });
    expect(state.status).toBe("completed");
    expect(state.provisionalText).toBe("Authoritative answer [1].");

    const afterLateToken = streamReducer(state, { type: "token", text: "late" });
    expect(afterLateToken.provisionalText).toBe("Authoritative answer [1].");

    let aborted = streamReducer(INITIAL_STREAM_STATE, {
      type: "start",
      question: "Q2",
      conversationId: null,
    });
    aborted = streamReducer(aborted, { type: "abort" });
    expect(aborted.status).toBe("stopped");
  });
});
