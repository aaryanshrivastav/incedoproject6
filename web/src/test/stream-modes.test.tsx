import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { parseSseStream, type SseEvent } from "../api/sse";
import { MarkdownAnswer } from "../features/chat/MarkdownAnswer";
import { INITIAL_STREAM_STATE, streamReducer } from "../features/chat/streamReducer";

function streamOf(text: string): ReadableStream<Uint8Array> {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(text));
      controller.close();
    },
  });
}

async function parse(text: string): Promise<SseEvent[]> {
  const events: SseEvent[] = [];
  await parseSseStream(streamOf(text), (ev) => events.push(ev));
  return events;
}

describe("status and stream_mode events", () => {
  it("parses status stages and the stream mode on meta", async () => {
    const events = await parse(
      'event: status\ndata: {"stage":"retrieving"}\n\n' +
        'event: meta\ndata: {"conversation_id":"c1","context_chunk_ids":[],"stream_mode":"validated"}\n\n' +
        'event: status\ndata: {"stage":"checking"}\n\n',
    );
    expect(events).toEqual([
      { type: "status", stage: "retrieving" },
      { type: "meta", conversation_id: "c1", context_chunk_ids: [], stream_mode: "validated" },
      { type: "status", stage: "checking" },
    ]);
  });

  it("ignores unknown stages and treats a missing mode as unknown", async () => {
    const events = await parse(
      'event: status\ndata: {"stage":"mystery"}\n\n' +
        'event: meta\ndata: {"conversation_id":"c1","context_chunk_ids":[]}\n\n',
    );
    expect(events).toHaveLength(1);
    expect(events[0]).toMatchObject({ type: "meta", stream_mode: null });
  });
});

describe("stream reducer stages", () => {
  const started = streamReducer(INITIAL_STREAM_STATE, {
    type: "start",
    question: "q",
    conversationId: null,
  });

  it("tracks the stage and the mode, and clears both for a new question", () => {
    const checking = streamReducer(
      streamReducer(started, {
        type: "meta",
        conversationId: "c1",
        contextChunkIds: [],
        streamMode: "validated",
      }),
      { type: "status", stage: "checking" },
    );
    expect(checking.stage).toBe("checking");
    expect(checking.streamMode).toBe("validated");

    const restarted = streamReducer(checking, { type: "start", question: "q2", conversationId: null });
    expect(restarted.stage).toBeNull();
    expect(restarted.streamMode).toBeNull();
  });

  it("ignores a status event when no stream is running", () => {
    expect(streamReducer(INITIAL_STREAM_STATE, { type: "status", stage: "checking" })).toBe(
      INITIAL_STREAM_STATE,
    );
  });
});

describe("provisional styling", () => {
  it("dims streaming text only while it is provisional", () => {
    const dimmed = render(<MarkdownAnswer text="Hello" streaming provisional />);
    expect(dimmed.container.firstElementChild?.className).toContain("opacity-90");

    const checked = render(<MarkdownAnswer text="Hello" streaming provisional={false} />);
    expect(checked.container.firstElementChild?.className).not.toContain("opacity-90");
  });
});
