import { afterEach, describe, expect, it } from "vitest";
import { clearStoredToken } from "../api/client";
import {
  clearAllQueues,
  clearHubQueues,
  loadQueue,
  MAX_QUEUED_CHARS,
  MAX_QUEUED_MESSAGES,
  saveQueue,
  type QueueScope,
} from "../features/chat/queueStorage";

const SCOPE: QueueScope = { userId: "u1", hubId: "h1", conversationKey: "c1" };

afterEach(() => sessionStorage.clear());

describe("queue storage", () => {
  it("round-trips a queue and removes the key when it becomes empty", () => {
    saveQueue(SCOPE, [{ id: "a", text: "Hello" }]);
    expect(loadQueue(SCOPE)).toEqual([{ id: "a", text: "Hello" }]);

    saveQueue(SCOPE, []);
    expect(sessionStorage.length).toBe(0);
  });

  it("keeps queues of different users, hubs and conversations apart", () => {
    saveQueue(SCOPE, [{ id: "a", text: "mine" }]);

    expect(loadQueue({ ...SCOPE, userId: "u2" })).toEqual([]);
    expect(loadQueue({ ...SCOPE, hubId: "h2" })).toEqual([]);
    expect(loadQueue({ ...SCOPE, conversationKey: "new" })).toEqual([]);
  });

  it.each([
    ["not json", "{oops"],
    ["not an array", JSON.stringify({ id: "a", text: "x" })],
    ["a string", JSON.stringify("hello")],
  ])("treats %s as an empty queue", (_name, raw) => {
    sessionStorage.setItem("kb_queue:u1:h1:c1", raw);

    expect(loadQueue(SCOPE)).toEqual([]);
  });

  it("drops malformed entries and caps count and length", () => {
    const long = "x".repeat(MAX_QUEUED_CHARS + 50);
    const entries = [
      { id: "a", text: long },
      { id: 5, text: "bad id" },
      { id: "b", text: "   " },
      null,
      ...Array.from({ length: 6 }, (_, i) => ({ id: `n${i}`, text: `q${i}` })),
    ];
    sessionStorage.setItem("kb_queue:u1:h1:c1", JSON.stringify(entries));

    const loaded = loadQueue(SCOPE);

    expect(loaded[0]!.text).toHaveLength(MAX_QUEUED_CHARS);
    expect(loaded.every((m) => typeof m.id === "string")).toBe(true);
    expect(loaded.length).toBeLessThanOrEqual(MAX_QUEUED_MESSAGES + 1);
  });

  it("clears one hub's queues for one user and leaves everything else", () => {
    saveQueue(SCOPE, [{ id: "a", text: "h1 c1" }]);
    saveQueue({ ...SCOPE, conversationKey: "new" }, [{ id: "b", text: "h1 new" }]);
    saveQueue({ ...SCOPE, hubId: "h2" }, [{ id: "c", text: "h2" }]);
    saveQueue({ ...SCOPE, userId: "u2" }, [{ id: "d", text: "other user" }]);

    clearHubQueues("u1", "h1");

    expect(loadQueue(SCOPE)).toEqual([]);
    expect(loadQueue({ ...SCOPE, conversationKey: "new" })).toEqual([]);
    expect(loadQueue({ ...SCOPE, hubId: "h2" })).toHaveLength(1);
    expect(loadQueue({ ...SCOPE, userId: "u2" })).toHaveLength(1);
  });

  it("is wiped by sign-out, so the next user never sees a stored question", () => {
    saveQueue(SCOPE, [{ id: "a", text: "private" }]);
    sessionStorage.setItem("unrelated", "keep");

    clearStoredToken();

    expect(loadQueue(SCOPE)).toEqual([]);
    expect(sessionStorage.getItem("unrelated")).toBe("keep");
    clearAllQueues();
  });
});
