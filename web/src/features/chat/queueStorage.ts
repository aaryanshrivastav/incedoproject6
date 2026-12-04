/**
 * Browser-side storage for the chat message queue.
 *
 * Questions waiting to be answered (plus the one being answered, until its answer arrives) are
 * kept in sessionStorage so a reload does not lose them. sessionStorage is per tab, is gone when
 * the tab closes, and is wiped on sign-out (`clearAllQueues`, called from `clearStoredToken`).
 * Only the question text is stored: no answers, document text or tokens.
 */

export const MAX_QUEUED_MESSAGES = 3;
export const MAX_QUEUED_CHARS = 2000;
export const QUEUE_KEY_PREFIX = "kb_queue:";

export interface QueuedMessage {
  id: string;
  text: string;
}

export interface QueueScope {
  userId: string;
  hubId: string;
  /** A conversation id, or "new" before the first answer has created one. */
  conversationKey: string;
}

function keyFor(scope: QueueScope): string {
  return `${QUEUE_KEY_PREFIX}${scope.userId}:${scope.hubId}:${scope.conversationKey}`;
}

function isQueuedMessage(value: unknown): value is QueuedMessage {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return typeof v.id === "string" && typeof v.text === "string" && v.text.trim().length > 0;
}

/** Read a scope's queue. Anything malformed or oversized is dropped, never thrown. */
export function loadQueue(scope: QueueScope): QueuedMessage[] {
  try {
    const raw = sessionStorage.getItem(keyFor(scope));
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(isQueuedMessage)
      // One in-flight question plus the waiting ones.
      .slice(0, MAX_QUEUED_MESSAGES + 1)
      .map((m) => ({ id: m.id, text: m.text.slice(0, MAX_QUEUED_CHARS) }));
  } catch {
    return [];
  }
}

/** Write a scope's queue; an empty queue removes the key. */
export function saveQueue(scope: QueueScope, items: QueuedMessage[]): void {
  try {
    if (items.length === 0) sessionStorage.removeItem(keyFor(scope));
    else sessionStorage.setItem(keyFor(scope), JSON.stringify(items));
  } catch {
    // Storage can be unavailable (private mode, quota): the queue then lives in memory only.
  }
}

function removeKeys(prefix: string): void {
  try {
    for (let i = sessionStorage.length - 1; i >= 0; i--) {
      const key = sessionStorage.key(i);
      if (key?.startsWith(prefix)) sessionStorage.removeItem(key);
    }
  } catch {
    // ignore
  }
}

/** Drop every queue of one user in one hub (switching hubs clears the queue). */
export function clearHubQueues(userId: string, hubId: string): void {
  removeKeys(`${QUEUE_KEY_PREFIX}${userId}:${hubId}:`);
}

/** Drop every stored queue (sign-out). */
export function clearAllQueues(): void {
  removeKeys(QUEUE_KEY_PREFIX);
}

export function newQueueId(): string {
  const c = globalThis.crypto;
  return typeof c?.randomUUID === "function"
    ? c.randomUUID()
    : `q-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}
