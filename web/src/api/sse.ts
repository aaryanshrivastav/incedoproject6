import {
  ApiError,
  buildApiUrl,
  clearStoredToken,
  getStoredToken,
  parseApiErrorResponse,
  type QueryResponse,
} from "./client";

export type StreamMode = "validated" | "provisional";
export type StreamStage = "retrieving" | "generating" | "checking";

export interface SseMetaEvent {
  type: "meta";
  conversation_id: string;
  context_chunk_ids: string[];
  /** Absent on servers older than the guarded stream; treated as provisional by the UI. */
  stream_mode: StreamMode | null;
}

export interface SseStatusEvent {
  type: "status";
  stage: StreamStage;
}

export interface SseTokenEvent {
  type: "token";
  text: string;
}

export interface SseFinalEvent {
  type: "final";
  response: QueryResponse;
}

export interface SseErrorEvent {
  type: "error";
  code: string;
  message: string;
  request_id: string;
}

export type SseEvent =
  | SseMetaEvent
  | SseStatusEvent
  | SseTokenEvent
  | SseFinalEvent
  | SseErrorEvent;

function dispatchBlock(block: string, onEvent: (ev: SseEvent) => void): void {
  const lines = block.split(/\r?\n/);
  let eventName = "";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).replace(/^ /, ""));
    }
  }

  if (dataLines.length === 0) return;
  const rawData = dataLines.join("\n");

  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(rawData) as Record<string, unknown>;
  } catch {
    return;
  }

  if (eventName === "meta") {
    onEvent({
      type: "meta",
      conversation_id: String(parsed.conversation_id ?? ""),
      context_chunk_ids: Array.isArray(parsed.context_chunk_ids)
        ? parsed.context_chunk_ids.map(String)
        : [],
      stream_mode:
        parsed.stream_mode === "validated" || parsed.stream_mode === "provisional"
          ? parsed.stream_mode
          : null,
    });
  } else if (eventName === "status") {
    if (
      parsed.stage === "retrieving" ||
      parsed.stage === "generating" ||
      parsed.stage === "checking"
    ) {
      onEvent({ type: "status", stage: parsed.stage });
    }
  } else if (eventName === "token") {
    onEvent({
      type: "token",
      text: String(parsed.text ?? ""),
    });
  } else if (eventName === "final") {
    onEvent({
      type: "final",
      response: parsed as unknown as QueryResponse,
    });
  } else if (eventName === "error") {
    onEvent({
      type: "error",
      code: String(parsed.code ?? "internal_error"),
      message: String(parsed.message ?? "Stream error"),
      request_id: String(parsed.request_id ?? ""),
    });
  }
}

export async function parseSseStream(
  stream: ReadableStream<Uint8Array>,
  onEvent: (ev: SseEvent) => void,
): Promise<void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      while (true) {
        const crlfIdx = buffer.indexOf("\r\n\r\n");
        const lfIdx = buffer.indexOf("\n\n");
        let splitIdx = -1;
        let sepLen = 0;

        if (crlfIdx !== -1 && (lfIdx === -1 || crlfIdx < lfIdx)) {
          splitIdx = crlfIdx;
          sepLen = 4;
        } else if (lfIdx !== -1) {
          splitIdx = lfIdx;
          sepLen = 2;
        }

        if (splitIdx === -1) break;
        const block = buffer.slice(0, splitIdx);
        buffer = buffer.slice(splitIdx + sepLen);
        if (block.trim()) {
          dispatchBlock(block, onEvent);
        }
      }
    }

    buffer += decoder.decode();
    if (buffer.trim()) {
      dispatchBlock(buffer, onEvent);
    }
  } finally {
    reader.releaseLock();
  }
}

export async function streamHubQuery(params: {
  hubId: string;
  question: string;
  conversationId?: string | null;
  signal?: AbortSignal;
  onEvent: (ev: SseEvent) => void;
  onUnauthorized?: () => void;
}): Promise<void> {
  const token = getStoredToken();
  const headers = new Headers({
    "Content-Type": "application/json",
    Accept: "text/event-stream",
  });
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  let res: Response;
  try {
    res = await fetch(buildApiUrl(`/v1/hubs/${params.hubId}/query`), {
      method: "POST",
      headers,
      signal: params.signal,
      body: JSON.stringify({
        question: params.question,
        conversation_id: params.conversationId ?? null,
        stream: true,
      }),
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ApiError({
      status: 0,
      code: "network_error",
      message: err instanceof Error ? err.message : "Network request failed.",
    });
  }

  if (!res.ok) {
    const apiErr = await parseApiErrorResponse(res);
    if (res.status === 401) {
      clearStoredToken();
      params.onUnauthorized?.();
    }
    throw apiErr;
  }

  if (!res.body) {
    throw new ApiError({
      status: 500,
      code: "internal_error",
      message: "Streaming response body was empty.",
    });
  }

  await parseSseStream(res.body, params.onEvent);
}
