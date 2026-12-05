import type { QueryResponse } from "../../api/client";
import type { StreamMode, StreamStage } from "../../api/sse";

export type StreamStatus = "idle" | "streaming" | "completed" | "stopped" | "error";

export interface StreamErrorInfo {
  code: string;
  message: string;
  requestId: string;
}

export interface StreamState {
  status: StreamStatus;
  question: string;
  conversationId: string | null;
  contextChunkIds: string[];
  /** True once the server's `meta` event arrived: retrieval is done, generation has started. */
  contextReady: boolean;
  /** How the server streams text: `validated` (checked before sending) or `provisional`. */
  streamMode: StreamMode | null;
  /** The latest `status` stage from the server; only sent in validated mode. */
  stage: StreamStage | null;
  provisionalText: string;
  finalResponse: QueryResponse | null;
  error: StreamErrorInfo | null;
}

export type StreamAction =
  | { type: "start"; question: string; conversationId: string | null }
  | {
      type: "meta";
      conversationId: string;
      contextChunkIds: string[];
      streamMode?: StreamMode | null;
    }
  | { type: "status"; stage: StreamStage }
  | { type: "token"; text: string }
  | { type: "final"; response: QueryResponse }
  | { type: "error"; error: StreamErrorInfo }
  | { type: "abort" }
  | { type: "reset" };

export const INITIAL_STREAM_STATE: StreamState = {
  status: "idle",
  question: "",
  conversationId: null,
  contextChunkIds: [],
  contextReady: false,
  streamMode: null,
  stage: null,
  provisionalText: "",
  finalResponse: null,
  error: null,
};

export function streamReducer(state: StreamState, action: StreamAction): StreamState {
  switch (action.type) {
    case "start":
      return {
        status: "streaming",
        question: action.question,
        conversationId: action.conversationId,
        contextChunkIds: [],
        contextReady: false,
        streamMode: null,
        stage: null,
        provisionalText: "",
        finalResponse: null,
        error: null,
      };
    case "status":
      if (state.status !== "streaming") return state;
      return { ...state, stage: action.stage };
    case "meta":
      if (state.status !== "streaming") return state;
      return {
        ...state,
        conversationId: action.conversationId || state.conversationId,
        contextChunkIds: action.contextChunkIds,
        contextReady: true,
        streamMode: action.streamMode ?? null,
      };
    case "token":
      if (state.status !== "streaming") return state;
      return {
        ...state,
        provisionalText: state.provisionalText + action.text,
      };
    case "final":
      if (state.status === "stopped") return state;
      return {
        ...state,
        status: "completed",
        conversationId: action.response.conversation_id,
        provisionalText: action.response.answer,
        finalResponse: action.response,
        error: null,
      };
    case "error":
      return {
        ...state,
        status: "error",
        error: action.error,
      };
    case "abort":
      if (state.status !== "streaming") return state;
      return {
        ...state,
        status: "stopped",
      };
    case "reset":
      return INITIAL_STREAM_STATE;
    default:
      return state;
  }
}
