import { API_BASE_URL } from "../config";
import type { components, operations } from "./schema";
import { clearAllQueues } from "../features/chat/queueStorage";

export type MeResponse = components["schemas"]["MeResponse"];
export type HubItem = components["schemas"]["HubItemResponse"];
export type HubListResponse =
  operations["list_hubs_v1_hubs_get"]["responses"][200]["content"]["application/json"];
export type HubCreateResponse =
  operations["create_hub_v1_hubs_post"]["responses"][201]["content"]["application/json"];
export type DocumentItem = components["schemas"]["DocumentItemResponse"];
export type DocumentListResponse = components["schemas"]["DocumentListResponse"];
export type DocumentUploadResponse = components["schemas"]["DocumentUploadResponse"];
export type DocumentPatchRequest = components["schemas"]["DocumentPatchRequest"];
export type DocumentScope = components["schemas"]["DocumentScope"];
export type QueryRequest = components["schemas"]["QueryRequest"];
export type QueryResponse = components["schemas"]["QueryResponse"];
export type CitationItem = components["schemas"]["CitationResponse"];
export type RefusalReason = components["schemas"]["RefusalReason"];
export type ConversationSummary = components["schemas"]["ConversationSummaryResponse"];
export type ConversationListResponse = components["schemas"]["ConversationListResponse"];
export type ConversationDetail = components["schemas"]["ConversationDetailResponse"];
export type MessageItem = components["schemas"]["MessageResponse"];
export type ConversationRenameResponse = components["schemas"]["ConversationRenameResponse"];
export type FeedbackRequest = components["schemas"]["FeedbackRequest"];
export type FeedbackResponse = components["schemas"]["FeedbackResponse"];
export type AuthTokenResponse = components["schemas"]["AuthTokenResponse"];

const TOKEN_STORAGE_KEY = "kb_access_token";
const ACTIVE_HUB_KEY = "kb_active_hub_id";
const LAST_CHAT_KEY_PREFIX = "kb_last_conversation:";

/**
 * Development bearer token storage in sessionStorage only.
 * Production deployments would authenticate via an external identity provider.
 */
export function getStoredToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredToken(token: string): void {
  sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
}

export function clearStoredToken(): void {
  try {
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    sessionStorage.removeItem(ACTIVE_HUB_KEY);
    for (let i = sessionStorage.length - 1; i >= 0; i--) {
      const key = sessionStorage.key(i);
      if (key?.startsWith(LAST_CHAT_KEY_PREFIX)) sessionStorage.removeItem(key);
    }
    clearAllQueues();
  } catch {
    // ignore storage errors in restricted environments
  }
}

/** The conversation the user last had open in a hub, so leaving Chat and returning resumes it. */
export function getLastConversationId(hubId: string): string | null {
  try {
    return sessionStorage.getItem(`${LAST_CHAT_KEY_PREFIX}${hubId}`);
  } catch {
    return null;
  }
}

export function setLastConversationId(hubId: string, conversationId: string | null): void {
  try {
    const key = `${LAST_CHAT_KEY_PREFIX}${hubId}`;
    if (conversationId) sessionStorage.setItem(key, conversationId);
    else sessionStorage.removeItem(key);
  } catch {
    // ignore
  }
}

/** The path "Chat" should open for a hub: the last conversation if there is one, else a new chat. */
export function chatPathFor(hubId: string | null | undefined): string {
  const last = hubId ? getLastConversationId(hubId) : null;
  return last ? `/chat/${last}` : "/chat";
}

export function getStoredHubId(): string | null {
  try {
    return sessionStorage.getItem(ACTIVE_HUB_KEY);
  } catch {
    return null;
  }
}

export function setStoredHubId(hubId: string): void {
  try {
    sessionStorage.setItem(ACTIVE_HUB_KEY, hubId);
  } catch {
    // ignore
  }
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string;
  readonly retryAfterSeconds?: number;

  constructor(params: {
    status: number;
    code: string;
    message: string;
    requestId?: string;
    retryAfterSeconds?: number;
  }) {
    super(params.message);
    this.name = "ApiError";
    this.status = params.status;
    this.code = params.code;
    this.requestId = params.requestId ?? "";
    this.retryAfterSeconds = params.retryAfterSeconds;
  }
}

let unauthorizedHandler: (() => void) | null = null;

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  unauthorizedHandler = handler;
}

export function buildApiUrl(path: string): string {
  if (!API_BASE_URL) return path;
  return `${API_BASE_URL.replace(/\/+$/, "")}${path}`;
}

function parseRetryAfter(headerValue: string | null): number | undefined {
  if (!headerValue) return undefined;
  const secs = Number(headerValue);
  if (Number.isFinite(secs) && secs >= 0) return Math.ceil(secs);
  return undefined;
}

export async function parseApiErrorResponse(res: Response): Promise<ApiError> {
  const retryAfterSeconds =
    res.status === 429 ? parseRetryAfter(res.headers.get("Retry-After")) : undefined;

  let code = res.status === 401 ? "unauthorized" : "http_error";
  let message = res.statusText || `Request failed with status ${res.status}`;
  let requestId = res.headers.get("X-Request-ID") ?? "";

  try {
    const data = (await res.json()) as {
      error?: { code?: string; message?: string; request_id?: string };
    };
    if (data?.error) {
      code = data.error.code ?? code;
      message = data.error.message ?? message;
      requestId = data.error.request_id ?? requestId;
    }
  } catch {
    // Non-JSON error body
  }

  return new ApiError({
    status: res.status,
    code,
    message,
    requestId,
    retryAfterSeconds,
  });
}

export interface ApiFetchOptions extends RequestInit {
  tokenOverride?: string | null;
}

export async function apiFetch<T>(path: string, options: ApiFetchOptions = {}): Promise<T> {
  const { tokenOverride, headers: customHeaders, ...rest } = options;
  const token = tokenOverride !== undefined ? tokenOverride : getStoredToken();
  const headers = new Headers(customHeaders);

  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (rest.body && !(rest.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let res: Response;
  try {
    res = await fetch(buildApiUrl(path), { ...rest, headers });
  } catch (err) {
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
      unauthorizedHandler?.();
    }
    throw apiErr;
  }

  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

export const api = {
  getMe: (tokenOverride?: string) => apiFetch<MeResponse>("/v1/me", { tokenOverride }),

  listHubs: () => apiFetch<HubListResponse>("/v1/hubs"),

  createHub: (name: string) =>
    apiFetch<HubCreateResponse>("/v1/hubs", {
      method: "POST",
      body: JSON.stringify({ name }),
    }),

  listDocuments: (hubId: string, params?: { limit?: number; cursor?: string | null }) => {
    const qs = new URLSearchParams();
    if (params?.limit) qs.set("limit", String(params.limit));
    if (params?.cursor) qs.set("cursor", params.cursor);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<DocumentListResponse>(`/v1/hubs/${hubId}/documents${suffix}`);
  },

  uploadDocument: (
    hubId: string,
    payload: { file: File; scope: DocumentScope; aclTags: string[] },
  ) => {
    const form = new FormData();
    form.append("file", payload.file);
    form.append("scope", payload.scope);
    for (const tag of payload.aclTags) {
      form.append("acl_tags", tag);
    }
    return apiFetch<DocumentUploadResponse>(`/v1/hubs/${hubId}/documents`, {
      method: "POST",
      body: form,
    });
  },

  patchDocument: (documentId: string, body: DocumentPatchRequest) =>
    apiFetch<DocumentItem>(`/v1/documents/${documentId}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),

  deleteDocument: (hubId: string, documentId: string) =>
    apiFetch<void>(`/v1/hubs/${hubId}/documents/${documentId}`, { method: "DELETE" }),

  listConversations: (hubId: string, params?: { limit?: number; cursor?: string | null }) => {
    const qs = new URLSearchParams();
    if (params?.limit) qs.set("limit", String(params.limit));
    if (params?.cursor) qs.set("cursor", params.cursor);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<ConversationListResponse>(`/v1/hubs/${hubId}/conversations${suffix}`);
  },

  getConversation: (conversationId: string) =>
    apiFetch<ConversationDetail>(`/v1/conversations/${conversationId}`),

  renameConversation: (conversationId: string, title: string) =>
    apiFetch<ConversationRenameResponse>(`/v1/conversations/${conversationId}`, {
      method: "PATCH",
      body: JSON.stringify({ title }),
    }),

  submitFeedback: (body: FeedbackRequest) =>
    apiFetch<FeedbackResponse>("/v1/feedback", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  signInWithGoogle: (idToken: string) =>
    apiFetch<AuthTokenResponse>("/v1/auth/google", {
      method: "POST",
      body: JSON.stringify({ id_token: idToken }),
      tokenOverride: null,
    }),

  signInAsGuest: () =>
    apiFetch<AuthTokenResponse>("/v1/auth/guest", {
      method: "POST",
      tokenOverride: null,
    }),
};
