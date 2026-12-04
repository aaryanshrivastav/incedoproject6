/** Central application constants (D-040). */
export const APP_NAME = "KnowledgeHubris";

export const API_BASE_URL: string =
  import.meta.env.VITE_API_BASE_URL ?? "";

export const GOOGLE_CLIENT_ID: string =
  import.meta.env.VITE_GOOGLE_CLIENT_ID ?? "";
export const GUEST_USER_PREFIX = "guest:"; // mirrors the API: guest user ids start with this
