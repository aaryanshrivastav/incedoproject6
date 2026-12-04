import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  api,
  clearStoredToken,
  getStoredToken,
  setStoredToken,
  setUnauthorizedHandler,
  type MeResponse,
} from "../../api/client";

export interface AuthState {
  token: string | null;
  me: MeResponse | null;
  isLoading: boolean;
  signInWithToken: (token: string) => Promise<MeResponse>;
  signOut: () => void;
  hasRole: (minimum: "reader" | "editor" | "admin") => boolean;
}

const ROLE_ORDER: Record<string, number> = {
  reader: 1,
  editor: 2,
  admin: 3,
};

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setToken] = useState<string | null>(() => getStoredToken());
  const [me, setMe] = useState<MeResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(() => Boolean(getStoredToken()));
  const queryClient = useQueryClient();

  // Everything fetched for one identity (hubs, conversations, documents) lives in the shared
  // query cache. It must never outlive that identity: the next person to sign in on this tab
  // would otherwise see the previous account's data until their own requests finish.
  const forgetSessionData = useCallback(() => {
    void queryClient.cancelQueries();
    queryClient.clear();
    clearStoredToken();
  }, [queryClient]);

  const signOut = useCallback(() => {
    forgetSessionData();
    setToken(null);
    setMe(null);
  }, [forgetSessionData]);

  useEffect(() => {
    setUnauthorizedHandler(signOut);
    return () => setUnauthorizedHandler(null);
  }, [signOut]);

  useEffect(() => {
    if (!token) {
      setIsLoading(false);
      return;
    }
    let cancelled = false;
    setIsLoading(true);
    api
      .getMe(token)
      .then((profile) => {
        if (!cancelled) {
          setMe(profile);
        }
      })
      .catch(() => {
        if (!cancelled) {
          forgetSessionData();
          setToken(null);
          setMe(null);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [token, forgetSessionData]);

  const signInWithToken = useCallback(
    async (rawToken: string) => {
      const trimmed = rawToken.trim();
      const profile = await api.getMe(trimmed);
      // A new sign-in starts from nothing, even if the previous session was never signed out.
      forgetSessionData();
      setStoredToken(trimmed);
      setToken(trimmed);
      setMe(profile);
      return profile;
    },
    [forgetSessionData],
  );

  const hasRole = useCallback(
    (minimum: "reader" | "editor" | "admin") => {
      const roles = me?.roles ?? [];
      const minRank = ROLE_ORDER[minimum] ?? 99;
      return roles.some((r) => (ROLE_ORDER[r] ?? 0) >= minRank);
    },
    [me],
  );

  const value = useMemo<AuthState>(
    () => ({ token, me, isLoading, signInWithToken, signOut, hasRole }),
    [token, me, isLoading, signInWithToken, signOut, hasRole],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
