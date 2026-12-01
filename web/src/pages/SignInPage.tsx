import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { api, ApiError, probeDevTokenAvailable } from "../api/client";
import { ArrowRightIcon, LockIcon, LogoMarkIcon, SparklesIcon } from "../components/icons";
import { Badge } from "../components/ui/Badge";
import { Banner } from "../components/ui/Banner";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";
import { Input } from "../components/ui/Input";
import { Select } from "../components/ui/Select";
import { Textarea } from "../components/ui/Textarea";
import { API_BASE_URL, APP_NAME, GOOGLE_CLIENT_ID } from "../config";
import { useAuth } from "../features/auth/AuthContext";

interface GoogleAccountsId {
  initialize: (cfg: {
    client_id: string;
    callback: (resp: { credential?: string }) => void;
  }) => void;
  renderButton: (el: HTMLElement, opts: Record<string, unknown>) => void;
}

declare global {
  interface Window {
    google?: { accounts?: { id?: GoogleAccountsId } };
  }
}

export function SignInPage() {
  const { signInWithToken } = useAuth();
  const navigate = useNavigate();

  const [tokenInput, setTokenInput] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [requestId, setRequestId] = useState<string | undefined>(undefined);
  const [submitting, setSubmitting] = useState(false);
  const [guestLoading, setGuestLoading] = useState(false);

  const [devAvailable, setDevAvailable] = useState(false);
  const [devUserId, setDevUserId] = useState("dev-user");
  const [devRole, setDevRole] = useState<"reader" | "editor" | "admin">("admin");
  const [devTags, setDevTags] = useState("");
  const [devLoading, setDevLoading] = useState(false);

  const googleBtnRef = useRef<HTMLDivElement>(null);

  const handleGoogleCredential = useCallback(
    async (credential: string) => {
      setSubmitting(true);
      setError(null);
      setRequestId(undefined);
      try {
        const res = await api.signInWithGoogle(credential);
        await signInWithToken(res.access_token);
        navigate("/chat", { replace: true });
      } catch (err) {
        if (err instanceof ApiError) {
          setError(err.message);
          setRequestId(err.requestId || undefined);
        } else {
          setError("Google sign-in failed.");
        }
      } finally {
        setSubmitting(false);
      }
    },
    [navigate, signInWithToken],
  );

  useEffect(() => {
    document.title = `Sign in — ${APP_NAME}`;
    let cancelled = false;
    probeDevTokenAvailable().then((ok) => {
      if (!cancelled) setDevAvailable(ok);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!GOOGLE_CLIENT_ID) return;

    const initGoogle = () => {
      const gis = window.google?.accounts?.id;
      const target = googleBtnRef.current;
      if (!gis || !target) return;
      gis.initialize({
        client_id: GOOGLE_CLIENT_ID,
        callback: (resp) => {
          if (resp.credential) {
            void handleGoogleCredential(resp.credential);
          }
        },
      });
      target.innerHTML = "";
      gis.renderButton(target, {
        theme: "outline",
        size: "large",
        width: 360,
        text: "continue_with",
      });
    };

    if (window.google?.accounts?.id) {
      initGoogle();
      return;
    }

    const script = document.createElement("script");
    script.src = "https://accounts.google.com/gsi/client";
    script.async = true;
    script.defer = true;
    script.onload = initGoogle;
    document.head.appendChild(script);
  }, [handleGoogleCredential]);

  const handleGuestSignIn = async () => {
    setGuestLoading(true);
    setError(null);
    setRequestId(undefined);
    try {
      const res = await api.signInAsGuest();
      await signInWithToken(res.access_token);
      navigate("/chat", { replace: true });
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
        setRequestId(err.requestId || undefined);
      } else {
        setError("Could not start guest session.");
      }
    } finally {
      setGuestLoading(false);
    }
  };

  const handleContinue = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = tokenInput.trim();
    if (!trimmed) {
      setError("Please paste an access token.");
      setRequestId(undefined);
      return;
    }
    setSubmitting(true);
    setError(null);
    setRequestId(undefined);
    try {
      await signInWithToken(trimmed);
      navigate("/chat", { replace: true });
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
        setRequestId(err.requestId || undefined);
      } else {
        setError("Failed to validate access token.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleDevToken = async (e: FormEvent) => {
    e.preventDefault();
    setDevLoading(true);
    setError(null);
    setRequestId(undefined);
    try {
      const tags = devTags
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean);
      const res = await api.issueDevToken({
        user_id: devUserId.trim() || "dev-user",
        roles: [devRole],
        tags,
        ttl_seconds: 3600,
      });
      await signInWithToken(res.access_token);
      navigate("/chat", { replace: true });
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
        setRequestId(err.requestId || undefined);
      } else {
        setError("Could not issue development token.");
      }
    } finally {
      setDevLoading(false);
    }
  };

  const endpointLabel = API_BASE_URL || "SAME-ORIGIN PROXY";

  return (
    <div className="flex min-h-screen flex-col bg-canvas">
      <header className="flex h-14 items-center justify-between border-b border-border-subtle px-6">
        <div className="flex items-center gap-2.5">
          <span className="flex h-7 w-7 items-center justify-center rounded-sm bg-accent-primary text-accent-foreground">
            <LogoMarkIcon className="h-4 w-4" />
          </span>
          <span className="text-sm font-semibold tracking-tight text-ink-primary">
            {APP_NAME}
          </span>
          {devAvailable && <Badge tone="neutral">DEV</Badge>}
        </div>
      </header>

      <main className="flex flex-1 flex-col items-center justify-center px-4 py-12">
        <div className="w-full max-w-md space-y-4">
          <div className="flex justify-center">
            <Badge tone="neutral" className="gap-1.5 px-2.5 py-1">
              <span className="h-2 w-2 rounded-full bg-status-success" aria-hidden="true" />
              <span>API: {endpointLabel}</span>
            </Badge>
          </div>

          <Card className="p-5">
            <div className="mb-4 space-y-1">
              <div className="flex items-center gap-2">
                <span className="flex h-6 w-6 items-center justify-center rounded-sm bg-accent-primary text-accent-foreground">
                  <LogoMarkIcon className="h-3.5 w-3.5" />
                </span>
                <h1 className="font-mono text-sm font-semibold uppercase tracking-wide text-ink-primary">
                  {APP_NAME}
                </h1>
              </div>
              <p className="text-sm text-ink-secondary">
                Sign in to your private workspace or start an isolated guest session.
              </p>
            </div>

            {error && (
              <Banner
                tone="error"
                title="Authentication failed"
                description={error}
                requestId={requestId}
                className="mb-4"
              />
            )}

            <div className="space-y-3">
              {GOOGLE_CLIENT_ID && (
                <div ref={googleBtnRef} className="flex min-h-[40px] justify-center" />
              )}

              <Button
                type="button"
                variant="secondary"
                disabled={guestLoading || submitting}
                onClick={handleGuestSignIn}
                className="w-full"
              >
                <SparklesIcon className="h-4 w-4 text-accent-primary" />
                <span>{guestLoading ? "Starting guest session..." : "Continue as Guest"}</span>
              </Button>
              <p className="text-center font-mono text-[11px] text-ink-secondary">
                Guest sessions are isolated to this browser tab only.
              </p>
            </div>

            <div className="mt-5 border-t border-border-subtle pt-4">
              <form onSubmit={handleContinue} className="space-y-3">
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="access-token-input"
                    className="text-xs font-medium text-ink-primary"
                  >
                    Paste access token
                  </label>
                  <span className="font-mono text-[11px] text-ink-secondary">JWT · BEARER</span>
                </div>

                <Textarea
                  id="access-token-input"
                  rows={3}
                  value={tokenInput}
                  onChange={(e) => setTokenInput(e.target.value)}
                  placeholder="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
                  className="bg-surface-1 font-mono text-xs"
                />

                <div className="flex items-center justify-between text-[11px] font-mono text-ink-secondary">
                  <span className="tabular-nums">{tokenInput.length} characters</span>
                  <span className="inline-flex items-center gap-1">
                    <LockIcon className="h-3 w-3" />
                    Stored in sessionStorage only
                  </span>
                </div>

                <Button
                  type="submit"
                  variant="primary"
                  disabled={submitting || !tokenInput.trim()}
                  className="w-full"
                >
                  <span>{submitting ? "Validating..." : "Continue"}</span>
                  <ArrowRightIcon className="h-4 w-4" />
                </Button>
              </form>
            </div>

            {devAvailable && (
              <div className="mt-5 border-t border-border-subtle pt-4">
                <p className="mb-3 text-xs font-medium text-ink-secondary">
                  Local dev token generator
                </p>
                <form onSubmit={handleDevToken} className="space-y-2.5">
                  <div className="grid grid-cols-2 gap-2">
                    <Input
                      label="User ID"
                      value={devUserId}
                      onChange={(e) => setDevUserId(e.target.value)}
                    />
                    <Select
                      label="Role"
                      value={devRole}
                      onChange={(e) =>
                        setDevRole(e.target.value as "reader" | "editor" | "admin")
                      }
                      options={[
                        { value: "reader", label: "reader" },
                        { value: "editor", label: "editor" },
                        { value: "admin", label: "admin" },
                      ]}
                    />
                  </div>
                  <Input
                    label="ACL Tags (comma-separated)"
                    value={devTags}
                    onChange={(e) => setDevTags(e.target.value)}
                    placeholder="eng, finance"
                  />
                  <Button
                    type="submit"
                    variant="secondary"
                    disabled={devLoading}
                    className="w-full"
                  >
                    {devLoading ? "Issuing token..." : "Generate & Sign In"}
                  </Button>
                </form>
              </div>
            )}
          </Card>
        </div>
      </main>
    </div>
  );
}
