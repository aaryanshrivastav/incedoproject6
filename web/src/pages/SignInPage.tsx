import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, ApiError } from "../api/client";
import { LogoMarkIcon, SparklesIcon } from "../components/icons";
import { Banner } from "../components/ui/Banner";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";
import { APP_NAME, GOOGLE_CLIENT_ID } from "../config";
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

  const [error, setError] = useState<string | null>(null);
  const [requestId, setRequestId] = useState<string | undefined>(undefined);
  const [submitting, setSubmitting] = useState(false);
  const [guestLoading, setGuestLoading] = useState(false);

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
      // Match the guest button: full container width (Google accepts 200-400 px).
      const width = Math.min(400, Math.max(200, Math.round(target.clientWidth)));
      gis.renderButton(target, {
        theme: "outline",
        size: "large",
        shape: "rectangular",
        width,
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
        </div>
      </header>

      <main className="flex flex-1 flex-col items-center justify-center px-4 py-12">
        <div className="w-full max-w-md space-y-4">
          <Card className="p-5">
            <div className="mb-4 space-y-1">
              <h1 className="font-mono text-sm font-semibold uppercase tracking-wide text-ink-primary">
                {APP_NAME}
              </h1>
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
                <div ref={googleBtnRef} className="flex h-10 w-full justify-center" />
              )}

              <Button
                type="button"
                variant="secondary"
                disabled={guestLoading || submitting}
                onClick={handleGuestSignIn}
                className="h-10 w-full"
              >
                <SparklesIcon className="h-4 w-4 text-accent-primary" />
                <span>{guestLoading ? "Starting guest session..." : "Continue as Guest"}</span>
              </Button>
              <p className="text-center font-mono text-[11px] text-ink-secondary">
                Guest sessions are isolated to this browser tab only.
              </p>
            </div>

          </Card>
        </div>
      </main>
    </div>
  );
}
