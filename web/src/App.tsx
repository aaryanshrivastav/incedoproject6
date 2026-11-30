import { lazy, Suspense, type ReactNode } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Skeleton } from "./components/ui/Skeleton";
import { AuthProvider, useAuth } from "./features/auth/AuthContext";
import { ChatPage } from "./pages/ChatPage";
import { KnowledgePage } from "./pages/KnowledgePage";
import { NotFoundForbiddenPage } from "./pages/NotFoundForbiddenPage";
import { SignInPage } from "./pages/SignInPage";

const DevComponentsPage = import.meta.env.DEV
  ? lazy(() =>
      import("./pages/DevComponentsPage").then((m) => ({ default: m.DevComponentsPage })),
    )
  : null;

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      staleTime: 10_000,
    },
  },
});

function RequireAuth({ children }: { children: ReactNode }) {
  const { token, me, isLoading } = useAuth();
  if (isLoading) {
    return (
      <div className="mx-auto max-w-md p-8">
        <Skeleton lines={4} />
      </div>
    );
  }
  if (!token || !me) {
    return <Navigate to="/signin" replace />;
  }
  return <>{children}</>;
}

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/signin" element={<SignInPage />} />
      <Route
        path="/chat/:conversationId?"
        element={
          <RequireAuth>
            <ChatPage />
          </RequireAuth>
        }
      />
      <Route
        path="/knowledge"
        element={
          <RequireAuth>
            <KnowledgePage />
          </RequireAuth>
        }
      />
      {DevComponentsPage && (
        <Route
          path="/__components"
          element={
            <Suspense fallback={<Skeleton lines={4} />}>
              <DevComponentsPage />
            </Suspense>
          }
        />
      )}
      <Route path="/" element={<Navigate to="/chat" replace />} />
      <Route path="*" element={<NotFoundForbiddenPage status={404} />} />
    </Routes>
  );
}

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </QueryClientProvider>
  );
}
