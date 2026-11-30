import { Link } from "react-router-dom";
import { LockIcon } from "../components/icons";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";

export function NotFoundForbiddenPage({ status = 404 }: { status?: 403 | 404 }) {
  return (
    <main className="flex min-h-screen items-center justify-center bg-canvas p-4">
      <Card className="max-w-md space-y-4 p-6 text-center">
        <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-sm bg-status-error-bg text-status-error">
          <LockIcon className="h-5 w-5" />
        </div>
        <div className="space-y-1">
          <Badge tone="error">{status === 403 ? "403 FORBIDDEN" : "404 NOT FOUND"}</Badge>
          <h1 className="text-lg font-semibold text-ink-primary">
            {status === 403 ? "Restricted Resource" : "Page Not Found"}
          </h1>
          <p className="text-sm text-ink-secondary">
            {status === 403
              ? "You do not have permission to access this resource."
              : "The requested resource does not exist or is not accessible."}
          </p>
        </div>
        <Link to="/chat" className="inline-block">
          <Button variant="primary">Return to Chat</Button>
        </Link>
      </Card>
    </main>
  );
}
