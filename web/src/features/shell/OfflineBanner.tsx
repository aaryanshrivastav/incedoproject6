import { useEffect, useState } from "react";
import { RefreshIcon } from "../../components/icons";
import { Banner } from "../../components/ui/Banner";
import { Button } from "../../components/ui/Button";

export function OfflineBanner() {
  const [online, setOnline] = useState<boolean>(() =>
    typeof navigator !== "undefined" ? navigator.onLine : true,
  );

  useEffect(() => {
    const onOnline = () => setOnline(true);
    const onOffline = () => setOnline(false);
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);
    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
    };
  }, []);

  if (online) return null;

  return (
    <Banner
      tone="offline"
      title="Working offline"
      description="Network connection lost. Queries and document uploads are paused until connection restores."
      action={
        <Button
          variant="secondary"
          size="sm"
          onClick={() => window.location.reload()}
        >
          <RefreshIcon className="h-3.5 w-3.5" />
          Reconnect
        </Button>
      }
      className="mx-4 mt-3"
    />
  );
}
