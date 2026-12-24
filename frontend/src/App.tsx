import { useCallback, useEffect, useState } from "react";
import { apiClient } from "./api/client";
import type { HealthResponse } from "./api/types";
import { AppShell, type NavKey } from "./components/AppShell";
import { BatchProcessingPage } from "./pages/BatchProcessingPage";
import { LiveTriagePage } from "./pages/LiveTriagePage";
import { ModelIntelligencePage } from "./pages/ModelIntelligencePage";
import { OverviewPage } from "./pages/OverviewPage";
import { ReviewQueuePage } from "./pages/ReviewQueuePage";
import { RoutingConfigPage } from "./pages/RoutingConfigPage";

export function App() {
  const [active, setActive] = useState<NavKey>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await apiClient.getHealth());
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  return (
    <AppShell active={active} onSelect={setActive} health={health}>
      {active === "overview" && <OverviewPage />}
      {active === "triage" && <LiveTriagePage onTriaged={() => void refreshHealth()} />}
      {active === "queue" && <ReviewQueuePage onUpdated={() => void refreshHealth()} />}
      {active === "batches" && <BatchProcessingPage onUploaded={() => void refreshHealth()} />}
      {active === "intelligence" && <ModelIntelligencePage />}
      {active === "routing" && <RoutingConfigPage onUpdated={() => void refreshHealth()} />}
    </AppShell>
  );
}
export default App;
