import { useCallback, useEffect, useState, useTransition } from "react";
import { apiClient } from "./api/client";
import type { HealthResponse } from "./api/types";
import { AppShell, type NavKey } from "./components/common/AppShell";
import { OverlayProvider } from "./components/overlays/OverlayContext";
import { BatchProcessingPage } from "./pages/BatchProcessingPage";
import { LiveTriagePage } from "./pages/LiveTriagePage";
import { ModelIntelligencePage } from "./pages/ModelIntelligencePage";
import { OverviewPage } from "./pages/OverviewPage";
import { ReviewQueuePage } from "./pages/ReviewQueuePage";
import { RoutingConfigPage } from "./pages/RoutingConfigPage";
import { SettingsPage } from "./pages/SettingsPage";

export function App() {
  const [active, setActive] = useState<NavKey>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [, startTransition] = useTransition();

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

  const handleSelect = useCallback((next: NavKey) => {
    startTransition(() => setActive(next));
  }, []);

  const handleOpenQueue = useCallback(() => {
    startTransition(() => setActive("queue"));
  }, []);

  const handleRefreshHealth = useCallback(() => {
    void refreshHealth();
  }, [refreshHealth]);

  return (
    <OverlayProvider activeNav={active}>
      <AppShell active={active} onSelect={handleSelect} health={health}>
        <div key={active} className="page-fade-in flex flex-1 flex-col min-h-0">
          {active === "overview" && <OverviewPage health={health} />}
          {active === "triage" && (
            <LiveTriagePage
              health={health}
              onTriaged={handleRefreshHealth}
              onOpenQueue={handleOpenQueue}
            />
          )}
          {active === "queue" && <ReviewQueuePage onUpdated={handleRefreshHealth} />}
          {active === "batches" && (
            <BatchProcessingPage health={health} onUploaded={handleRefreshHealth} />
          )}
          {active === "intelligence" && <ModelIntelligencePage health={health} />}
          {active === "routing" && (
            <RoutingConfigPage health={health} onUpdated={handleRefreshHealth} />
          )}
          {active === "settings" && (
            <SettingsPage
              health={health}
              onRefreshHealth={handleRefreshHealth}
              onOpenRouting={() => handleSelect("routing")}
            />
          )}
        </div>
      </AppShell>
    </OverlayProvider>
  );
}
export default App;
