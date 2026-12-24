import { useCallback, useEffect, useState } from "react";
import { apiClient } from "./api/client";
import type { HealthResponse } from "./api/types";
import { AppShell, type NavKey } from "./components/AppShell";
import { LiveTriagePage } from "./pages/LiveTriagePage";
import { OverviewPage } from "./pages/OverviewPage";
import { RoutingConfigPage } from "./pages/RoutingConfigPage";
import { UpcomingModulePage } from "./pages/UpcomingModulePage";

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
      {active === "routing" && <RoutingConfigPage onUpdated={() => void refreshHealth()} />}
      {active === "queue" && (
        <UpcomingModulePage
          title="Review Queue"
          endpoint="GET /api/v1/queue · PATCH /api/v1/queue/{ticket_id}/review"
          description="Human-in-the-loop confirmation, intent correction, team reassignment, clarification requests, and ticket resolution UI will ship in Phase 6D."
        />
      )}
      {active === "batches" && (
        <UpcomingModulePage
          title="Batch Processing"
          endpoint="POST /api/v1/batches · GET /api/v1/batches/{batch_id}/export"
          description="CSV/JSON batch upload, filtering, partial-failure reporting, and formula-safe CSV export UI will ship in Phase 6D."
        />
      )}
      {active === "intelligence" && (
        <UpcomingModulePage
          title="Model Intelligence"
          endpoint="GET /api/v1/model-intelligence"
          description="Experiment leaderboard, calibration diagrams, uncertainty comparisons, synthetic probe results, routing trade-offs, and limitations UI will ship in Phase 6D."
        />
      )}
    </AppShell>
  );
}
export default App;
