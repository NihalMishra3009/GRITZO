import { Component, type ErrorInfo, type ReactNode, useCallback, useEffect, useState, useTransition } from "react";
import { apiClient } from "./api/client";
import type { HealthResponse } from "./api/types";
import { AppShell, type NavKey } from "./components/common/AppShell";
import { BootSplash } from "./components/BootSplash";
import { OverlayProvider } from "./components/overlays/OverlayContext";
import { useLiveCustomerQueue } from "./hooks/useLiveCustomerQueue";
import { BatchProcessingPage } from "./pages/BatchProcessingPage";
import { CustomerPortalPage } from "./pages/CustomerPortalPage";
import { LiveTriagePage } from "./pages/LiveTriagePage";
import { ModelIntelligencePage } from "./pages/ModelIntelligencePage";
import { OverviewPage } from "./pages/OverviewPage";
import { ReviewQueuePage } from "./pages/ReviewQueuePage";
import { RoutingConfigPage } from "./pages/RoutingConfigPage";
import { SettingsPage } from "./pages/SettingsPage";

class PageErrorBoundary extends Component<
  { resetKey: string; children: ReactNode },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error): { error: Error } {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Gritzo UI render error:", error, info.componentStack);
  }

  componentDidUpdate(prevProps: { resetKey: string }) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: null });
    }
  }

  render() {
    if (this.state.error) {
      return (
        <div className="flex flex-1 items-center justify-center p-6">
          <div className="max-w-lg rounded-2xl border border-rose-500/35 bg-[#0B1619]/95 p-5 text-slate-200 shadow-2xl">
            <p className="font-mono text-[10px] uppercase tracking-wider text-rose-300">
              UI Render Guard
            </p>
            <h2 className="mt-1 text-base font-semibold text-slate-50">
              Something went wrong rendering this view
            </h2>
            <p className="mt-2 font-mono text-xs text-rose-200/90">
              {this.state.error.message}
            </p>
            <button
              type="button"
              onClick={() => this.setState({ error: null })}
              className="mt-4 rounded-xl border border-[#EFE3B8]/40 bg-[#EFE3B8]/12 px-3 py-1.5 font-mono text-xs text-[#FEF9E7] hover:border-[#EFE3B8]/70"
            >
              Recover View
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

function isCustomerPathname(): boolean {
  if (typeof window === "undefined") return false;
  return window.location.pathname.replace(/\/+$/, "") === "/customer";
}

export function App() {
  const [active, setActive] = useState<NavKey>("overview");
  const [isCustomerRoute, setIsCustomerRoute] = useState<boolean>(isCustomerPathname);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [showBootSplash, setShowBootSplash] = useState(() => !isCustomerPathname());
  const [, startTransition] = useTransition();
  const liveQueue = useLiveCustomerQueue({ enabled: !isCustomerRoute });

  useEffect(() => {
    const onPopState = () => {
      setIsCustomerRoute(isCustomerPathname());
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await apiClient.getHealth());
    } catch {
      setHealth(null);
    }
  }, []);

  const navigatePortal = useCallback(
    (mode: "customer" | "admin") => {
      if (typeof window !== "undefined") {
        const target = mode === "customer" ? "/customer" : "/";
        if (window.location.pathname !== target) {
          window.history.pushState({}, "", target);
        }
      }
      startTransition(() => {
        setIsCustomerRoute(mode === "customer");
        if (mode === "admin") {
          void refreshHealth();
        }
      });
    },
    [refreshHealth]
  );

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

  if (isCustomerRoute) {
    return (
      <PageErrorBoundary resetKey="customer">
        <CustomerPortalPage onSwitchToAdmin={() => navigatePortal("admin")} />
      </PageErrorBoundary>
    );
  }

  return (
    <OverlayProvider activeNav={active}>
      {showBootSplash && (
        <BootSplash health={health} onComplete={() => setShowBootSplash(false)} />
      )}
      <AppShell
        active={active}
        onSelect={handleSelect}
        onOpenCustomerPortal={() => navigatePortal("customer")}
        liveQueuePendingCount={liveQueue.pendingCount}
      >
        <div key={active} className="page-fade-in flex flex-1 flex-col min-h-0">
          <PageErrorBoundary resetKey={active}>
            {active === "overview" && (
              <OverviewPage health={health} onOpenQueue={handleOpenQueue} />
            )}
            {active === "triage" && (
              <LiveTriagePage
                health={health}
                onTriaged={handleRefreshHealth}
                onOpenQueue={handleOpenQueue}
                liveQueue={liveQueue}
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
          </PageErrorBoundary>
        </div>
      </AppShell>
    </OverlayProvider>
  );
}
export default App;
