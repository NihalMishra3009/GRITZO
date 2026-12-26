import { memo, useCallback, useEffect, useMemo, useState } from "react";
import { createPortal } from "react-dom";
import { apiClient } from "../api/client";
import { getCachedModelIntelligence } from "../api/uiCache";
import type {
  HealthResponse,
  ModelIntelligenceSnapshot,
  OverviewResponse,
  RoutingAction,
  TicketRecord,
} from "../api/types";
import { ActionBadge, EvidenceBadge, RiskBadge, StatusBadge } from "../components/common/Badges";
import { DatasetExplainer } from "../components/overlays/DatasetExplainer";
import { ModelStreamCanvas, type StreamItem } from "../components/canvas/ModelStreamCanvas";
import {
  MAX_FOCUSED_NODES,
  OVERVIEW_LANE_COLORS,
  OVERVIEW_LANE_ORDER,
  type OverviewLaneKey,
  dedupeMultiLaneGlobally,
  resolveNextSelectedBox,
} from "../components/canvas/overviewHierarchy";
import { useOverlayManager } from "../components/overlays/OverlayContext";
import { EmptyState, ErrorBanner, SkeletonRows } from "../components/common/StateViews";
import {
  BTN_PILL_ACTIVE,
  BTN_PILL_BASE,
  BTN_PILL_IDLE,
  BTN_SECONDARY,
  GLASS_CARD,
  GLASS_INSET,
  Z_INDEX,
} from "../components/common/uiTokens";
import { useAppSettings } from "../hooks/useAppSettings";
import { useVoiceTriage } from "../hooks/useVoiceTriage";

type IntentEntry = NonNullable<ModelIntelligenceSnapshot["per_intent_performance"]>["intents"][number];
type CriterionKey = OverviewLaneKey;

const ACTION_HEX: Record<RoutingAction, string> = {
  auto_handle: "#22d3ee",
  clarify_with_top_k: "#f59e0b",
  human_escalate: "#ef4444",
  suspected_oos_review: "#a855f7",
};

const MUTED_ACTION_HEX: Record<RoutingAction, string> = {
  auto_handle: "#8AB0A5",
  clarify_with_top_k: "#BFA97E",
  human_escalate: "#BA878E",
  suspected_oos_review: "#9F96BA",
};

const ACTION_TAG: Record<RoutingAction, string> = {
  auto_handle: "AUTO",
  clarify_with_top_k: "CLARIFY",
  human_escalate: "ESCALATE",
  suspected_oos_review: "OOS",
};

const RISK_HEX: Record<string, string> = { low: "#94a3b8", medium: "#fbbf24", high: "#fb7185" };
const OOS_ENERGY_Q98 = -4.3022;

function formatPct(val: number | null): string {
  return val === null ? "—" : `${(val * 100).toFixed(1)}%`;
}

function clampPopoverPos(anchor: { x: number; y: number } | null): { left: number; top: number } {
  const cardW = 340;
  const cardH = 310;
  const vw = typeof window !== "undefined" ? window.innerWidth : 1280;
  const vh = typeof window !== "undefined" ? window.innerHeight : 800;
  const rawX = anchor ? anchor.x + 14 : vw * 0.5 - cardW * 0.5;
  const rawY = anchor ? anchor.y + 14 : vh * 0.5 - cardH * 0.5;

  // Automatically flip left/up when near right/bottom viewport edges
  const flippedX = anchor && rawX + cardW + 16 > vw ? anchor.x - cardW - 14 : rawX;
  const flippedY = anchor && rawY + cardH + 16 > vh ? anchor.y - cardH - 14 : rawY;

  return {
    left: Math.max(16, Math.min(vw - cardW - 16, flippedX)),
    top: Math.max(64, Math.min(vh - cardH - 16, flippedY)),
  };
}

const DotMatrixSparkline = memo(function DotMatrixSparkline({
  value,
  color,
}: {
  value: number;
  color: string;
}) {
  const cols = 18;
  const rows = 7;
  const clamped = Math.max(0.08, Math.min(1, value));
  return (
    <div className="flex items-end gap-[3px]" aria-hidden="true">
      {Array.from({ length: cols }).map((_, c) => {
        const wave = Math.sin((c / (cols - 1)) * Math.PI);
        const target = Math.max(1, Math.round(rows * (0.2 + 0.8 * wave * clamped)));
        return (
          <div key={c} className="flex flex-col-reverse gap-[2.5px]">
            {Array.from({ length: rows }).map((__, r) => {
              const lit = r < target;
              return (
                <span
                  key={r}
                  className="h-[3px] w-[3px] rounded-full"
                  style={{
                    backgroundColor: lit ? color : "rgba(148, 163, 184, 0.14)",
                    opacity: lit ? 0.45 + 0.55 * (r / rows) : 1,
                  }}
                />
              );
            })}
          </div>
        );
      })}
    </div>
  );
});

export function OverviewPage({
  health,
  onOpenQueue,
}: {
  health?: HealthResponse | null;
  onOpenQueue?: () => void;
}) {
  const activeModel = health?.model_id ?? "EXP-005";
  const activeCal =
    health?.calibration_ref ?? (activeModel === "OE-CF-001" ? "CAL-OE-CF-001" : "CAL-001");
  const { activeOverlay, openOverlay, toggleOverlay, closeOverlay } = useOverlayManager();

  const [data, setData] = useState<OverviewResponse | null>(null);
  const [tickets, setTickets] = useState<TicketRecord[]>([]);
  const [intentsList, setIntentsList] = useState<IntentEntry[]>([]);
  const [selectedBoxId, setSelectedBoxId] = useState<CriterionKey | null>(null);
  const [inspectorMode, setInspectorMode] = useState<"ticket" | "intent">("ticket");
  const [showInspector, setShowInspector] = useState(false);
  const [popoverAnchor, setPopoverAnchor] = useState<{ x: number; y: number } | null>(null);

  const [selectedTicketId, setSelectedTicketId] = useState<string | null>(null);
  const [selectedIntentName, setSelectedIntentName] = useState<string | null>(null);

  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshPulse, setRefreshPulse] = useState<"syncing" | "synced" | null>(null);
  const { settings } = useAppSettings();
  const { isListening, voiceError, audioLevelRef, audioDataRef, toggleListening } = useVoiceTriage({
    micOnly: true,
  });
  const [dismissedVoiceError, setDismissedVoiceError] = useState<string | null>(null);

  const load = useCallback(async (withPulse = false) => {
    if (withPulse) setRefreshPulse("syncing");
    setLoading(true);
    setError(null);
    try {
      const [ov, q] = await Promise.all([
        apiClient.getOverview(),
        apiClient.listQueue({ status: "all", limit: 200, sort_by: "created_at", sort_order: "desc" }),
      ]);
      setData(ov);
      setTickets(q.items.length > 0 ? q.items : ov.recent_activity);
      if (withPulse) setRefreshPulse("synced");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch overview.");
      if (withPulse) setRefreshPulse(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (refreshPulse !== "synced") return;
    const t = window.setTimeout(() => setRefreshPulse(null), 2600);
    return () => window.clearTimeout(t);
  }, [refreshPulse]);

  useEffect(() => {
    void load();
    void getCachedModelIntelligence()
      .then((snap) => {
        setIntentsList(snap.per_intent_performance?.intents ?? []);
      })
      .catch(() => {
        // Non-fatal
      });
  }, [load]);

  useEffect(() => {
    const sec = settings.autoRefreshOverviewSec;
    if (!sec || sec <= 0) return;
    const id = window.setInterval(() => {
      if (!document.hidden) void load();
    }, sec * 1000);
    return () => window.clearInterval(id);
  }, [settings.autoRefreshOverviewSec, load]);

  // Esc returns from focused single-branch view back to All 5 Active overview
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && activeOverlay === null && selectedBoxId !== null) {
        setSelectedBoxId(null);
        setShowInspector(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeOverlay, selectedBoxId]);

  const isIntentMode = selectedBoxId === "intents" || (selectedBoxId === null && inspectorMode === "intent");

  const handleCriterion = useCallback((k: string) => {
    const lane = k as CriterionKey;
    setSelectedBoxId((prev) => {
      const next = resolveNextSelectedBox(prev, lane);
      if (next === "intents") {
        setInspectorMode("intent");
        setShowInspector(true);
      } else if (next !== null) {
        setInspectorMode("ticket");
        setShowInspector(true);
      } else {
        setShowInspector(false);
      }
      return next;
    });
  }, []);

  const handleResetOverview = useCallback(() => {
    setSelectedBoxId(null);
    setShowInspector(false);
  }, []);

  const handleSelectItem = useCallback(
    (id: string, anchor?: { x: number; y: number }) => {
      if (isIntentMode) setSelectedIntentName(id);
      else setSelectedTicketId(id);

      if (!showInspector) {
        setPopoverAnchor(anchor ?? null);
        openOverlay("node-popover");
      }
    },
    [isIntentMode, showInspector, openOverlay]
  );

  const handleSelectLaneItem = useCallback(
    (laneKey: string, id: string, anchor?: { x: number; y: number }) => {
      if (laneKey === "intents") {
        setInspectorMode("intent");
        setSelectedIntentName(id);
      } else {
        setInspectorMode("ticket");
        setSelectedTicketId(id);
      }

      if (!showInspector) {
        setPopoverAnchor(anchor ?? null);
        openOverlay("node-popover");
      }
    },
    [showInspector, openOverlay]
  );

  const handleOrbClick = useCallback(() => {
    setDismissedVoiceError(null);
    void toggleListening();
  }, [toggleListening]);

  const handleToggleInspector = useCallback(() => {
    setShowInspector((prev) => {
      const next = !prev;
      if (next && activeOverlay === "node-popover") {
        closeOverlay();
      }
      return next;
    });
  }, [activeOverlay, closeOverlay]);

  const buildTicketItems = useCallback(
    (predicate: (t: TicketRecord) => boolean): StreamItem[] =>
      tickets.filter(predicate).map((t) => ({
        id: t.ticket_id,
        title: t.final_intent ?? t.predicted_intent,
        subtitle: t.final_team ?? t.support_team,
        metric: `${(t.calibrated_confidence * 100).toFixed(1)}%`,
        tone: MUTED_ACTION_HEX[t.routing_action],
        tag: ACTION_TAG[t.routing_action],
      })),
    [tickets]
  );

  const intentStreamItems: StreamItem[] = useMemo(
    () =>
      intentsList.map((i) => ({
        id: i.intent,
        title: i.intent,
        subtitle: i.support_team,
        metric: `F1 ${i.selected_f1.toFixed(2)}`,
        tone: "#94A3B8",
        tag: "BANKING77",
      })),
    [intentsList]
  );

  const multiLanePools: Record<CriterionKey, StreamItem[]> = useMemo(() => {
    const toItem = (t: TicketRecord): StreamItem => ({
      id: t.ticket_id,
      title: t.final_intent ?? t.predicted_intent,
      subtitle: t.final_team ?? t.support_team,
      metric: `${(t.calibrated_confidence * 100).toFixed(1)}%`,
      tone: MUTED_ACTION_HEX[t.routing_action],
      tag: ACTION_TAG[t.routing_action],
    });
    const mutedIntentItems: StreamItem[] = intentsList.map((i) => ({
      id: i.intent,
      title: i.intent,
      subtitle: i.support_team,
      metric: `F1 ${i.selected_f1.toFixed(2)}`,
      tone: "#94A3B8",
      tag: "BANKING77",
    }));

    return {
      all: tickets.map(toItem),
      pending: tickets.filter((t) => t.status.startsWith("pending")).map(toItem),
      high: tickets.filter((t) => t.risk_tier === "high").map(toItem),
      oos: tickets.filter((t) => t.routing_action === "suspected_oos_review").map(toItem),
      intents: mutedIntentItems,
    };
  }, [tickets, intentsList]);

  const multiLaneItems: Record<CriterionKey, StreamItem[]> = useMemo(
    () => dedupeMultiLaneGlobally(multiLanePools, OVERVIEW_LANE_ORDER, 8),
    [multiLanePools]
  );

  const multiLaneTotals: Record<CriterionKey, number> = useMemo(
    () => ({
      all: data?.total_tickets ?? 0,
      pending: data?.pending_human_reviews ?? 0,
      high: data?.by_risk_tier.high ?? 0,
      oos: data?.by_routing_action.suspected_oos_review ?? 0,
      intents: intentsList.length || 77,
    }),
    [data, intentsList.length]
  );

  const streamItems: StreamItem[] = useMemo(() => {
    if (selectedBoxId === "intents") return intentStreamItems;
    if (selectedBoxId === "pending") {
      return buildTicketItems((t) => t.status.startsWith("pending"));
    }
    if (selectedBoxId === "high") return buildTicketItems((t) => t.risk_tier === "high");
    if (selectedBoxId === "oos") {
      return buildTicketItems((t) => t.routing_action === "suspected_oos_review");
    }
    return buildTicketItems(() => true);
  }, [selectedBoxId, intentStreamItems, buildTicketItems]);

  useEffect(() => {
    if (selectedBoxId === null) {
      if (!selectedTicketId && tickets[0]) setSelectedTicketId(tickets[0].ticket_id);
      if (!selectedIntentName && intentsList[0]) setSelectedIntentName(intentsList[0].intent);
      return;
    }
    const first = streamItems[0]?.id ?? null;
    if (selectedBoxId === "intents") {
      if (!streamItems.some((s) => s.id === selectedIntentName)) setSelectedIntentName(first);
    } else if (!streamItems.some((s) => s.id === selectedTicketId)) {
      setSelectedTicketId(first);
    }
  }, [selectedBoxId, streamItems, tickets, intentsList, selectedIntentName, selectedTicketId]);

  const selectedTicket = useMemo(
    () => tickets.find((t) => t.ticket_id === selectedTicketId) ?? null,
    [tickets, selectedTicketId]
  );
  const selectedIntent = useMemo(
    () => intentsList.find((i) => i.intent === selectedIntentName) ?? null,
    [intentsList, selectedIntentName]
  );

  const situationAction: RoutingAction | null = !isIntentMode
    ? selectedTicket?.routing_action ?? null
    : null;
  const streamColor = situationAction ? ACTION_HEX[situationAction] : "#fde68a";

  const criteria = useMemo(
    () =>
      data
        ? [
            { key: "all", label: "Live Tickets", value: String(data.total_tickets) },
            { key: "pending", label: "Pending Reviews", value: String(data.pending_human_reviews) },
            { key: "high", label: "High-Risk Tier", value: String(data.by_risk_tier.high ?? 0) },
            {
              key: "oos",
              label: "Suspected OOS",
              value: String(data.by_routing_action.suspected_oos_review ?? 0),
            },
            { key: "intents", label: "BANKING77 Intents", value: String(intentsList.length || 77) },
          ]
        : [],
    [data, intentsList.length]
  );

  const drawerMeta = useMemo(() => {
    if (!data) return null;
    if (activeOverlay === "routing") {
      return {
        title: "By Routing Action",
        subtitle: "Routing Breakdown · Live PostgreSQL",
        counts: data.by_routing_action,
      };
    }
    if (activeOverlay === "risk") {
      return {
        title: "By Risk Tier",
        subtitle: "Risk Tier Distribution · Live PostgreSQL",
        counts: data.by_risk_tier,
      };
    }
    if (activeOverlay === "teams") {
      return {
        title: "By Support Team",
        subtitle: "Support Team Allocation · Live PostgreSQL",
        counts: data.by_support_team,
      };
    }
    return null;
  }, [data, activeOverlay]);

  const kpiItems = useMemo(
    () =>
      data
        ? [
            {
              label: "Auto-Route Coverage",
              value: formatPct(data.auto_routing_rate),
              tone: "text-emerald-300",
              sub: `${data.by_routing_action.auto_handle ?? 0} auto_handle tickets`,
            },
            {
              label: "Latency p50 / p95",
              value: `${data.latency_ms.p50_ms ?? "—"} / ${data.latency_ms.p95_ms ?? "—"} ms`,
              tone: "text-slate-100",
              sub: `${activeModel} + ${activeCal} offline`,
            },
            {
              label: "Support Teams Active",
              value: `${Object.keys(data.by_support_team).length} / 7`,
              tone: "text-[#EFE3B8]",
              sub: "BANKING77 team routing",
            },
            {
              label: "Verified Accuracy (Human)",
              value: formatPct(data.human_feedback.verified_operational_accuracy),
              tone: "text-slate-100",
              sub: "From PostgreSQL reviews",
            },
          ]
        : [],
    [data]
  );

  const focusedTotalCount = selectedBoxId ? multiLaneTotals[selectedBoxId] : data?.total_tickets ?? 0;
  const focusedBufferedCount = Math.max(
    0,
    focusedTotalCount - Math.min(streamItems.length, MAX_FOCUSED_NODES)
  );

  const popoverCoords =
    activeOverlay === "node-popover" ? clampPopoverPos(popoverAnchor) : null;

  return (
    <div className="flex min-h-[calc(100dvh-76px)] min-w-0 w-full flex-1 flex-col gap-3">
      {loading && !data && <SkeletonRows rows={6} />}
      {!loading && error && <ErrorBanner message={error} onRetry={() => void load()} />}

      {data && (
        <>
          {/* Compact Top Control Strip: Single-Owner Overlay Pills + Inspector Toggle */}
          <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#24383D]/80 bg-[#081114]/88 px-3 py-2 backdrop-blur-md">
            <div className="flex flex-wrap items-center gap-2">
              <EvidenceBadge source="live_operational" />
              {selectedBoxId === null ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200/30 bg-[#0D1A1E]/85 px-2.5 py-1 font-mono text-[10px] text-slate-200">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-slate-200 motion-reduce:animate-none" />
                  All 5 Active (Overview)
                </span>
              ) : (
                <button
                  type="button"
                  onClick={handleResetOverview}
                  title="Return to All 5 Active Overview (Esc)"
                  className="inline-flex items-center gap-1.5 rounded-full border border-[#EFE3B8]/50 bg-[#EFE3B8]/12 px-2.5 py-1 font-mono text-[10px] text-[#FEF9E7] transition hover:border-[#EFE3B8]/80 hover:bg-[#EFE3B8]/20"
                >
                  ↺ Reset · Show All 5
                </button>
              )}
              <button
                type="button"
                onClick={() => void load(true)}
                className={`${BTN_SECONDARY} px-2.5 py-1 font-mono text-[10px]`}
              >
                {refreshPulse === "syncing" || (loading && data) ? "Syncing…" : "Refresh"}
              </button>
              {refreshPulse === "synced" && (
                <span className="drawer-fade-in inline-flex items-center gap-1.5 rounded-full border border-slate-200/20 bg-[#0D1E22]/90 px-2.5 py-0.5 font-mono text-[9.5px] text-[#E5DCC5]">
                  <span className="h-1.5 w-1.5 rounded-full bg-[#6EE7B7]" />
                  Synced · Live PG
                </span>
              )}
              <span className="hidden h-4 w-px bg-[#24383D] sm:inline-block" />
              <button
                type="button"
                onClick={() => toggleOverlay("routing")}
                aria-pressed={activeOverlay === "routing"}
                className={`${BTN_PILL_BASE} ${
                  activeOverlay === "routing" ? BTN_PILL_ACTIVE : BTN_PILL_IDLE
                }`}
              >
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                Routing Breakdown
              </button>
              <button
                type="button"
                onClick={() => toggleOverlay("risk")}
                aria-pressed={activeOverlay === "risk"}
                className={`${BTN_PILL_BASE} ${
                  activeOverlay === "risk" ? BTN_PILL_ACTIVE : BTN_PILL_IDLE
                }`}
              >
                <span className="h-1.5 w-1.5 rounded-full bg-rose-400" />
                Risk Tier
              </button>
              <button
                type="button"
                onClick={() => toggleOverlay("teams")}
                aria-pressed={activeOverlay === "teams"}
                className={`${BTN_PILL_BASE} ${
                  activeOverlay === "teams" ? BTN_PILL_ACTIVE : BTN_PILL_IDLE
                }`}
              >
                <span className="h-1.5 w-1.5 rounded-full bg-[#EFE3B8]" />
                Support Teams
              </button>
              <button
                type="button"
                onClick={() => toggleOverlay("kpi")}
                aria-pressed={activeOverlay === "kpi"}
                className={`${BTN_PILL_BASE} ${
                  activeOverlay === "kpi" ? BTN_PILL_ACTIVE : BTN_PILL_IDLE
                }`}
              >
                <span className="h-1.5 w-1.5 rounded-full bg-[#6EE7B7]" />
                KPI Strip
              </button>
              {voiceError && voiceError !== dismissedVoiceError && (
                <button
                  type="button"
                  onClick={() => setDismissedVoiceError(voiceError)}
                  className="max-w-[240px] truncate rounded-xl border border-amber-500/35 bg-amber-950/60 px-2.5 py-1 text-[10px] text-amber-200 transition-colors hover:border-amber-400/60"
                >
                  {voiceError} ×
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <div className="hidden items-center gap-3 font-mono text-[9.5px] text-slate-400 md:flex">
                {(Object.keys(ACTION_HEX) as RoutingAction[]).map((a) => (
                  <span key={a} className="flex items-center gap-1">
                    <span
                      className="h-1.5 w-1.5 rounded-full"
                      style={{ backgroundColor: ACTION_HEX[a] }}
                    />
                    {ACTION_TAG[a]}
                  </span>
                ))}
              </div>
              <button
                type="button"
                onClick={handleToggleInspector}
                aria-pressed={showInspector}
                className={`${BTN_PILL_BASE} ${showInspector ? BTN_PILL_ACTIVE : BTN_PILL_IDLE}`}
              >
                Inspector {showInspector ? "On" : "Off"}
              </button>
            </div>
          </div>

          {/* Centered Topology Canvas + Compact Inspector */}
          <div
            className={`grid w-full min-h-0 flex-1 grid-cols-1 items-stretch gap-3 ${
              showInspector
                ? "xl:grid-cols-[minmax(0,1fr)_348px] 2xl:grid-cols-[minmax(0,1fr)_368px]"
                : ""
            }`}
          >
            <div className="relative flex min-h-[640px] min-w-0 w-full flex-1 items-center justify-center overflow-hidden rounded-2xl border border-[#1E3136]/60 bg-[radial-gradient(ellipse_at_45%_50%,rgba(28,58,64,0.42)_0%,rgba(9,19,22,0.58)_55%,rgba(4,7,8,0.18)_92%)]">
              <ModelStreamCanvas
                coreLabel={`${activeModel} + ${activeCal}`}
                coreSub={data.active_policy_id ?? "POLICY-BALANCED-980"}
                coreAction={situationAction ?? "idle"}
                coreConfidence={
                  (!isIntentMode ? selectedTicket?.calibrated_confidence : undefined) ??
                  data.auto_routing_rate
                }
                streamColor={streamColor}
                criteria={criteria}
                activeKey={selectedBoxId}
                onCriterion={handleCriterion}
                items={streamItems}
                multiLaneItems={multiLaneItems}
                multiLaneTotals={multiLaneTotals}
                laneColors={OVERVIEW_LANE_COLORS}
                onSelectLaneItem={handleSelectLaneItem}
                onResetOverview={handleResetOverview}
                unifiedMonochrome
                selectedId={isIntentMode ? selectedIntentName : selectedTicketId}
                onSelect={handleSelectItem}
                emptyText={
                  isIntentMode
                    ? "Model Intelligence snapshot unavailable."
                    : "No tickets in this situation yet."
                }
                audioLevelRef={audioLevelRef}
                audioDataRef={audioDataRef}
                forceReducedMotion={settings.reduceOrbMotion}
                isListening={isListening}
                onOrbClick={handleOrbClick}
              />
            </div>

            {showInspector && (
              <div className="flex min-h-0 flex-col">
                <div
                  className={`${GLASS_CARD} flex max-h-[calc(100dvh-118px)] min-h-0 flex-1 flex-col gap-2.5 overflow-y-auto p-3`}
                >
                  {!isIntentMode ? (
                    selectedTicket ? (
                      <>
                        <div>
                          <div className="flex items-center justify-between gap-2">
                            <p className="font-mono text-[10px] uppercase tracking-wider text-amber-200/90">
                              {selectedTicket.final_team ?? selectedTicket.support_team}
                            </p>
                            <div className="flex items-center gap-1.5">
                              {focusedBufferedCount > 0 && (
                                <span className="rounded-md border border-slate-200/15 bg-slate-200/[0.06] px-1.5 py-0.5 font-mono text-[9px] tabular-nums text-slate-300">
                                  +{focusedBufferedCount} buffered
                                </span>
                              )}
                              <span className="rounded-md border border-[#24383D] bg-[#081114] px-1.5 py-0.5 font-mono text-[9px] text-slate-400">
                                DB: tickets
                              </span>
                            </div>
                          </div>
                          <h2 className="mt-1 font-mono text-base font-semibold leading-snug text-slate-50">
                            {selectedTicket.final_intent ?? selectedTicket.predicted_intent}
                          </h2>
                          <div className="mt-2 flex flex-wrap items-center gap-1.5">
                            <StatusBadge status={selectedTicket.status} />
                            <ActionBadge action={selectedTicket.routing_action} />
                            <RiskBadge risk={selectedTicket.risk_tier} />
                          </div>
                        </div>

                        <div className={`${GLASS_INSET} p-2.5`}>
                          <div className="flex items-center justify-between text-[11px] text-slate-300">
                            <span>Calibrated Confidence</span>
                            <span className="rounded-md border border-[#24383D] bg-[#0D191D] px-1.5 py-0.5 font-mono text-[9px] text-slate-300">
                              {selectedTicket.model_id}
                            </span>
                          </div>
                          <div className="mt-1.5 flex items-end justify-between gap-3">
                            <div>
                              <p className="font-mono text-xl font-semibold tabular-nums leading-none text-slate-50">
                                {(selectedTicket.calibrated_confidence * 100).toFixed(1)}%
                              </p>
                              <p className="mt-1 font-mono text-[10px] tabular-nums text-slate-400">
                                Δ {(selectedTicket.top1_top2_margin * 100).toFixed(1)}% margin
                              </p>
                            </div>
                            <DotMatrixSparkline
                              value={selectedTicket.calibrated_confidence}
                              color={ACTION_HEX[selectedTicket.routing_action]}
                            />
                          </div>
                        </div>

                        <div className="grid grid-cols-2 divide-x divide-y divide-[#1E3136] overflow-hidden rounded-xl border border-[#24383D] bg-[#081114]/78 font-mono tabular-nums">
                          <div className="p-2">
                            <p className="text-sm font-semibold text-slate-100">
                              {(selectedTicket.top1_top2_margin * 100).toFixed(1)}%
                            </p>
                            <p className="mt-0.5 font-sans text-[10px] text-slate-400">
                              Top-1 / Top-2 Margin
                            </p>
                          </div>
                          <div className="p-2">
                            <p className="text-sm font-semibold text-slate-100">
                              {selectedTicket.normalized_entropy.toFixed(3)}
                            </p>
                            <p className="mt-0.5 font-sans text-[10px] text-slate-400">
                              Normalized Entropy
                            </p>
                          </div>
                          <div className="p-2">
                            <p
                              className={`text-sm font-semibold ${
                                selectedTicket.energy >= OOS_ENERGY_Q98
                                  ? "text-violet-300"
                                  : "text-slate-100"
                              }`}
                            >
                              {selectedTicket.energy.toFixed(2)}
                            </p>
                            <p className="mt-0.5 font-sans text-[10px] text-slate-400">
                              OOS Energy (q98 -4.30)
                            </p>
                          </div>
                          <div className="p-2">
                            <p className="text-xs font-semibold text-amber-200">
                              {selectedTicket.high_risk_protection_enabled ? "max(p,o)" : "Preset"}
                            </p>
                            <p className="mt-0.5 font-sans text-[10px] text-slate-400">
                              High-Risk Guard
                            </p>
                          </div>
                        </div>

                        <div className="space-y-1 border-t border-[#1E3136] pt-2">
                          <div className="flex items-center justify-between">
                            <p className="text-[11px] font-semibold text-amber-200/90">
                              Routing Analysis
                            </p>
                            <span
                              className={`rounded px-1.5 py-0.5 font-mono text-[9px] ${
                                selectedTicket.stored_text
                                  ? "bg-amber-500/15 text-amber-300"
                                  : "bg-emerald-500/15 text-emerald-300"
                              }`}
                            >
                              {selectedTicket.stored_text ? "REDACTED" : "RAW TEXT UNSTORED"}
                            </span>
                          </div>
                          <p className="text-[11px] leading-relaxed text-slate-300">
                            {selectedTicket.explanation}
                          </p>
                          <p className="font-mono text-[10px] text-slate-500">
                            {selectedTicket.stored_text
                              ? selectedTicket.stored_text
                              : `SHA-256 ${selectedTicket.text_sha256.slice(0, 14)}… · ${selectedTicket.text_char_count} chars`}
                          </p>
                        </div>

                        <DatasetExplainer
                          intentName={selectedTicket.final_intent ?? selectedTicket.predicted_intent}
                          modelId={activeModel}
                          calibrationRef={activeCal}
                          temperature={selectedTicket.temperature}
                        />
                      </>
                    ) : (
                      <EmptyState
                        title="No ticket selected"
                        description="Select any ticket in the Model Stream arc to inspect its read-only telemetry."
                      />
                    )
                  ) : selectedIntent ? (
                    <>
                      <div>
                        <div className="flex items-center justify-between gap-2">
                          <p className="font-mono text-[10px] uppercase tracking-wider text-amber-200/90">
                            {selectedIntent.support_team}
                          </p>
                          <div className="flex items-center gap-1.5">
                            {focusedBufferedCount > 0 && (
                              <span className="rounded-md border border-slate-200/15 bg-slate-200/[0.06] px-1.5 py-0.5 font-mono text-[9px] tabular-nums text-slate-300">
                                +{focusedBufferedCount} buffered
                              </span>
                            )}
                            <span className="rounded-md border border-[#24383D] bg-[#081114] px-1.5 py-0.5 font-mono text-[9px] text-slate-400">
                              val.jsonl
                            </span>
                          </div>
                        </div>
                        <h2 className="mt-1 font-mono text-base font-semibold text-slate-50">
                          {selectedIntent.intent}
                        </h2>
                        <div className="mt-2">
                          <RiskBadge risk={selectedIntent.risk_tier} />
                        </div>
                      </div>
                      <div className={`${GLASS_INSET} p-2.5`}>
                        <p className="text-[11px] text-slate-300">EXP-005 Val F1</p>
                        <div className="mt-1.5 flex items-end justify-between gap-3">
                          <p className="font-mono text-xl font-semibold tabular-nums text-slate-50">
                            {selectedIntent.selected_f1.toFixed(3)}
                          </p>
                          <DotMatrixSparkline
                            value={selectedIntent.selected_f1}
                            color={RISK_HEX[selectedIntent.risk_tier] ?? "#34d399"}
                          />
                        </div>
                      </div>
                      <div className="grid grid-cols-2 divide-x divide-[#1E3136] overflow-hidden rounded-xl border border-[#24383D] bg-[#081114]/78 font-mono tabular-nums">
                        <div className="p-2">
                          <p className="text-sm font-semibold text-emerald-300">
                            {selectedIntent.f1_delta >= 0 ? "+" : ""}
                            {selectedIntent.f1_delta.toFixed(3)}
                          </p>
                          <p className="mt-0.5 font-sans text-[10px] text-slate-400">
                            Delta vs EXP-001
                          </p>
                        </div>
                        <div className="p-2">
                          <p className="text-sm font-semibold text-slate-100">
                            {selectedIntent.support_val}
                          </p>
                          <p className="mt-0.5 font-sans text-[10px] text-slate-400">
                            Val Support n
                          </p>
                        </div>
                      </div>

                      <DatasetExplainer
                        intentName={selectedIntent.intent}
                        modelId={activeModel}
                        calibrationRef={activeCal}
                        temperature={activeModel === "OE-CF-001" ? 1.364035 : 1.254235}
                      />
                    </>
                  ) : (
                    <EmptyState title="Select an intent" description="Click any intent in the arc." />
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Viewport-clamped floating node detail card when docked Inspector is Off (z-30) */}
          {!showInspector &&
            activeOverlay === "node-popover" &&
            popoverCoords &&
            typeof document !== "undefined" &&
            createPortal(
              <div className={`fixed inset-0 ${Z_INDEX.popover} pointer-events-none`}>
                <div
                  aria-hidden="true"
                  onClick={closeOverlay}
                  className="pointer-events-auto fixed inset-0"
                />
                <div
                  role="dialog"
                  aria-label="Node Detail Popover"
                  className="drawer-fade-in pointer-events-auto fixed flex max-h-[340px] w-[340px] max-w-[calc(100vw-2rem)] flex-col gap-2.5 overflow-y-auto rounded-2xl border border-[#304A50]/85 bg-gradient-to-b from-[#13262B]/96 via-[#0C191D]/97 to-[#070F11]/98 p-4 shadow-[0_24px_64px_rgba(0,0,0,0.72)] backdrop-blur-md"
                  style={{ left: popoverCoords.left, top: popoverCoords.top }}
                >
                  {!isIntentMode && selectedTicket ? (
                    <>
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5">
                            <span className="rounded border border-[#24383D] bg-[#081114] px-1.5 py-0.5 font-mono text-[9px] text-slate-400">
                              DB: tickets
                            </span>
                            <span
                              className={`rounded px-1.5 py-0.5 font-mono text-[9px] ${
                                selectedTicket.stored_text
                                  ? "bg-amber-500/15 text-amber-300"
                                  : "bg-emerald-500/15 text-emerald-300"
                              }`}
                            >
                              {selectedTicket.stored_text ? "REDACTED" : "UNSTORED"}
                            </span>
                          </div>
                          <p className="mt-1.5 truncate font-mono text-sm font-semibold text-slate-50">
                            {selectedTicket.final_intent ?? selectedTicket.predicted_intent}
                          </p>
                          <p className="truncate font-mono text-[10px] text-amber-200/85">
                            {selectedTicket.final_team ?? selectedTicket.support_team}
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={closeOverlay}
                          aria-label="Close node detail"
                          className={`${BTN_SECONDARY} flex h-6 w-6 shrink-0 items-center justify-center rounded-lg text-xs`}
                        >
                          ×
                        </button>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        <ActionBadge action={selectedTicket.routing_action} />
                        <RiskBadge risk={selectedTicket.risk_tier} />
                        <StatusBadge status={selectedTicket.status} />
                      </div>
                      <div className="grid grid-cols-3 gap-1.5 font-mono text-[10px] tabular-nums">
                        <div className="rounded-lg border border-[#1E3136] bg-[#060C0E] p-2">
                          <p className="text-[9px] text-slate-500">CONF</p>
                          <p className="mt-0.5 text-slate-100">
                            {(selectedTicket.calibrated_confidence * 100).toFixed(1)}%
                          </p>
                        </div>
                        <div className="rounded-lg border border-[#1E3136] bg-[#060C0E] p-2">
                          <p className="text-[9px] text-slate-500">LATENCY</p>
                          <p className="mt-0.5 text-slate-100">
                            {selectedTicket.latency_ms !== null
                              ? `${selectedTicket.latency_ms.toFixed(1)}ms`
                              : `${data.latency_ms.p50_ms ?? "—"}ms`}
                          </p>
                        </div>
                        <div className="rounded-lg border border-[#1E3136] bg-[#060C0E] p-2">
                          <p className="text-[9px] text-slate-500">ENERGY</p>
                          <p className="mt-0.5 text-slate-100">
                            {selectedTicket.energy.toFixed(2)}
                          </p>
                        </div>
                      </div>
                      <div className="grid grid-cols-2 gap-1.5">
                        <button
                          type="button"
                          onClick={() => {
                            closeOverlay();
                            setShowInspector(true);
                          }}
                          className={`${BTN_SECONDARY} py-1.5 font-mono text-[10px]`}
                        >
                          Pin Inspector
                        </button>
                        {onOpenQueue && (
                          <button
                            type="button"
                            onClick={() => {
                              closeOverlay();
                              onOpenQueue();
                            }}
                            className={`${BTN_SECONDARY} border-[#E5DCC5]/30 py-1.5 font-mono text-[10px] text-[#E5DCC5] hover:border-[#E5DCC5]/60`}
                          >
                            Reroute →
                          </button>
                        )}
                      </div>
                    </>
                  ) : selectedIntent ? (
                    <>
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <span className="rounded border border-[#24383D] bg-[#081114] px-1.5 py-0.5 font-mono text-[9px] text-slate-400">
                            val.jsonl
                          </span>
                          <p className="mt-1.5 truncate font-mono text-sm font-semibold text-slate-50">
                            {selectedIntent.intent}
                          </p>
                          <p className="truncate font-mono text-[10px] text-amber-200/85">
                            {selectedIntent.support_team}
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={closeOverlay}
                          aria-label="Close intent detail"
                          className={`${BTN_SECONDARY} flex h-6 w-6 shrink-0 items-center justify-center rounded-lg text-xs`}
                        >
                          ×
                        </button>
                      </div>
                      <div className="flex items-center justify-between font-mono text-xs tabular-nums">
                        <RiskBadge risk={selectedIntent.risk_tier} />
                        <span className="text-emerald-300">
                          F1 {selectedIntent.selected_f1.toFixed(3)}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          closeOverlay();
                          setShowInspector(true);
                        }}
                        className={`${BTN_SECONDARY} w-full py-1.5 font-mono text-[10px]`}
                      >
                        Pin Inspector
                      </button>
                    </>
                  ) : null}
                </div>
              </div>,
              document.body
            )}

          {/* Left-Anchored Floating Routing Breakdown Glass Card (triggered by Routing Breakdown pill) */}
          {activeOverlay === "routing" &&
            typeof document !== "undefined" &&
            createPortal(
              <div
                role="dialog"
                aria-label="Routing Breakdown"
                className={`drawer-fade-in fixed bottom-14 left-4 sm:left-20 ${Z_INDEX.drawer} w-[304px] max-w-[calc(100vw-2rem)] rounded-2xl border border-[#304A50]/85 bg-gradient-to-b from-[#13262B]/94 via-[#0C191D]/96 to-[#070F11]/98 p-4 shadow-[0_24px_64px_rgba(0,0,0,0.68)] backdrop-blur-md`}
              >
                <div className="flex items-center justify-between gap-2 border-b border-[#24383D] pb-2.5">
                  <div>
                    <p className="font-mono text-[9.5px] uppercase tracking-wider text-[#E5DCC5]/85">
                      Routing Breakdown
                    </p>
                    <p className="text-xs font-semibold text-slate-50">
                      Live PostgreSQL · n = {data.total_tickets}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={closeOverlay}
                    aria-label="Close routing breakdown"
                    className={`${BTN_SECONDARY} flex h-6 w-6 items-center justify-center rounded-lg text-xs`}
                  >
                    ×
                  </button>
                </div>
                <div className="mt-3 space-y-2">
                  {(
                    [
                      { key: "auto_handle", label: "AUTO", lane: "all" as CriterionKey },
                      { key: "clarify_with_top_k", label: "CLARIFY", lane: "pending" as CriterionKey },
                      { key: "human_escalate", label: "ESCALATE", lane: "high" as CriterionKey },
                      { key: "suspected_oos_review", label: "OOS", lane: "oos" as CriterionKey },
                    ] as const
                  ).map((row) => {
                    const count = data.by_routing_action[row.key] ?? 0;
                    const pct = data.total_tickets > 0 ? (count / data.total_tickets) * 100 : 0;
                    const activeFilter = selectedBoxId === row.lane;
                    return (
                      <button
                        key={row.key}
                        type="button"
                        onClick={() => handleCriterion(row.lane)}
                        className={`w-full rounded-xl border px-3 py-2 text-left transition ${
                          activeFilter
                            ? "border-[#E5DCC5]/60 bg-[#142529]/90"
                            : "border-[#1E3136] bg-[#081114]/82 hover:border-slate-400/35"
                        }`}
                      >
                        <div className="flex items-center justify-between font-mono text-[10.5px]">
                          <span className="font-semibold text-slate-100">{row.label}</span>
                          <span className="tabular-nums text-slate-300">
                            {count} <span className="text-slate-500">({pct.toFixed(1)}%)</span>
                          </span>
                        </div>
                        <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-[#040708] ring-1 ring-inset ring-[#1E3136]">
                          <div
                            className="h-full rounded-full transition-[width] duration-300"
                            style={{
                              width: `${Math.max(pct, count > 0 ? 3 : 0)}%`,
                              backgroundColor: ACTION_HEX[row.key],
                            }}
                          />
                        </div>
                      </button>
                    );
                  })}
                </div>
                <p className="mt-2.5 font-mono text-[9px] text-slate-500">
                  Click any bar to isolate lane · Esc to close
                </p>
              </div>,
              document.body
            )}

          {/* Bottom-Right Floating Risk Tier / Support Teams Glass Card */}
          {(activeOverlay === "risk" || activeOverlay === "teams") &&
            drawerMeta &&
            typeof document !== "undefined" &&
            createPortal(
              <div
                role="dialog"
                aria-label={drawerMeta.title}
                className={`drawer-fade-in fixed bottom-14 right-4 sm:right-6 ${Z_INDEX.drawer} w-[328px] max-w-[calc(100vw-2rem)] rounded-2xl border border-[#304A50]/85 bg-gradient-to-b from-[#13262B]/94 via-[#0C191D]/96 to-[#070F11]/98 p-4 shadow-[0_24px_64px_rgba(0,0,0,0.68)] backdrop-blur-md`}
              >
                <div className="flex items-center justify-between gap-2 border-b border-[#24383D] pb-2.5">
                  <div>
                    <p className="font-mono text-[9.5px] uppercase tracking-wider text-[#E5DCC5]/85">
                      {activeOverlay === "risk"
                        ? "Risk Tier & Escalation"
                        : "Support Team Allocation"}
                    </p>
                    <p className="text-xs font-semibold text-slate-50">
                      {drawerMeta.title} · T = {activeModel === "OE-CF-001" ? "1.364035" : "1.254235"}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={closeOverlay}
                    aria-label="Close risk and support card"
                    className={`${BTN_SECONDARY} flex h-6 w-6 items-center justify-center rounded-lg text-xs`}
                  >
                    ×
                  </button>
                </div>

                <div className="mt-3 flex items-center justify-between rounded-xl border border-[#1E3136] bg-[#081114]/85 px-3 py-2">
                  <div>
                    <p className="font-mono text-[9px] uppercase text-slate-400">
                      {activeOverlay === "risk" ? "High-Risk Tier" : "Auto-Route Rate"}
                    </p>
                    <p className="mt-0.5 font-mono text-base font-semibold tabular-nums text-slate-50">
                      {activeOverlay === "risk"
                        ? `${data.by_risk_tier.high ?? 0} tickets`
                        : formatPct(data.auto_routing_rate)}
                    </p>
                  </div>
                  <DotMatrixSparkline
                    value={data.auto_routing_rate ?? 0.5}
                    color={activeOverlay === "risk" ? "#fb7185" : "#E5DCC5"}
                  />
                </div>

                <div className="mt-2.5 max-h-[180px] space-y-1.5 overflow-y-auto pr-0.5">
                  {Object.entries(drawerMeta.counts)
                    .sort((a, b) => b[1] - a[1])
                    .map(([key, count]) => {
                      const pct = data.total_tickets > 0 ? (count / data.total_tickets) * 100 : 0;
                      return (
                        <div
                          key={key}
                          className="flex items-center justify-between rounded-lg border border-[#1E3136]/80 bg-[#081114]/75 px-2.5 py-1.5 font-mono text-[10px]"
                        >
                          <span className="truncate text-slate-200">{key}</span>
                          <span className="ml-2 shrink-0 tabular-nums text-slate-400">
                            {count} ({pct.toFixed(1)}%)
                          </span>
                        </div>
                      );
                    })}
                </div>
              </div>,
              document.body
            )}

          {/* Compact Top-Centered Floating KPI Summary Strip */}
          {activeOverlay === "kpi" &&
            typeof document !== "undefined" &&
            createPortal(
              <div
                role="dialog"
                aria-label="Operational KPI Strip"
                className={`drawer-fade-in fixed left-1/2 top-[76px] ${Z_INDEX.drawer} w-[min(56rem,calc(100vw-6rem))] -translate-x-1/2 rounded-2xl border border-[#304A50]/85 bg-gradient-to-b from-[#13262B]/94 via-[#0C191D]/96 to-[#070F11]/98 px-4 py-3 shadow-[0_24px_64px_rgba(0,0,0,0.68)] backdrop-blur-md`}
              >
                <div className="mb-2.5 flex items-center justify-between gap-2">
                  <p className="font-mono text-[10px] uppercase tracking-wider text-[#E5DCC5]/90">
                    Live KPI Summary · {data.active_policy_id ?? "POLICY-BALANCED-980"} · n ={" "}
                    {data.total_tickets}
                  </p>
                  <button
                    type="button"
                    onClick={closeOverlay}
                    aria-label="Close KPI strip"
                    className={`${BTN_SECONDARY} flex h-6 w-6 items-center justify-center rounded-lg text-xs`}
                  >
                    ×
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-4">
                  {kpiItems.map((k) => (
                    <div key={k.label} className={`${GLASS_INSET} px-3 py-2.5`}>
                      <p className="text-[9.5px] uppercase tracking-wider text-slate-400">
                        {k.label}
                      </p>
                      <p className={`mt-1 font-mono text-base font-semibold tabular-nums ${k.tone}`}>
                        {k.value}
                      </p>
                      {k.sub && (
                        <p className="mt-0.5 truncate font-mono text-[9px] text-slate-500">
                          {k.sub}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              </div>,
              document.body
            )}
        </>
      )}
    </div>
  );
}
