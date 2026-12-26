import {
  memo,
  type MutableRefObject,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { RoutingAction } from "../../api/types";
import type { VoiceAudioFrame } from "../../hooks/useVoiceTriage";
import { type AgentPhase, ParticleSphereCore } from "./ParticleSphereCore";
import {
  LEAF_PILL_H,
  MAX_FOCUSED_NODES,
  MAX_OVERVIEW_NODES,
  UNIFIED_ROW_H,
  computeLanePillSlots,
  computeSemicircularLayout,
  computeUnifiedArcLayout,
  computeUnifiedRollingPoint,
  semicircularArcX,
} from "./overviewHierarchy";

export type StreamCriterion = {
  key: string;
  label: string;
  value: string;
};

export type StreamItem = {
  id: string;
  title: string;
  subtitle: string;
  metric: string;
  tone: string;
  tag: string;
};

type Props = {
  coreLabel: string;
  coreSub: string;
  coreAction: RoutingAction | "idle";
  coreConfidence: number | null;
  streamColor: string;
  criteria: StreamCriterion[];
  activeKey: string | null;
  onCriterion: (key: string) => void;
  items: StreamItem[];
  multiLaneItems?: Record<string, StreamItem[]>;
  multiLaneTotals?: Record<string, number>;
  laneColors?: Record<string, string>;
  onSelectLaneItem?: (laneKey: string, id: string, anchor?: { x: number; y: number }) => void;
  onResetOverview?: () => void;
  unifiedMonochrome?: boolean;
  selectedId: string | null;
  onSelect: (id: string, anchor?: { x: number; y: number }) => void;
  emptyText: string;
  audioLevelRef?: MutableRefObject<number>;
  audioDataRef?: MutableRefObject<VoiceAudioFrame>;
  isListening?: boolean;
  agentPhase?: AgentPhase;
  forceReducedMotion?: boolean;
  onOrbClick?: () => void;
};

const ORB_SIZE = 296;
const ORB_HALF = ORB_SIZE / 2;
const MIN_HEIGHT = 640;
const CARD_W = 192;
const CARD_H = 60;
const ITEM_W = 232;
const LABEL_W = 240;
const ROW_H = 30;
const ROLL_SPEED = 0.32; // smooth continuous roll (items per second)
const INITIAL_WIDTH = 980;

/** Bottom clearance reserved for the floating zoom/lane toolbar in fit-safe framing. */
const FIT_SAFE_BOTTOM = 76;
const FIT_SAFE_TOP = 28;

/** Scale-aware pan bounds so the stage can never be dragged fully off-screen. */
export function clampPan(
  pan: { x: number; y: number },
  width: number,
  height: number,
  zoom: number
): { x: number; y: number } {
  const maxX = Math.max(60, width * 0.22 + Math.max(0, zoom - 1) * width * 0.5);
  const maxY = Math.max(48, height * 0.2 + Math.max(0, zoom - 1) * height * 0.5);
  return {
    x: Math.max(-maxX, Math.min(maxX, pan.x)),
    y: Math.max(-maxY, Math.min(maxY, pan.y)),
  };
}

function geometry(width: number, height: number, criteriaCount: number, fitSafe = false) {
  const usable = Math.max(660, width - 32);
  const orbRadius = 136;
  const innerSpace = Math.max(120, usable - orbRadius * 2 - CARD_W - LABEL_W);
  const gapOrbToCard = innerSpace * 0.28;
  const gapCardToArc = innerSpace * 0.24;
  const bulge = innerSpace * 0.48;
  const totalSpan = orbRadius * 2 + gapOrbToCard + CARD_W + gapCardToArc + bulge + LABEL_W;
  const startX = Math.max(12, (width - totalSpan) / 2);

  const orbX = startX + orbRadius;
  const orbY = height / 2;
  const cardX = orbX + orbRadius + gapOrbToCard;
  const n = Math.max(criteriaCount, 1);
  const spanTop = Math.min(height * 0.16, 130);
  const spanBot = Math.max(height - spanTop, orbY + 120);
  const cardYs = Array.from({ length: n }, (_, i) =>
    n === 1 ? orbY : spanTop + ((spanBot - spanTop) * i) / (n - 1)
  );
  const hubX = cardX + CARD_W;
  const arcBaseX = hubX + gapCardToArc;
  const rawArcRy = Math.max(250, height * 0.455);
  // Fit-safe framing keeps the tallest arcs clear of the top edge and bottom zoom bar
  const arcRy = fitSafe
    ? Math.max(120, Math.min(rawArcRy, Math.min(orbY - FIT_SAFE_TOP, height - FIT_SAFE_BOTTOM - orbY)))
    : rawArcRy;
  return { orbX, orbY, cardX, cardYs, hubX, arcBaseX, bulge, arcRy };
}

function slotPosition(t: number, g: ReturnType<typeof geometry>, isStatic: boolean) {
  const curveBulge = isStatic ? g.bulge * 0.65 : g.bulge;
  const x = g.arcBaseX + curveBulge * Math.sqrt(Math.max(0, 1 - t * t));
  const y = g.orbY + t * g.arcRy;
  // Crisp 1.0 opacity across middle 86% of rolling arc; silky fade right at wrap poles
  const opacity = isStatic
    ? 1
    : Math.max(0, Math.min(1, (1.0 - Math.abs(t)) / 0.14));
  return { x, y, opacity };
}

const CriteriaCardButton = memo(function CriteriaCardButton({
  criterion,
  isActive,
  isOverviewAllActive,
  isDimmed,
  unifiedMonochrome,
  accentColor,
  overflowCount,
  initX,
  initY,
  onCriterion,
  setRef,
}: {
  criterion: StreamCriterion;
  isActive: boolean;
  isOverviewAllActive: boolean;
  isDimmed: boolean;
  unifiedMonochrome?: boolean;
  accentColor?: string;
  overflowCount?: number;
  initX: number;
  initY: number;
  onCriterion: (key: string) => void;
  setRef: (el: HTMLButtonElement | null) => void;
}) {
  const accent = accentColor ?? "#E5DCC5";
  const activeClass = unifiedMonochrome
    ? "border-[#E5DCC5]/65 bg-gradient-to-r from-[#0E1B20]/96 via-[#122026]/95 to-[#1A2120]/92 opacity-100 shadow-[0_0_22px_rgba(229,220,197,0.14)]"
    : "border-amber-200/75 bg-gradient-to-r from-[#121B28]/96 via-[#172131]/95 to-[#27241B]/92 opacity-100 shadow-[0_0_24px_rgba(253,230,138,0.2)]";
  const dimmedClass = unifiedMonochrome
    ? "border-slate-200/[0.08] bg-gradient-to-b from-[#081014]/88 to-[#05090C]/92 opacity-35 hover:border-slate-200/[0.22] hover:opacity-75"
    : "border-slate-700/45 bg-gradient-to-b from-[#0A131C]/92 to-[#060B11]/95 opacity-55 hover:border-slate-500/75 hover:opacity-95";
  return (
    <button
      ref={setRef}
      type="button"
      onClick={() => onCriterion(criterion.key)}
      aria-pressed={isActive}
      className={`absolute left-0 top-0 z-[2] flex flex-col justify-center rounded-xl border px-4 text-left transition-[opacity,border-color,box-shadow] duration-200 ${
        isActive
          ? activeClass
          : isOverviewAllActive
            ? "border-slate-200/[0.18] bg-gradient-to-r from-[#0B161C]/95 via-[#0E1B21]/94 to-[#122026]/92 opacity-100 shadow-[0_0_18px_rgba(226,232,240,0.04)] hover:border-slate-200/[0.34]"
            : isDimmed
              ? dimmedClass
              : "border-slate-700/55 bg-gradient-to-b from-[#0C1722]/96 to-[#070D14]/98 hover:border-slate-500/70"
      }`}
      style={{
        width: CARD_W,
        height: CARD_H,
        borderColor: isOverviewAllActive ? "rgba(226, 232, 240, 0.18)" : undefined,
        transform: `translate3d(${initX.toFixed(1)}px, ${(initY - CARD_H / 2).toFixed(1)}px, 0)`,
      }}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-mono text-xl font-semibold leading-none tabular-nums text-slate-50">
          {criterion.value}
        </span>
        {(isOverviewAllActive || isActive) && (
          <span
            aria-hidden="true"
            className="h-1.5 w-1.5 rounded-full"
            style={{
              backgroundColor: isActive ? "#E5DCC5" : accent,
              boxShadow: isActive
                ? "0 0 8px rgba(229, 220, 197, 0.65)"
                : "0 0 6px rgba(226, 232, 240, 0.35)",
            }}
          />
        )}
      </div>
      <div className="mt-1 flex items-center justify-between gap-1.5">
        <span className="truncate text-[11px] tracking-wide text-slate-400">
          {criterion.label}
        </span>
        {typeof overflowCount === "number" && overflowCount > 0 && (isOverviewAllActive || isActive) && (
          <span className="shrink-0 rounded-full bg-slate-200/[0.06] px-1.5 py-[1px] font-mono text-[8.5px] font-medium tabular-nums text-slate-300/90 ring-1 ring-inset ring-slate-200/[0.14]">
            +{overflowCount}
          </span>
        )}
      </div>
    </button>
  );
});

const MultiLaneLeafChip = memo(function MultiLaneLeafChip({
  laneKey,
  item,
  accent,
  isSelected,
  onSelectLaneItem,
  onHoverChange,
  setRef,
}: {
  laneKey: string;
  item: StreamItem;
  accent: string;
  isSelected: boolean;
  onSelectLaneItem?: (laneKey: string, id: string, anchor?: { x: number; y: number }) => void;
  onHoverChange: (hovered: boolean) => void;
  setRef: (el: HTMLButtonElement | null) => void;
}) {
  const tagColor = item.tone || accent;
  return (
    <button
      ref={setRef}
      type="button"
      onClick={(e) => onSelectLaneItem?.(laneKey, item.id, { x: e.clientX, y: e.clientY })}
      onMouseEnter={() => onHoverChange(true)}
      onMouseLeave={() => onHoverChange(false)}
      title={`${item.title} · ${item.metric} (${item.tag})`}
      className={`group absolute left-0 top-0 flex flex-col justify-center overflow-hidden rounded-md px-1 text-left transition-colors duration-150 will-change-transform ${
        isSelected ? "bg-slate-200/[0.06]" : "hover:bg-slate-200/[0.04]"
      }`}
      style={{ height: UNIFIED_ROW_H, opacity: 0, width: 224, maxWidth: 224 }}
    >
      <div className="min-w-0 w-full overflow-hidden">
        <p
          className={`truncate font-sans text-[11px] font-medium leading-[1.2] ${
            isSelected ? "text-[#F8FAFC]" : "text-slate-100/92 group-hover:text-white"
          }`}
        >
          {item.title}
        </p>
        <div className="mt-[1px] flex items-center gap-1.5">
          <span className="font-mono text-[9px] leading-none tabular-nums text-slate-400">
            {item.metric}
          </span>
          <span
            className="font-mono text-[8.5px] font-medium leading-none tracking-wide"
            style={{ color: isSelected ? "#E5DCC5" : tagColor }}
          >
            {item.tag}
          </span>
        </div>
      </div>
    </button>
  );
});

const StreamItemRow = memo(function StreamItemRow({
  item,
  isSelected,
  unifiedMonochrome,
  onSelect,
  onHoverChange,
  setRef,
}: {
  item: StreamItem;
  isSelected: boolean;
  unifiedMonochrome?: boolean;
  onSelect: (id: string, anchor?: { x: number; y: number }) => void;
  onHoverChange: (hovered: boolean) => void;
  setRef: (el: HTMLButtonElement | null) => void;
}) {
  return (
    <button
      ref={setRef}
      type="button"
      onClick={(e) => onSelect(item.id, { x: e.clientX, y: e.clientY })}
      onMouseEnter={() => onHoverChange(true)}
      onMouseLeave={() => onHoverChange(false)}
      className={`absolute left-0 top-0 overflow-hidden rounded-md px-1.5 py-0.5 text-left transition-colors duration-100 will-change-transform ${
        unifiedMonochrome
          ? isSelected
            ? "bg-slate-200/[0.06]"
            : "hover:bg-slate-200/[0.04]"
          : isSelected
            ? "bg-slate-800/72 ring-1 ring-inset ring-amber-200/45"
            : "hover:bg-slate-900/75"
      }`}
      style={{ width: ITEM_W, maxWidth: ITEM_W, opacity: 0 }}
    >
      <p className="truncate font-sans text-[11px] font-medium leading-tight text-slate-100/95">
        {item.title}
      </p>
      <div className="mt-0.5 flex items-center gap-1.5">
        <span className="font-mono text-[9px] tabular-nums text-slate-400">{item.metric}</span>
        {unifiedMonochrome ? (
          <span
            className="font-mono text-[8.5px] font-medium tracking-wide"
            style={{ color: isSelected ? "#E5DCC5" : item.tone }}
          >
            {item.tag}
          </span>
        ) : (
          <>
            <span
              className="rounded px-1 font-mono text-[8.5px] font-semibold"
              style={{ color: item.tone, backgroundColor: `${item.tone}22` }}
            >
              {item.tag}
            </span>
            <span className="flex gap-0.5">
              <span className="h-1 w-1 rounded-full" style={{ backgroundColor: item.tone }} />
              <span
                className="h-1 w-1 rounded-full opacity-55"
                style={{ backgroundColor: item.tone }}
              />
            </span>
          </>
        )}
      </div>
    </button>
  );
});

export const ModelStreamCanvas = memo(function ModelStreamCanvas(props: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const orbWrapRef = useRef<HTMLDivElement | null>(null);
  const cardRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const emptyRef = useRef<HTMLDivElement | null>(null);
  const itemRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const multiItemRefs = useRef<Record<string, (HTMLButtonElement | null)[]>>({});
  const prevHiddenRef = useRef<boolean[]>([]);
  const propsRef = useRef(props);
  propsRef.current = props;
  const lastMultiModeRef = useRef<boolean | null>(null);

  const widthRef = useRef(INITIAL_WIDTH);
  const viewHeightRef = useRef(MIN_HEIGHT);
  const canvasHeightRef = useRef(MIN_HEIGHT);
  const layoutDirtyRef = useRef(true);
  const lastCriteriaCountRef = useRef(props.criteria.length);
  const inViewRef = useRef(true);

  const [expandAll, setExpandAll] = useState(false);
  const expandAllRef = useRef(false);
  expandAllRef.current = expandAll;
  const [maxFit, setMaxFit] = useState(18);
  const maxFitRef = useRef(18);

  const scrollRef = useRef(0);
  const targetScrollRef = useRef(0);
  const velocityScrollRef = useRef(0);
  const unifiedPhaseRef = useRef(0);
  const targetUnifiedPhaseRef = useRef(0);
  const velocityUnifiedRef = useRef(0);
  const hoverRef = useRef(false);
  const scrollPauseUntilRef = useRef(0);
  const targetZoomRef = useRef(1);
  const currentZoomRef = useRef(1);
  const targetPanRef = useRef({ x: 0, y: 0 });
  const currentPanRef = useRef({ x: 0, y: 0 });
  const draggingRef = useRef<{
    active: boolean;
    mode: "pan" | "scrub";
    startX: number;
    startY: number;
    lastY: number;
    lastT: number;
    origX: number;
    origY: number;
  }>({
    active: false,
    mode: "pan",
    startX: 0,
    startY: 0,
    lastY: 0,
    lastT: 0,
    origX: 0,
    origY: 0,
  });
  const [dragging, setDragging] = useState(false);
  const [zoomPct, setZoomPct] = useState(100);

  const adjustZoom = (delta: number) => {
    const next = Math.max(0.65, Math.min(1.4, targetZoomRef.current + delta));
    targetZoomRef.current = Number(next.toFixed(2));
    setZoomPct(Math.round(targetZoomRef.current * 100));
  };

  const resetView = () => {
    targetZoomRef.current = 1;
    targetPanRef.current = { x: 0, y: 0 };
    setZoomPct(100);
  };

  // Fit-to-lane: collapse any expanded list, recenter, and frame the arc inside the viewport
  const fitToLane = () => {
    setExpandAll(false);
    targetZoomRef.current = 1;
    targetPanRef.current = { x: 0, y: 0 };
    setZoomPct(100);
    if (containerRef.current) containerRef.current.scrollTop = 0;
  };

  const isMultiOverview = props.activeKey === null && Boolean(props.multiLaneItems);
  // Hard viewport windowing in unified monochrome mode prevents full-dataset vertical curtain dumps
  const canExpand = !isMultiOverview && !props.unifiedMonochrome && props.items.length > maxFit;
  const effectiveExpand = expandAll && canExpand;
  const visibleFocusedItems = useMemo(
    () =>
      props.unifiedMonochrome && !isMultiOverview
        ? props.items.slice(0, MAX_FOCUSED_NODES)
        : props.items,
    [props.unifiedMonochrome, isMultiOverview, props.items]
  );
  const stageHeight = effectiveExpand
    ? Math.max(viewHeightRef.current, props.items.length * ROW_H + 88)
    : undefined;

  useEffect(() => {
    layoutDirtyRef.current = true;
    if (effectiveExpand && containerRef.current) {
      const el = containerRef.current;
      window.requestAnimationFrame(() => {
        el.scrollTop = Math.max(0, (el.scrollHeight - el.clientHeight) * 0.5);
      });
    }
  }, [effectiveExpand, props.items.length]);

  // Zero-re-render ResizeObserver tracks BOTH width and height cleanly
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      const w = Math.round(rect?.width ?? INITIAL_WIDTH);
      const h = Math.max(MIN_HEIGHT, Math.round(rect?.height ?? MIN_HEIGHT));
      if (w !== widthRef.current || h !== viewHeightRef.current) {
        widthRef.current = w;
        viewHeightRef.current = h;
        const nextFit = Math.max(12, Math.min(20, Math.floor((h - 88) / 32)));
        if (nextFit !== maxFitRef.current) {
          maxFitRef.current = nextFit;
          setMaxFit(nextFit);
        }
        layoutDirtyRef.current = true;
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Reset hover lock and re-center/clamp viewport framing whenever active lane changes
  useEffect(() => {
    hoverRef.current = false;
    if (props.unifiedMonochrome) {
      setExpandAll(false);
      targetPanRef.current = { x: 0, y: 0 };
      const clampedZoom = Math.max(0.85, Math.min(1.15, targetZoomRef.current));
      if (clampedZoom !== targetZoomRef.current) {
        targetZoomRef.current = clampedZoom;
        setZoomPct(Math.round(clampedZoom * 100));
      }
    }
  }, [props.activeKey, props.items.length, props.unifiedMonochrome]);

  // Native non-passive wheel listener: buttery damped scrolling across 5-lane overview & isolated lanes
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        const next = Math.max(0.65, Math.min(1.4, targetZoomRef.current + (e.deltaY < 0 ? 0.08 : -0.08)));
        targetZoomRef.current = Number(next.toFixed(2));
        setZoomPct(Math.round(targetZoomRef.current * 100));
        return;
      }
      if (expandAllRef.current) return;
      const p = propsRef.current;
      const inOverview = p.activeKey === null && Boolean(p.multiLaneItems);
      const delta = (e.deltaY + e.deltaX * 0.65) * 0.011;
      if (inOverview && p.unifiedMonochrome) {
        e.preventDefault();
        targetUnifiedPhaseRef.current += delta;
        velocityUnifiedRef.current = 0;
        scrollPauseUntilRef.current = performance.now() + 220;
      } else if (p.items.length >= 4) {
        e.preventDefault();
        targetScrollRef.current += delta;
        velocityScrollRef.current = 0;
        scrollPauseUntilRef.current = performance.now() + 220;
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  // Pause non-essential rolling ticks briefly during active scrolling
  useEffect(() => {
    const onScroll = () => {
      scrollPauseUntilRef.current = performance.now() + 120;
    };
    const el = containerRef.current;
    el?.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("scroll", onScroll, { passive: true, capture: true });
    return () => {
      el?.removeEventListener("scroll", onScroll);
      window.removeEventListener("scroll", onScroll, true);
    };
  }, []);

  // Pause rAF rendering whenever canvas scrolls out of view
  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      (entries) => {
        inViewRef.current = entries[0]?.isIntersecting ?? true;
      },
      { threshold: 0.01 }
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reduced =
      typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;

    let rafId = 0;
    let last = performance.now();
    const start = last;
    // Grow-immediately / shrink-lazily canvas backing store prevents mid-slide realloc jank
    let backingW = 0;
    let backingH = 0;
    let shrinkTimer: number | null = null;
    let pendingShrink = false;
    // Cached gradients rebuilt only when coordinates move
    let cachedFlareX = -1;
    let cachedFlareY = -1;
    let cachedFlareGrad: CanvasGradient | null = null;
    let cachedDefX0 = -1;
    let cachedDefX1 = -1;
    let cachedDefY = -1;
    let cachedDefaultGrad: CanvasGradient | null = null;

    const frame = (now: number) => {
      rafId = requestAnimationFrame(frame);
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (document.hidden || !inViewRef.current) return;

      const p = propsRef.current;
      const w = widthRef.current;
      const viewH = viewHeightRef.current;
      const multiMode = p.activeKey === null && Boolean(p.multiLaneItems);
      const activeItems =
        p.unifiedMonochrome && !multiMode ? p.items.slice(0, MAX_FOCUSED_NODES) : p.items;
      const n = activeItems.length;
      const fitCount = maxFitRef.current;
      const isExpanded = !multiMode && expandAllRef.current && n > fitCount;
      const h = isExpanded ? Math.max(viewH, n * ROW_H + 88) : viewH;
      if (h !== canvasHeightRef.current) {
        canvasHeightRef.current = h;
        layoutDirtyRef.current = true;
      }

      const g = geometry(w, h, p.criteria.length, Boolean(p.unifiedMonochrome));
      const isUnifiedOverview = Boolean(p.unifiedMonochrome) && multiMode;
      const unified = isUnifiedOverview
        ? computeUnifiedArcLayout({ width: w, height: h, laneCount: p.criteria.length })
        : null;
      const semi =
        multiMode && !isUnifiedOverview
          ? computeSemicircularLayout({ width: w, height: h, laneCount: p.criteria.length })
          : null;
      const rolling = !multiMode && !isExpanded && n >= 4;
      const motionOn = !reduced?.matches && !p.forceReducedMotion;

      // Position orb, cards, and empty badge directly via GPU translate3d on resize or mode swap
      if (
        layoutDirtyRef.current ||
        lastCriteriaCountRef.current !== p.criteria.length ||
        lastMultiModeRef.current !== multiMode
      ) {
        layoutDirtyRef.current = false;
        lastCriteriaCountRef.current = p.criteria.length;
        lastMultiModeRef.current = multiMode;

        const targetOrbX = unified ? unified.orbX : semi ? semi.orbX : g.orbX;
        const targetOrbY = unified ? unified.orbY : semi ? semi.orbY : g.orbY;
        if (orbWrapRef.current) {
          orbWrapRef.current.style.transform = `translate3d(${(targetOrbX - ORB_HALF).toFixed(1)}px, ${(targetOrbY - ORB_HALF).toFixed(1)}px, 0)`;
        }
        for (let i = 0; i < p.criteria.length; i++) {
          const cardEl = cardRefs.current[i];
          if (cardEl) {
            const cx = unified
              ? unified.cardXs[i] ?? g.cardX
              : semi
                ? semi.cardXs[i] ?? g.cardX
                : g.cardX;
            const cy = unified
              ? unified.cardYs[i] ?? targetOrbY
              : semi
                ? semi.cardYs[i] ?? targetOrbY
                : g.cardYs[i] ?? g.orbY;
            cardEl.style.transform = `translate3d(${cx.toFixed(1)}px, ${(cy - CARD_H / 2).toFixed(1)}px, 0)`;
          }
        }
        if (emptyRef.current) {
          emptyRef.current.style.transform = `translate3d(${g.arcBaseX.toFixed(1)}px, ${(g.orbY - 18).toFixed(1)}px, 0)`;
        }
      }

      const dtClamped = Math.min(0.05, dt);
      const lerpAlpha = 1 - Math.exp(-dtClamped * 12);
      const canAutoDrift =
        motionOn && !hoverRef.current && !draggingRef.current.active && now >= scrollPauseUntilRef.current;

      if (rolling) {
        if (canAutoDrift) {
          const autoSpeed = p.unifiedMonochrome ? 0.18 : ROLL_SPEED;
          targetScrollRef.current += dtClamped * autoSpeed;
        } else if (!draggingRef.current.active && Math.abs(velocityScrollRef.current) > 0.001) {
          targetScrollRef.current += velocityScrollRef.current * dtClamped;
          velocityScrollRef.current *= Math.exp(-dtClamped * 6);
        }
        scrollRef.current += (targetScrollRef.current - scrollRef.current) * lerpAlpha;
      }

      if (isUnifiedOverview) {
        if (canAutoDrift) {
          targetUnifiedPhaseRef.current += dtClamped * 0.42;
        } else if (!draggingRef.current.active && Math.abs(velocityUnifiedRef.current) > 0.001) {
          targetUnifiedPhaseRef.current += velocityUnifiedRef.current * dtClamped;
          velocityUnifiedRef.current *= Math.exp(-dtClamped * 6);
        }
        unifiedPhaseRef.current += (targetUnifiedPhaseRef.current - unifiedPhaseRef.current) * lerpAlpha;
      }

      // Smooth damped zoom + pan interpolation (zero React re-renders per frame)
      const zDiff = targetZoomRef.current - currentZoomRef.current;
      if (Math.abs(zDiff) > 0.0005) {
        currentZoomRef.current += motionOn ? zDiff * Math.min(1, dt * 10) : zDiff;
      } else {
        currentZoomRef.current = targetZoomRef.current;
      }
      const pxDiff = targetPanRef.current.x - currentPanRef.current.x;
      const pyDiff = targetPanRef.current.y - currentPanRef.current.y;
      if (Math.abs(pxDiff) > 0.05 || Math.abs(pyDiff) > 0.05) {
        const damp = motionOn ? Math.min(1, dt * 12) : 1;
        currentPanRef.current.x += pxDiff * damp;
        currentPanRef.current.y += pyDiff * damp;
      } else {
        currentPanRef.current.x = targetPanRef.current.x;
        currentPanRef.current.y = targetPanRef.current.y;
      }
      // Keep pan bounded relative to the current zoom so tall arcs never drift off-screen
      const clamped = clampPan(targetPanRef.current, w, viewH, targetZoomRef.current);
      if (clamped.x !== targetPanRef.current.x || clamped.y !== targetPanRef.current.y) {
        targetPanRef.current = clamped;
      }
      if (stageRef.current) {
        stageRef.current.style.transform = `translate3d(${currentPanRef.current.x.toFixed(1)}px, ${currentPanRef.current.y.toFixed(1)}px, 0) scale(${currentZoomRef.current.toFixed(4)})`;
      }

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.round(w * dpr);
      const targetH = Math.round(h * dpr);
      if (targetW > backingW || targetH !== backingH || pendingShrink) {
        if (shrinkTimer !== null) {
          window.clearTimeout(shrinkTimer);
          shrinkTimer = null;
        }
        backingW =
          pendingShrink && targetW <= backingW ? targetW + 64 : Math.max(targetW + 160, backingW);
        pendingShrink = false;
        backingH = targetH;
        canvas.width = backingW;
        canvas.height = backingH;
        canvas.style.width = `${(backingW / dpr).toFixed(1)}px`;
        canvas.style.height = `${h}px`;
      } else if (backingW - targetW > 320 && shrinkTimer === null) {
        shrinkTimer = window.setTimeout(() => {
          shrinkTimer = null;
          pendingShrink = true;
        }, 260);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const activeIdx =
        p.activeKey === null
          ? -1
          : Math.max(
              0,
              p.criteria.findIndex((c) => c.key === p.activeKey)
            );
      // Anchored right at the enlarged close-hugging orbital ring (~82px from orb center)
      const orbEdge = g.orbX + 82;

      if (multiMode && p.multiLaneItems && unified) {
        // Hide single-arc rows during unified 5-lane semicircular sweep
        for (let i = 0; i < itemRefs.current.length; i++) {
          const el = itemRefs.current[i];
          if (el && !prevHiddenRef.current[i]) {
            prevHiddenRef.current[i] = true;
            el.style.opacity = "0";
            el.style.pointerEvents = "none";
          }
        }

        const elapsed = (now - start) / 1000;

        // Faint concentric ripples around left core orb (no orbit tracks behind leaf labels)
        ctx.save();
        for (let rIdx = 0; rIdx < 3; rIdx++) {
          const baseR = 104 + rIdx * 26;
          const pulse = motionOn ? Math.sin(elapsed * 0.5 - rIdx * 0.85) * 3.0 : 0;
          ctx.beginPath();
          ctx.arc(unified.orbX, unified.orbY, baseR + pulse, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(226, 232, 240, ${(0.085 - rIdx * 0.022).toFixed(3)})`;
          ctx.lineWidth = 0.75;
          ctx.stroke();
        }
        ctx.restore();

        // Cohesive monochrome ivory/off-white filaments with gentle screen-blend overlap
        ctx.save();
        ctx.globalCompositeOperation = "screen";

        // 1. Orb -> 5 stacked metric boxes
        unified.cardYs.forEach((cy, i) => {
          const cx = unified.cardXs[i] ?? g.cardX;
          const dx = cx - unified.orbEdge;
          const c1x = unified.orbEdge + dx * 0.56;
          const c2x = cx - dx * 0.34;

          ctx.beginPath();
          ctx.moveTo(unified.orbEdge, unified.orbY);
          ctx.bezierCurveTo(c1x, unified.orbY, c2x, cy, cx, cy);
          ctx.strokeStyle = "rgba(229, 220, 197, 0.06)";
          ctx.lineWidth = 2.6;
          ctx.stroke();

          ctx.beginPath();
          ctx.moveTo(unified.orbEdge, unified.orbY);
          ctx.bezierCurveTo(c1x, unified.orbY, c2x, cy, cx, cy);
          ctx.strokeStyle = "rgba(229, 220, 197, 0.35)";
          ctx.lineWidth = 1.1;
          ctx.stroke();

          if (motionOn) {
            const tt = (elapsed * (0.18 + i * 0.016) + i * 0.19) % 1;
            const inv = 1 - tt;
            const px =
              inv ** 3 * unified.orbEdge +
              3 * inv ** 2 * tt * c1x +
              3 * inv * tt ** 2 * c2x +
              tt ** 3 * cx;
            const py =
              inv ** 3 * unified.orbY +
              3 * inv ** 2 * tt * unified.orbY +
              3 * inv * tt ** 2 * cy +
              tt ** 3 * cy;
            ctx.beginPath();
            ctx.arc(px, py, 3.6, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(229, 220, 197, 0.14)";
            ctx.fill();
            ctx.beginPath();
            ctx.arc(px, py, 1.4, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(248, 250, 252, 0.72)";
            ctx.fill();
          }
        });

        // Subtle origin flares on each of the 5 box right edges
        unified.cardYs.forEach((hubY, i) => {
          const hubX = unified.hubXs[i] ?? g.hubX;
          const flare = ctx.createRadialGradient(hubX + 2, hubY, 1, hubX + 2, hubY, 18);
          flare.addColorStop(0, "rgba(229, 220, 197, 0.22)");
          flare.addColorStop(1, "rgba(4, 7, 8, 0)");
          ctx.fillStyle = flare;
          ctx.beginPath();
          ctx.arc(hubX + 2, hubY, 18, 0, Math.PI * 2);
          ctx.fill();
        });

        // 2. Continuous smooth semicircular ring across all 5 lanes with boundary fade-in/out
        const ringEntries: Array<{
          laneIndex: number;
          item: StreamItem;
          el: HTMLButtonElement | null;
        }> = [];
        p.criteria.forEach((c, laneIdx) => {
          const laneItems = p.multiLaneItems?.[c.key] ?? [];
          const laneRefs = multiItemRefs.current[c.key] ?? [];
          for (let j = 0; j < laneItems.length; j++) {
            ringEntries.push({
              laneIndex: laneIdx,
              item: laneItems[j],
              el: laneRefs[j] ?? null,
            });
          }
        });

        const totalRing = ringEntries.length;
        const visibleSpan = Math.max(1, Math.min(MAX_OVERVIEW_NODES, unified.slots.length));

        for (let idx = 0; idx < totalRing; idx++) {
          const entry = ringEntries[idx];
          const pt = computeUnifiedRollingPoint({
            index: idx,
            totalItems: totalRing,
            phase: unifiedPhaseRef.current,
            visibleSpan,
            layout: unified,
          });

          const el = entry.el;
          const isSelected = entry.item.id === p.selectedId;
          if (!pt.visible) {
            if (el) {
              el.style.opacity = "0";
              el.style.pointerEvents = "none";
            }
            continue;
          }

          if (el) {
            el.style.width = `${unified.labelW}px`;
            el.style.maxWidth = `${unified.labelW}px`;
            el.style.transform = `translate3d(${pt.labelX.toFixed(1)}px, ${pt.labelY.toFixed(1)}px, 0)`;
            el.style.opacity = pt.opacity.toFixed(3);
            el.style.pointerEvents = pt.opacity > 0.2 ? "auto" : "none";
            el.style.zIndex = isSelected ? "4" : "2";
          }

          const hubX = unified.hubXs[entry.laneIndex] ?? g.hubX;
          const hubY = unified.cardYs[entry.laneIndex] ?? unified.orbY;

          ctx.save();
          ctx.globalAlpha = pt.opacity;

          // Dense cross-web: every other box sends a faint ivory string to this node
          for (let li = 0; li < unified.cardYs.length; li++) {
            if (li === entry.laneIndex) continue;
            const ox = unified.hubXs[li] ?? g.hubX;
            const oy = unified.cardYs[li] ?? unified.orbY;
            const odx = pt.arcX - ox;
            ctx.beginPath();
            ctx.moveTo(ox, oy);
            ctx.bezierCurveTo(ox + odx * 0.5, oy, pt.arcX - odx * 0.38, pt.arcY, pt.arcX, pt.arcY);
            ctx.strokeStyle = "rgba(226, 232, 240, 0.07)";
            ctx.lineWidth = 0.6;
            ctx.stroke();
          }

          const dx = pt.arcX - hubX;
          const c1x = hubX + dx * (0.44 + (entry.laneIndex % 3) * 0.04);
          const c1y = hubY;
          const c2x = pt.arcX - dx * 0.36;
          const c2y = pt.arcY;

          if (isSelected) {
            ctx.beginPath();
            ctx.moveTo(hubX, hubY);
            ctx.bezierCurveTo(c1x, c1y, c2x, c2y, pt.arcX, pt.arcY);
            ctx.strokeStyle = "rgba(229, 220, 197, 0.2)";
            ctx.lineWidth = 2.8;
            ctx.stroke();
          }

          const filGrad = ctx.createLinearGradient(hubX, hubY, pt.arcX, pt.arcY);
          if (isSelected) {
            filGrad.addColorStop(0, "rgba(229, 220, 197, 0.65)");
            filGrad.addColorStop(1, "rgba(248, 250, 252, 0.85)");
          } else {
            filGrad.addColorStop(0, "rgba(229, 220, 197, 0.34)");
            filGrad.addColorStop(0.5, "rgba(226, 232, 240, 0.24)");
            filGrad.addColorStop(1, "rgba(229, 220, 197, 0.42)");
          }
          ctx.beginPath();
          ctx.moveTo(hubX, hubY);
          ctx.bezierCurveTo(c1x, c1y, c2x, c2y, pt.arcX, pt.arcY);
          ctx.strokeStyle = filGrad;
          ctx.lineWidth = isSelected ? 1.4 : 1.0;
          ctx.stroke();

          if ((idx % 5 === 1 || isSelected) && motionOn) {
            const tt = (elapsed * (0.18 + entry.laneIndex * 0.018) + idx * 0.09) % 1;
            const inv = 1 - tt;
            const px =
              inv ** 3 * hubX +
              3 * inv ** 2 * tt * c1x +
              3 * inv * tt ** 2 * c2x +
              tt ** 3 * pt.arcX;
            const py =
              inv ** 3 * hubY +
              3 * inv ** 2 * tt * c1y +
              3 * inv * tt ** 2 * c2y +
              tt ** 3 * pt.arcY;
            ctx.beginPath();
            ctx.arc(px, py, 1.35, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(248, 250, 252, 0.72)";
            ctx.fill();
          }

          // Crisp dot marker sitting directly on the implied semicircular arc
          ctx.beginPath();
          ctx.arc(pt.arcX, pt.arcY, isSelected ? 6.2 : 5.4, 0, Math.PI * 2);
          ctx.fillStyle = isSelected
            ? "rgba(248, 250, 252, 0.24)"
            : "rgba(229, 220, 197, 0.16)";
          ctx.fill();
          ctx.beginPath();
          ctx.arc(pt.arcX, pt.arcY, isSelected ? 3.4 : 2.9, 0, Math.PI * 2);
          ctx.fillStyle = isSelected ? "#F8FAFC" : "rgba(236, 228, 206, 0.95)";
          ctx.fill();

          ctx.restore();
        }

        ctx.restore();
        return;
      }

      if (multiMode && p.multiLaneItems && semi) {
        // Hide single-arc rows during simultaneous 5-lane semicircular overview
        for (let i = 0; i < itemRefs.current.length; i++) {
          const el = itemRefs.current[i];
          if (el && !prevHiddenRef.current[i]) {
            prevHiddenRef.current[i] = true;
            el.style.opacity = "0";
            el.style.pointerEvents = "none";
          }
        }

        const elapsed = (now - start) / 1000;

        // 0. Faint concentric ripples around the left core orb (no orbital tracks behind intent nodes)
        ctx.save();
        for (let rIdx = 0; rIdx < 3; rIdx++) {
          const baseR = 104 + rIdx * 26;
          const pulse = motionOn ? Math.sin(elapsed * 0.55 - rIdx * 0.9) * 3.5 : 0;
          ctx.beginPath();
          ctx.arc(semi.orbX, semi.orbY, baseR + pulse, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(226, 232, 240, ${(0.10 - rIdx * 0.025).toFixed(3)})`;
          ctx.lineWidth = 0.75;
          ctx.stroke();
        }
        ctx.restore();

        // Subtle screen blend for overlapping off-white/ivory fine-line Bezier filaments
        ctx.save();
        ctx.globalCompositeOperation = "screen";

        // 1. Monochrome ivory/off-white Bezier filaments: orb -> 5 stacked category cards
        semi.cardYs.forEach((cy, i) => {
          const cx = semi.cardXs[i] ?? g.cardX;
          const dx = cx - semi.orbEdge;
          const c1x = semi.orbEdge + dx * 0.56;
          const c2x = cx - dx * 0.34;

          ctx.beginPath();
          ctx.moveTo(semi.orbEdge, semi.orbY);
          ctx.bezierCurveTo(c1x, semi.orbY, c2x, cy, cx, cy);
          ctx.strokeStyle = "rgba(226, 232, 240, 0.06)";
          ctx.lineWidth = 2.4;
          ctx.stroke();

          const orbGrad = ctx.createLinearGradient(semi.orbEdge, semi.orbY, cx, cy);
          orbGrad.addColorStop(0, "rgba(241, 245, 249, 0.42)");
          orbGrad.addColorStop(0.55, "rgba(226, 232, 240, 0.28)");
          orbGrad.addColorStop(1, "rgba(226, 232, 240, 0.38)");
          ctx.beginPath();
          ctx.moveTo(semi.orbEdge, semi.orbY);
          ctx.bezierCurveTo(c1x, semi.orbY, c2x, cy, cx, cy);
          ctx.strokeStyle = orbGrad;
          ctx.lineWidth = 1.05;
          ctx.stroke();

          if (motionOn) {
            const tt = (elapsed * (0.20 + i * 0.018) + i * 0.19) % 1;
            const inv = 1 - tt;
            const px =
              inv ** 3 * semi.orbEdge +
              3 * inv ** 2 * tt * c1x +
              3 * inv * tt ** 2 * c2x +
              tt ** 3 * cx;
            const py =
              inv ** 3 * semi.orbY +
              3 * inv ** 2 * tt * semi.orbY +
              3 * inv * tt ** 2 * cy +
              tt ** 3 * cy;
            ctx.beginPath();
            ctx.arc(px, py, 4.0, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(226, 232, 240, 0.14)";
            ctx.fill();
            ctx.beginPath();
            ctx.arc(px, py, 1.5, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(248, 250, 252, 0.72)";
            ctx.fill();
          }
        });

        // 2. All-5-active monochrome semicircular fan along invisible progressive-radius arcs
        p.criteria.forEach((c, i) => {
          const band = semi.bands[i];
          if (!band) return;
          const hubX = semi.hubXs[i] ?? g.hubX;
          const hubY = semi.cardYs[i] ?? semi.orbY;
          const laneItems = p.multiLaneItems?.[c.key] ?? [];
          const laneRefs = multiItemRefs.current[c.key] ?? [];

          // Subtle monochrome box-edge origin flare
          const laneFlare = ctx.createRadialGradient(hubX + 2, hubY, 1, hubX + 2, hubY, 20);
          laneFlare.addColorStop(0, "rgba(226, 232, 240, 0.24)");
          laneFlare.addColorStop(1, "rgba(4, 7, 8, 0)");
          ctx.fillStyle = laneFlare;
          ctx.beginPath();
          ctx.arc(hubX + 2, hubY, 20, 0, Math.PI * 2);
          ctx.fill();

          const nVisible = Math.max(0, Math.min(laneItems.length, band.maxVisiblePills));
          const bandH = band.bottom - band.top;
          const step = Math.max(LEAF_PILL_H + 6, Math.min(LEAF_PILL_H + 14, nVisible > 0 ? bandH / nVisible : bandH));
          const usedSpan = nVisible > 0 ? (nVisible - 1) * step + LEAF_PILL_H : 0;
          const headroom = Math.max(0, (bandH - usedSpan) / 2);
          const driftAmp = Math.min(4.8, headroom * 0.85);
          const driftY =
            motionOn && !hoverRef.current && driftAmp > 0.2
              ? Math.sin(elapsed * (0.38 + i * 0.05) + i * 1.15) * driftAmp
              : 0;

          const slots = computeLanePillSlots({
            band,
            count: laneItems.length,
            layout: semi,
            driftY,
          });

          // Hide overflow chips cleanly so zero labels ever overlap
          for (let j = slots.length; j < laneRefs.length; j++) {
            const overflowEl = laneRefs[j];
            if (overflowEl) {
              overflowEl.style.opacity = "0";
              overflowEl.style.pointerEvents = "none";
            }
          }

          if (slots.length === 0) {
            const midY = band.centerY;
            const midX = semicircularArcX(midY, semi, i);
            const dx = midX - hubX;
            ctx.beginPath();
            ctx.moveTo(hubX, hubY);
            ctx.bezierCurveTo(hubX + dx * 0.48, hubY, midX - dx * 0.36, midY, midX, midY);
            ctx.strokeStyle = "rgba(226, 232, 240, 0.16)";
            ctx.lineWidth = 0.85;
            ctx.stroke();
            return;
          }

          for (let j = 0; j < slots.length; j++) {
            const slot = slots[j];
            const el = laneRefs[j];
            const item = laneItems[j];
            const isSelected = item?.id === p.selectedId;

            if (el) {
              el.style.width = `${semi.pillW}px`;
              el.style.transform = `translate3d(${slot.pillX.toFixed(1)}px, ${slot.pillY.toFixed(1)}px, 0)`;
              el.style.opacity = "1";
              el.style.pointerEvents = "auto";
              el.style.zIndex = isSelected ? "4" : "2";
            }

            // Crisp off-white/ivory Bezier filament with gentle sweep for subtle screen-blend overlap
            const dx = slot.arcX - hubX;
            const sweepFactor = 0.46 + i * 0.025;
            const c1x = hubX + dx * sweepFactor;
            const c1y = hubY;
            const c2x = slot.arcX - dx * 0.34;
            const c2y = slot.arcY;

            if (isSelected) {
              ctx.beginPath();
              ctx.moveTo(hubX, hubY);
              ctx.bezierCurveTo(c1x, c1y, c2x, c2y, slot.arcX, slot.arcY);
              ctx.strokeStyle = "rgba(241, 245, 249, 0.18)";
              ctx.lineWidth = 2.8;
              ctx.stroke();
            }

            const filGrad = ctx.createLinearGradient(hubX, hubY, slot.arcX, slot.arcY);
            if (isSelected) {
              filGrad.addColorStop(0, "rgba(248, 250, 252, 0.72)");
              filGrad.addColorStop(1, "rgba(248, 250, 252, 0.90)");
            } else {
              filGrad.addColorStop(0, "rgba(226, 232, 240, 0.30)");
              filGrad.addColorStop(0.55, "rgba(226, 232, 240, 0.22)");
              filGrad.addColorStop(1, "rgba(241, 245, 249, 0.38)");
            }

            ctx.beginPath();
            ctx.moveTo(hubX, hubY);
            ctx.bezierCurveTo(c1x, c1y, c2x, c2y, slot.arcX, slot.arcY);
            ctx.strokeStyle = filGrad;
            ctx.lineWidth = isSelected ? 1.45 : 0.95;
            ctx.stroke();

            // Delicate horizontal tick from invisible arc anchor dot into row edge
            ctx.beginPath();
            ctx.moveTo(slot.arcX, slot.arcY);
            ctx.lineTo(slot.pillX, slot.arcY);
            ctx.strokeStyle = isSelected
              ? "rgba(248, 250, 252, 0.78)"
              : "rgba(226, 232, 240, 0.34)";
            ctx.lineWidth = isSelected ? 1.1 : 0.8;
            ctx.stroke();

            // Subtle traveling ivory spark along center/selected filament
            if ((j === Math.floor(slots.length / 2) || isSelected) && motionOn) {
              const tt = (elapsed * (0.19 + i * 0.02) + i * 0.16) % 1;
              const inv = 1 - tt;
              const px =
                inv ** 3 * hubX +
                3 * inv ** 2 * tt * c1x +
                3 * inv * tt ** 2 * c2x +
                tt ** 3 * slot.arcX;
              const py =
                inv ** 3 * hubY +
                3 * inv ** 2 * tt * c1y +
                3 * inv * tt ** 2 * c2y +
                tt ** 3 * slot.arcY;
              ctx.beginPath();
              ctx.arc(px, py, 3.6, 0, Math.PI * 2);
              ctx.fillStyle = "rgba(226, 232, 240, 0.14)";
              ctx.fill();
              ctx.beginPath();
              ctx.arc(px, py, 1.45, 0, Math.PI * 2);
              ctx.fillStyle = "rgba(248, 250, 252, 0.78)";
              ctx.fill();
            }

            // Crisp monochrome dot marker on the invisible progressive orbital arc
            ctx.beginPath();
            ctx.arc(slot.arcX, slot.arcY, isSelected ? 5.4 : 4.2, 0, Math.PI * 2);
            ctx.fillStyle = isSelected
              ? "rgba(248, 250, 252, 0.22)"
              : "rgba(226, 232, 240, 0.16)";
            ctx.fill();
            ctx.beginPath();
            ctx.arc(slot.arcX, slot.arcY, isSelected ? 2.9 : 2.0, 0, Math.PI * 2);
            ctx.fillStyle = isSelected ? "#F8FAFC" : "rgba(226, 232, 240, 0.86)";
            ctx.fill();
          }
        });
        ctx.restore();
        return;
      }

      const hubY = g.cardYs[Math.max(0, activeIdx)] ?? g.orbY;

      // Focused single-branch mode: model orb -> situation cards
      const isMonoFocused = Boolean(p.unifiedMonochrome);
      if (isMonoFocused) {
        const elapsed = (now - start) / 1000;
        ctx.save();
        for (let rIdx = 0; rIdx < 3; rIdx++) {
          const baseR = 104 + rIdx * 26;
          const pulse = motionOn ? Math.sin(elapsed * 0.5 - rIdx * 0.85) * 3.0 : 0;
          ctx.beginPath();
          ctx.arc(g.orbX, g.orbY, baseR + pulse, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(226, 232, 240, ${(0.08 - rIdx * 0.02).toFixed(3)})`;
          ctx.lineWidth = 0.75;
          ctx.stroke();
        }
        ctx.restore();
      }

      g.cardYs.forEach((cy, i) => {
        const isActive = i === activeIdx;
        const dx = g.cardX - orbEdge;
        ctx.beginPath();
        ctx.moveTo(orbEdge, g.orbY);
        ctx.bezierCurveTo(orbEdge + dx * 0.55, g.orbY, g.cardX - dx * 0.35, cy, g.cardX, cy);
        if (isActive) {
          ctx.strokeStyle = isMonoFocused
            ? "rgba(229, 220, 197, 0.16)"
            : "rgba(253, 230, 138, 0.2)";
          ctx.lineWidth = isMonoFocused ? 3.2 : 6;
          ctx.stroke();
          ctx.strokeStyle = isMonoFocused ? "rgba(229, 220, 197, 0.72)" : "#fde68a";
          ctx.lineWidth = isMonoFocused ? 1.25 : 1.9;
          ctx.stroke();
        } else {
          ctx.strokeStyle = isMonoFocused
            ? "rgba(226, 232, 240, 0.10)"
            : "rgba(148, 163, 184, 0.16)";
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
      });

      // Softly dimmed ambient filaments from the 4 non-selected boxes in unified monochrome focus mode
      if (isMonoFocused) {
        ctx.save();
        ctx.globalCompositeOperation = "screen";
        g.cardYs.forEach((cy, i) => {
          if (i === activeIdx) return;
          for (let k = 0; k < 3; k++) {
            const t = -0.78 + k * 0.78;
            const pos = slotPosition(t, g, true);
            const dx = pos.x - g.hubX;
            ctx.beginPath();
            ctx.moveTo(g.hubX, cy);
            ctx.bezierCurveTo(g.hubX + dx * 0.48, cy, g.hubX + dx * 0.38, pos.y, pos.x, pos.y);
            ctx.strokeStyle = "rgba(226, 232, 240, 0.09)";
            ctx.lineWidth = 0.75;
            ctx.stroke();
          }
        });
        ctx.restore();
      }

      // Cached luminous origin flare on the active card's right edge
      const fx = g.hubX + 6;
      if (Math.abs(fx - cachedFlareX) > 0.5 || Math.abs(hubY - cachedFlareY) > 0.5 || !cachedFlareGrad) {
        cachedFlareX = fx;
        cachedFlareY = hubY;
        cachedFlareGrad = ctx.createRadialGradient(fx, hubY, 1, fx, hubY, 56);
        cachedFlareGrad.addColorStop(
          0,
          isMonoFocused ? "rgba(229, 220, 197, 0.48)" : "rgba(255, 250, 224, 0.88)"
        );
        cachedFlareGrad.addColorStop(
          0.28,
          isMonoFocused ? "rgba(226, 232, 240, 0.16)" : "rgba(253, 230, 138, 0.34)"
        );
        cachedFlareGrad.addColorStop(1, "rgba(4, 7, 8, 0)");
      }
      ctx.fillStyle = cachedFlareGrad;
      ctx.beginPath();
      ctx.arc(fx, hubY, 56, 0, Math.PI * 2);
      ctx.fill();

      // Cached shared linear gradient for all non-selected dataset lines
      const endX = g.arcBaseX + (isExpanded ? g.bulge * 0.65 : g.bulge);
      if (
        Math.abs(g.hubX - cachedDefX0) > 0.5 ||
        Math.abs(endX - cachedDefX1) > 0.5 ||
        Math.abs(hubY - cachedDefY) > 0.5 ||
        !cachedDefaultGrad
      ) {
        cachedDefX0 = g.hubX;
        cachedDefX1 = endX;
        cachedDefY = hubY;
        cachedDefaultGrad = ctx.createLinearGradient(g.hubX, hubY, endX, hubY);
        if (isMonoFocused) {
          cachedDefaultGrad.addColorStop(0, "rgba(229, 220, 197, 0.56)");
          cachedDefaultGrad.addColorStop(0.5, "rgba(226, 232, 240, 0.44)");
          cachedDefaultGrad.addColorStop(1, "rgba(241, 245, 249, 0.62)");
        } else {
          cachedDefaultGrad.addColorStop(0, "rgba(254, 243, 199, 0.54)");
          cachedDefaultGrad.addColorStop(0.5, "rgba(186, 230, 253, 0.34)");
          cachedDefaultGrad.addColorStop(1, "rgba(226, 232, 240, 0.44)");
        }
      }
      const defaultLineGrad = cachedDefaultGrad;

      // Fine sweeping dataset arc lines — continuous smooth wrap for all buckets with n >= 4
      const cappedStatic = !rolling && !isExpanded && n > fitCount;
      for (let i = 0; i < n; i++) {
        const el = itemRefs.current[i];
        let t: number;
        if (rolling) {
          const phase = (((i - scrollRef.current) % n) + n) % n;
          if (n > fitCount) {
            const half = (fitCount - 1) / 2;
            t = (phase - half) / half;
          } else {
            t = ((phase + 0.5) / n) * 2.0 - 1.0;
          }
        } else {
          // Paused focused lanes in unified mode show a capped, evenly spaced window (zero overlap)
          const shownN = cappedStatic ? fitCount : n;
          t = shownN === 1 ? 0 : -0.92 + (1.84 * Math.min(i, shownN - 1)) / (shownN - 1);
        }

        const isStatic = !rolling;
        const beyondCap = cappedStatic && i >= fitCount;
        const visible = !beyondCap && (isStatic || Math.abs(t) <= 1.0);
        const pos = slotPosition(Math.max(-1, Math.min(1, t)), g, isStatic);
        const op = visible ? pos.opacity : 0;
        const isSelected = activeItems[i]?.id === p.selectedId;
        const isHidden = beyondCap || (!isStatic && op <= 0.02);

        if (el) {
          if (isHidden) {
            if (!prevHiddenRef.current[i]) {
              prevHiddenRef.current[i] = true;
              el.style.opacity = "0";
              el.style.pointerEvents = "none";
            }
          } else {
            prevHiddenRef.current[i] = false;
            el.style.transform = `translate3d(${(pos.x + 10).toFixed(1)}px, ${(pos.y - 13).toFixed(1)}px, 0)`;
            el.style.opacity = op.toFixed(3);
            el.style.pointerEvents = op > 0.2 ? "auto" : "none";
            el.style.zIndex = isSelected ? "3" : "2";
          }
        }
        if (isHidden) continue;

        const dx = pos.x - g.hubX;
        if (isSelected) {
          const selGrad = ctx.createLinearGradient(g.hubX, hubY, pos.x, pos.y);
          selGrad.addColorStop(0, isMonoFocused ? "rgba(229, 220, 197, 0.72)" : "rgba(254, 243, 199, 0.95)");
          selGrad.addColorStop(1, isMonoFocused ? "rgba(248, 250, 252, 0.92)" : p.streamColor);
          ctx.strokeStyle = selGrad;
          ctx.lineWidth = isMonoFocused ? 1.5 : 1.75;
          ctx.globalAlpha = Math.max(op, 0.75);
        } else {
          ctx.strokeStyle = defaultLineGrad;
          ctx.lineWidth = isMonoFocused ? 0.9 : 0.8;
          ctx.globalAlpha = isMonoFocused ? 0.45 + 0.3 * op : 0.16 + 0.62 * op;
        }
        ctx.beginPath();
        ctx.moveTo(g.hubX, hubY);
        ctx.bezierCurveTo(g.hubX + dx * 0.48, hubY, g.hubX + dx * 0.38, pos.y, pos.x, pos.y);
        ctx.stroke();
        ctx.globalAlpha = 1;

        // Traveling highlight dot along selected line
        if (isSelected && motionOn) {
          const tt = (((now - start) / 1000) * 0.5) % 1;
          const inv = 1 - tt;
          const c1x = g.hubX + dx * 0.48;
          const c2x = g.hubX + dx * 0.38;
          const px =
            inv ** 3 * g.hubX + 3 * inv ** 2 * tt * c1x + 3 * inv * tt ** 2 * c2x + tt ** 3 * pos.x;
          const py =
            inv ** 3 * hubY + 3 * inv ** 2 * tt * hubY + 3 * inv * tt ** 2 * pos.y + tt ** 3 * pos.y;
          ctx.beginPath();
          ctx.arc(px, py, isMonoFocused ? 2.1 : 2.6, 0, Math.PI * 2);
          ctx.fillStyle = "#fef3c7";
          ctx.fill();
        }

        // Endpoint node dot
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, isSelected ? 3.2 : 2.2, 0, Math.PI * 2);
        ctx.fillStyle = isSelected
          ? isMonoFocused
            ? "#F8FAFC"
            : p.streamColor
          : `rgba(229, 220, 197, ${(op * 0.86).toFixed(3)})`;
        ctx.fill();
      }
    };

    rafId = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(rafId);
      if (shrinkTimer !== null) window.clearTimeout(shrinkTimer);
    };
  }, []);

  const initG = useMemo(
    () => geometry(INITIAL_WIDTH, MIN_HEIGHT, props.criteria.length),
    [props.criteria.length]
  );

  const handleRowHover = (hovered: boolean) => {
    hoverRef.current = hovered;
  };

  return (
    <div
      ref={containerRef}
      className={`relative h-full min-h-[640px] w-full flex-1 select-none [contain:layout_paint] ${
        effectiveExpand ? "overflow-x-hidden overflow-y-auto" : "overflow-hidden"
      } ${dragging ? "cursor-grabbing" : "cursor-grab"}`}
      onPointerDown={(e) => {
        if ((e.target as HTMLElement).closest("button")) return;
        const rect = e.currentTarget.getBoundingClientRect();
        const localX = e.clientX - rect.left;
        const canScrub =
          !expandAllRef.current &&
          localX >= rect.width * 0.56 &&
          (Boolean(propsRef.current.unifiedMonochrome) || propsRef.current.items.length >= 4);
        draggingRef.current = {
          active: true,
          mode: canScrub ? "scrub" : "pan",
          startX: e.clientX,
          startY: e.clientY,
          lastY: e.clientY,
          lastT: performance.now(),
          origX: targetPanRef.current.x,
          origY: targetPanRef.current.y,
        };
        if (canScrub) {
          velocityScrollRef.current = 0;
          velocityUnifiedRef.current = 0;
        }
        setDragging(true);
        (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        // Self-heal a stuck hover lock: rows hidden mid-roll never fire mouseleave
        if (hoverRef.current && !(e.target as HTMLElement).closest("button")) {
          hoverRef.current = false;
        }
        if (!draggingRef.current.active) return;
        if (draggingRef.current.mode === "scrub") {
          const nowT = performance.now();
          const dy = e.clientY - draggingRef.current.lastY;
          const dtMove = Math.max(0.004, (nowT - draggingRef.current.lastT) / 1000);
          draggingRef.current.lastY = e.clientY;
          draggingRef.current.lastT = nowT;
          const step = -dy * 0.028;
          const p = propsRef.current;
          if (p.activeKey === null && p.multiLaneItems && p.unifiedMonochrome) {
            targetUnifiedPhaseRef.current += step;
            velocityUnifiedRef.current = Math.max(-18, Math.min(18, step / dtMove));
          } else if (p.items.length >= 4) {
            targetScrollRef.current += step;
            velocityScrollRef.current = Math.max(-18, Math.min(18, step / dtMove));
          }
          return;
        }
        const dx = e.clientX - draggingRef.current.startX;
        const dy = e.clientY - draggingRef.current.startY;
        targetPanRef.current = clampPan(
          { x: draggingRef.current.origX + dx, y: draggingRef.current.origY + dy },
          widthRef.current,
          viewHeightRef.current,
          targetZoomRef.current
        );
      }}
      onPointerUp={(e) => {
        if (!draggingRef.current.active) return;
        draggingRef.current.active = false;
        setDragging(false);
        try {
          (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
        } catch {
          // ignore if not captured
        }
      }}
      onPointerLeave={() => {
        if (hoverRef.current) {
          hoverRef.current = false;
        }
      }}
      onPointerCancel={() => {
        draggingRef.current.active = false;
        setDragging(false);
      }}
    >
      {/* Inset architectural grid backdrop behind the orb topology */}
      <div
        aria-hidden="true"
        className="orb-grid-backdrop pointer-events-none absolute inset-3 z-0 rounded-xl border border-[#24383D]/55"
      />

      {/* Smoothly Scaled Stage */}
      <div
        ref={stageRef}
        className="relative z-[1] w-full origin-center will-change-transform"
        style={{ height: stageHeight ?? "100%" }}
      >
        <canvas
          ref={canvasRef}
          aria-hidden="true"
          className="pointer-events-none absolute left-0 top-0"
        />

        {/* Enlarged Left Core Orb (positioned via GPU translate3d in rAF) */}
        <div
          ref={orbWrapRef}
          className="absolute left-0 top-0 flex items-center justify-center will-change-transform"
          style={{
            width: ORB_SIZE,
            height: ORB_SIZE,
            transform: `translate3d(${(initG.orbX - ORB_HALF).toFixed(1)}px, ${(initG.orbY - ORB_HALF).toFixed(1)}px, 0)`,
          }}
        >
          <ParticleSphereCore
            activeAction={props.coreAction}
            confidence={props.coreConfidence}
            label={props.coreLabel}
            sublabel={props.coreSub}
            audioLevelRef={props.audioLevelRef}
            audioDataRef={props.audioDataRef}
            isListening={props.isListening}
            agentPhase={props.agentPhase}
            forceReducedMotion={props.forceReducedMotion}
            onOrbClick={props.onOrbClick}
          />
        </div>

        {/* Enlarged Stacked Criteria Cards (memoized, blur-free dark glass for 60fps canvas) */}
        {props.criteria.map((c, i) => {
          const laneItemsLen = (props.multiLaneItems?.[c.key] ?? []).length;
          const perLaneShown = Math.min(5, laneItemsLen);
          const shownCount = isMultiOverview ? perLaneShown : Math.min(props.items.length, 15);
          const totalCount = props.multiLaneTotals?.[c.key] ?? laneItemsLen;
          const overflowCount = Math.max(0, totalCount - shownCount);
          return (
            <CriteriaCardButton
              key={c.key}
              criterion={c}
              isActive={props.activeKey !== null && c.key === props.activeKey}
              isOverviewAllActive={isMultiOverview}
              isDimmed={props.activeKey !== null && c.key !== props.activeKey}
              unifiedMonochrome={props.unifiedMonochrome}
              accentColor={props.laneColors?.[c.key]}
              overflowCount={overflowCount}
              initX={initG.cardX}
              initY={initG.cardYs[i] ?? initG.orbY}
              onCriterion={props.onCriterion}
              setRef={(el) => {
                cardRefs.current[i] = el;
              }}
            />
          );
        })}

        {/* Simultaneous Unified Semicircle Unboxed Intent Rows */}
        {isMultiOverview && props.multiLaneItems && (
          <div className="pointer-events-none absolute inset-0">
            {props.criteria.map((c) => {
              const laneItems = props.multiLaneItems?.[c.key] ?? [];
              const accent = props.laneColors?.[c.key] ?? "#E5DCC5";
              return laneItems.map((item, j) => (
                <MultiLaneLeafChip
                  key={`${c.key}:${item.id}`}
                  laneKey={c.key}
                  item={item}
                  accent={accent}
                  isSelected={item.id === props.selectedId}
                  onSelectLaneItem={props.onSelectLaneItem}
                  onHoverChange={handleRowHover}
                  setRef={(el) => {
                    if (!multiItemRefs.current[c.key]) multiItemRefs.current[c.key] = [];
                    multiItemRefs.current[c.key][j] = el;
                  }}
                />
              ));
            })}
          </div>
        )}

        {/* Widened Fanning Dataset Stream — memoized rows, hard-capped in unified mode */}
        {!isMultiOverview && (
          <div className="pointer-events-none absolute inset-0">
            {visibleFocusedItems.map((item, i) => (
              <StreamItemRow
                key={item.id}
                item={item}
                isSelected={item.id === props.selectedId}
                unifiedMonochrome={props.unifiedMonochrome}
                onSelect={props.onSelect}
                onHoverChange={handleRowHover}
                setRef={(el) => {
                  itemRefs.current[i] = el;
                }}
              />
            ))}
          </div>
        )}

        {!isMultiOverview && props.items.length === 0 && (
          <div
            ref={emptyRef}
            className="absolute left-0 top-0 rounded-xl border border-dashed border-[#2A4046] bg-[#081114]/94 px-3.5 py-2 text-[11px] text-slate-400"
            style={{
              transform: `translate3d(${initG.arcBaseX.toFixed(1)}px, ${(initG.orbY - 18).toFixed(1)}px, 0)`,
            }}
          >
            {props.emptyText}
          </div>
        )}
      </div>

      {/* Floating Smooth Zoom, Center Reset & Show-All Strings Toolbar */}
      <div className="pointer-events-none sticky bottom-3 z-[5] -mt-11 flex w-full justify-center pb-1">
        <div className="pointer-events-auto flex items-center gap-1 rounded-xl border border-[#24383D] bg-[#081215]/92 p-1 shadow-[0_8px_24px_rgba(0,0,0,0.45)] backdrop-blur-md">
          <button
            type="button"
            onClick={() => adjustZoom(-0.1)}
            aria-label="Zoom out diagram"
            className="rounded-lg px-2 py-0.5 font-mono text-xs text-slate-300 transition hover:bg-[#14262B] hover:text-[#EFE3B8]"
          >
            −
          </button>
          <button
            type="button"
            onClick={resetView}
            title="Reset zoom and center position"
            className="min-w-[48px] rounded-lg px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-slate-300 transition hover:bg-[#14262B] hover:text-[#EFE3B8]"
          >
            {zoomPct}%
          </button>
          <button
            type="button"
            onClick={() => adjustZoom(0.1)}
            aria-label="Zoom in diagram"
            className="rounded-lg px-2 py-0.5 font-mono text-xs text-slate-300 transition hover:bg-[#14262B] hover:text-[#EFE3B8]"
          >
            +
          </button>
          {canExpand && (
            <>
              <span className="mx-0.5 h-3.5 w-px bg-[#24383D]" />
              <button
                type="button"
                onClick={() => setExpandAll((v) => !v)}
                aria-pressed={effectiveExpand}
                className={`rounded-lg px-2 py-0.5 font-mono text-[10px] transition ${
                  effectiveExpand
                    ? "bg-[#EFE3B8]/15 text-[#FEF9E7] ring-1 ring-inset ring-[#EFE3B8]/40"
                    : "text-slate-300 hover:bg-[#14262B] hover:text-[#EFE3B8]"
                }`}
              >
                {effectiveExpand ? "Compact Arc" : `Show All (${props.items.length})`}
              </button>
            </>
          )}
          {props.unifiedMonochrome && !isMultiOverview && (
            <>
              <span className="mx-0.5 h-3.5 w-px bg-[#24383D]" />
              <button
                type="button"
                onClick={fitToLane}
                title="Recenter and frame the focused lane inside the viewport"
                className="rounded-lg px-2 py-0.5 font-mono text-[10px] text-slate-300 transition hover:bg-[#14262B] hover:text-[#E5DCC5]"
              >
                Fit Lane
              </button>
            </>
          )}
          {(isMultiOverview || props.onResetOverview) && (
            <>
              <span className="mx-0.5 h-3.5 w-px bg-[#24383D]" />
              {isMultiOverview ? (
                <span className="px-2 py-0.5 font-mono text-[10px] text-slate-200/90">
                  Show All: 5 Lanes
                </span>
              ) : (
                <button
                  type="button"
                  onClick={props.onResetOverview}
                  title="Return to All 5 Active Overview (Esc)"
                  className="rounded-lg px-2 py-0.5 font-mono text-[10px] text-slate-200 transition hover:bg-[#14262B] hover:text-[#EFE3B8]"
                >
                  Show All: 5 Lanes
                </button>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
});
