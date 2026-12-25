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
  activeKey: string;
  onCriterion: (key: string) => void;
  items: StreamItem[];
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

function geometry(width: number, height: number, criteriaCount: number) {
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
  const arcRy = Math.max(250, height * 0.455);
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
  initX,
  initY,
  onCriterion,
  setRef,
}: {
  criterion: StreamCriterion;
  isActive: boolean;
  initX: number;
  initY: number;
  onCriterion: (key: string) => void;
  setRef: (el: HTMLButtonElement | null) => void;
}) {
  return (
    <button
      ref={setRef}
      type="button"
      onClick={() => onCriterion(criterion.key)}
      className={`absolute left-0 top-0 z-[2] flex flex-col justify-center rounded-xl border px-4 text-left transition-colors duration-150 ${
        isActive
          ? "border-amber-200/75 bg-gradient-to-r from-[#121B28]/96 via-[#172131]/95 to-[#27241B]/92 shadow-[0_0_24px_rgba(253,230,138,0.2)]"
          : "border-slate-700/55 bg-gradient-to-b from-[#0C1722]/96 to-[#070D14]/98 hover:border-slate-500/70"
      }`}
      style={{
        width: CARD_W,
        height: CARD_H,
        transform: `translate3d(${initX.toFixed(1)}px, ${(initY - CARD_H / 2).toFixed(1)}px, 0)`,
      }}
    >
      <span className="font-mono text-xl font-semibold leading-none tabular-nums text-slate-50">
        {criterion.value}
      </span>
      <span className="mt-1 truncate text-[11px] tracking-wide text-slate-400">
        {criterion.label}
      </span>
    </button>
  );
});

const StreamItemRow = memo(function StreamItemRow({
  item,
  isSelected,
  onSelect,
  onHoverChange,
  setRef,
}: {
  item: StreamItem;
  isSelected: boolean;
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
      className={`absolute left-0 top-0 rounded-lg px-2 py-0.5 text-left transition-colors duration-100 will-change-transform ${
        isSelected
          ? "bg-slate-800/72 ring-1 ring-inset ring-amber-200/45"
          : "hover:bg-slate-900/75"
      }`}
      style={{ width: ITEM_W, opacity: 0 }}
    >
      <p className="truncate font-sans text-[11px] font-medium leading-tight text-slate-100">
        {item.title}
      </p>
      <div className="mt-0.5 flex items-center gap-1.5">
        <span className="font-mono text-[9px] tabular-nums text-slate-400">{item.metric}</span>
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
  const prevHiddenRef = useRef<boolean[]>([]);
  const propsRef = useRef(props);
  propsRef.current = props;

  const widthRef = useRef(INITIAL_WIDTH);
  const viewHeightRef = useRef(MIN_HEIGHT);
  const canvasHeightRef = useRef(MIN_HEIGHT);
  const layoutDirtyRef = useRef(true);
  const lastCriteriaCountRef = useRef(props.criteria.length);
  const inViewRef = useRef(true);

  const [expandAll, setExpandAll] = useState(false);
  const expandAllRef = useRef(false);
  expandAllRef.current = expandAll;
  const [maxFit, setMaxFit] = useState(22);
  const maxFitRef = useRef(22);

  const scrollRef = useRef(0);
  const hoverRef = useRef(false);
  const scrollPauseUntilRef = useRef(0);
  const targetZoomRef = useRef(1);
  const currentZoomRef = useRef(1);
  const targetPanRef = useRef({ x: 0, y: 0 });
  const currentPanRef = useRef({ x: 0, y: 0 });
  const draggingRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    origX: number;
    origY: number;
  }>({
    active: false,
    startX: 0,
    startY: 0,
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

  const canExpand = props.items.length > maxFit;
  const effectiveExpand = expandAll && canExpand;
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
        const nextFit = Math.max(22, Math.floor((h - 64) / 26));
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

  // Reset hover lock whenever active bucket or item list changes so roll never sticks paused
  useEffect(() => {
    hoverRef.current = false;
  }, [props.activeKey, props.items.length]);

  // Native non-passive wheel listener so preventDefault works reliably in Chrome/Edge
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        const next = Math.max(0.65, Math.min(1.4, targetZoomRef.current + (e.deltaY < 0 ? 0.08 : -0.08)));
        targetZoomRef.current = Number(next.toFixed(2));
        setZoomPct(Math.round(targetZoomRef.current * 100));
      } else if (!expandAllRef.current && propsRef.current.items.length >= 4) {
        e.preventDefault();
        scrollRef.current += e.deltaY * 0.012;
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
      const n = p.items.length;
      const fitCount = maxFitRef.current;
      const isExpanded = expandAllRef.current && n > fitCount;
      const h = isExpanded ? Math.max(viewH, n * ROW_H + 88) : viewH;
      if (h !== canvasHeightRef.current) {
        canvasHeightRef.current = h;
        layoutDirtyRef.current = true;
      }

      const g = geometry(w, h, p.criteria.length);
      const rolling = !isExpanded && n >= 4;
      const motionOn = !reduced?.matches;

      // Position orb, cards, and empty badge directly via GPU translate3d on resize
      if (layoutDirtyRef.current || lastCriteriaCountRef.current !== p.criteria.length) {
        layoutDirtyRef.current = false;
        lastCriteriaCountRef.current = p.criteria.length;

        if (orbWrapRef.current) {
          orbWrapRef.current.style.transform = `translate3d(${(g.orbX - ORB_HALF).toFixed(1)}px, ${(g.orbY - ORB_HALF).toFixed(1)}px, 0)`;
        }
        for (let i = 0; i < p.criteria.length; i++) {
          const cardEl = cardRefs.current[i];
          if (cardEl) {
            const cy = g.cardYs[i] ?? g.orbY;
            cardEl.style.transform = `translate3d(${g.cardX.toFixed(1)}px, ${(cy - CARD_H / 2).toFixed(1)}px, 0)`;
          }
        }
        if (emptyRef.current) {
          emptyRef.current.style.transform = `translate3d(${g.arcBaseX.toFixed(1)}px, ${(g.orbY - 18).toFixed(1)}px, 0)`;
        }
      }

      if (rolling && motionOn && !hoverRef.current && now >= scrollPauseUntilRef.current) {
        scrollRef.current += dt * ROLL_SPEED;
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

      const activeIdx = Math.max(
        0,
        p.criteria.findIndex((c) => c.key === p.activeKey)
      );
      const hubY = g.cardYs[activeIdx] ?? g.orbY;
      // Anchored right at the enlarged close-hugging orbital ring (~82px from orb center)
      const orbEdge = g.orbX + 82;

      // Model orb -> situation cards (fast double-stroke glow, zero Skia shadowBlur cost)
      g.cardYs.forEach((cy, i) => {
        const isActive = i === activeIdx;
        const dx = g.cardX - orbEdge;
        ctx.beginPath();
        ctx.moveTo(orbEdge, g.orbY);
        ctx.bezierCurveTo(orbEdge + dx * 0.55, g.orbY, g.cardX - dx * 0.35, cy, g.cardX, cy);
        if (isActive) {
          ctx.strokeStyle = "rgba(253, 230, 138, 0.2)";
          ctx.lineWidth = 6;
          ctx.stroke();
          ctx.strokeStyle = "#fde68a";
          ctx.lineWidth = 1.9;
          ctx.stroke();
        } else {
          ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
          ctx.lineWidth = 0.9;
          ctx.stroke();
        }
      });

      // Cached luminous origin flare on the active card's right edge
      const fx = g.hubX + 6;
      if (Math.abs(fx - cachedFlareX) > 0.5 || Math.abs(hubY - cachedFlareY) > 0.5 || !cachedFlareGrad) {
        cachedFlareX = fx;
        cachedFlareY = hubY;
        cachedFlareGrad = ctx.createRadialGradient(fx, hubY, 1, fx, hubY, 62);
        cachedFlareGrad.addColorStop(0, "rgba(255, 250, 224, 0.88)");
        cachedFlareGrad.addColorStop(0.28, "rgba(253, 230, 138, 0.34)");
        cachedFlareGrad.addColorStop(1, "rgba(4, 7, 8, 0)");
      }
      ctx.fillStyle = cachedFlareGrad;
      ctx.beginPath();
      ctx.arc(fx, hubY, 62, 0, Math.PI * 2);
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
        cachedDefaultGrad.addColorStop(0, "rgba(254, 243, 199, 0.54)");
        cachedDefaultGrad.addColorStop(0.5, "rgba(186, 230, 253, 0.34)");
        cachedDefaultGrad.addColorStop(1, "rgba(226, 232, 240, 0.44)");
      }
      const defaultLineGrad = cachedDefaultGrad;

      // Fine sweeping dataset arc lines — continuous smooth wrap for all buckets with n >= 4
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
          t = n === 1 ? 0 : -0.92 + (1.84 * i) / (n - 1);
        }

        const isStatic = !rolling;
        const visible = isStatic || Math.abs(t) <= 1.0;
        const pos = slotPosition(Math.max(-1, Math.min(1, t)), g, isStatic);
        const op = visible ? pos.opacity : 0;
        const isSelected = p.items[i]?.id === p.selectedId;
        const isHidden = !isStatic && op <= 0.02;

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
          selGrad.addColorStop(0, "rgba(254, 243, 199, 0.95)");
          selGrad.addColorStop(1, p.streamColor);
          ctx.strokeStyle = selGrad;
          ctx.lineWidth = 1.75;
          ctx.globalAlpha = Math.max(op, 0.78);
        } else {
          ctx.strokeStyle = defaultLineGrad;
          ctx.lineWidth = 0.8;
          ctx.globalAlpha = 0.16 + 0.62 * op;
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
          ctx.arc(px, py, 2.6, 0, Math.PI * 2);
          ctx.fillStyle = "#fef3c7";
          ctx.fill();
        }

        // Endpoint node dot
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, isSelected ? 3.6 : 2.3, 0, Math.PI * 2);
        ctx.fillStyle = isSelected ? p.streamColor : `rgba(254, 243, 199, ${(op * 0.88).toFixed(3)})`;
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
        draggingRef.current = {
          active: true,
          startX: e.clientX,
          startY: e.clientY,
          origX: targetPanRef.current.x,
          origY: targetPanRef.current.y,
        };
        setDragging(true);
        (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (!draggingRef.current.active) return;
        const dx = e.clientX - draggingRef.current.startX;
        const dy = e.clientY - draggingRef.current.startY;
        targetPanRef.current = {
          x: Math.max(-280, Math.min(280, draggingRef.current.origX + dx)),
          y: Math.max(-220, Math.min(220, draggingRef.current.origY + dy)),
        };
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
        {props.criteria.map((c, i) => (
          <CriteriaCardButton
            key={c.key}
            criterion={c}
            isActive={c.key === props.activeKey}
            initX={initG.cardX}
            initY={initG.cardYs[i] ?? initG.orbY}
            onCriterion={props.onCriterion}
            setRef={(el) => {
              cardRefs.current[i] = el;
            }}
          />
        ))}

        {/* Widened Fanning Dataset Stream — memoized rows, full intent names */}
        <div className="pointer-events-none absolute inset-0">
          {props.items.map((item, i) => (
            <StreamItemRow
              key={item.id}
              item={item}
              isSelected={item.id === props.selectedId}
              onSelect={props.onSelect}
              onHoverChange={handleRowHover}
              setRef={(el) => {
                itemRefs.current[i] = el;
              }}
            />
          ))}
        </div>

        {props.items.length === 0 && (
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
        </div>
      </div>
    </div>
  );
});
