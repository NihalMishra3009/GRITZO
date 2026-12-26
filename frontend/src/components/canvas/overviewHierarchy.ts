import type { StreamItem } from "./ModelStreamCanvas";

export const OVERVIEW_LANE_ORDER = ["all", "pending", "high", "oos", "intents"] as const;
export type OverviewLaneKey = (typeof OVERVIEW_LANE_ORDER)[number];

export const OVERVIEW_LANE_COLORS: Record<OverviewLaneKey, string> = {
  all: "#E5DCC5", // warm champagne-ivory
  pending: "#E2E8F0", // crisp off-white
  high: "#DCE3EB", // soft cool ivory
  oos: "#E5E0D0", // pale parchment
  intents: "#D8E0E8", // muted mist
};

export const COMPACT_LEAF_W = 236;
export const LEAF_PILL_H = 26;
export const LEAF_MIN_GAP = 6;
export const LANE_BAND_GAP = 12;
export const UNIFIED_ROW_H = 28;
export const UNIFIED_MIN_GAP = 6;
export const UNIFIED_GROUP_GAP = 6;
export const MAX_OVERVIEW_NODES = 20;
export const MAX_FOCUSED_NODES = 28;

export interface UnifiedArcSlot {
  slotIndex: number;
  laneIndex: number;
  arcX: number;
  arcY: number;
  labelX: number;
  labelY: number;
}

export interface UnifiedArcLayout {
  orbX: number;
  orbY: number;
  orbEdge: number;
  cardXs: number[];
  cardYs: number[];
  hubXs: number[];
  arcLeftX: number;
  arcBulge: number;
  arcTopY: number;
  arcBotY: number;
  arcHalfH: number;
  labelW: number;
  slotPitch: number;
  perLaneCount: number;
  slots: UnifiedArcSlot[];
}

export interface LaneBand {
  laneIndex: number;
  top: number;
  bottom: number;
  centerY: number;
  maxVisiblePills: number;
}

export interface SemicircularLayout {
  orbX: number;
  orbY: number;
  orbEdge: number;
  cardXs: number[];
  cardYs: number[];
  hubXs: number[];
  bands: LaneBand[];
  arcLeftX: number;
  arcBaseXs: number[];
  arcBulges: number[];
  arcBulge: number;
  arcTopY: number;
  arcBotY: number;
  arcHalfH: number;
  pillW: number;
}

export interface PillSlot {
  arcX: number;
  arcY: number;
  pillX: number;
  pillY: number;
}

/**
 * Deduplicate stream items by intent title so the simultaneous 5-lane overview
 * never shows repetitive labels. Falls back to unique IDs if needed.
 */
export function dedupeStreamItems(
  items: ReadonlyArray<StreamItem>,
  maxItems = 5
): StreamItem[] {
  const seenTitles = new Set<string>();
  const seenIds = new Set<string>();
  const primary: StreamItem[] = [];
  const fallback: StreamItem[] = [];

  for (const item of items) {
    if (seenIds.has(item.id)) continue;
    seenIds.add(item.id);
    const key = item.title.trim().toLowerCase();
    if (!seenTitles.has(key)) {
      seenTitles.add(key);
      primary.push(item);
      if (primary.length >= maxItems) return primary;
    } else {
      fallback.push(item);
    }
  }

  for (const item of fallback) {
    if (primary.length >= maxItems) break;
    primary.push(item);
  }
  return primary;
}

/**
 * Compute a cascading 5-lane spectrum hierarchy radiating from the left orb
 * through five vertically stacked center-left category boxes onto five invisible,
 * progressively outward concentric orbital arcs. Every lane owns a strictly
 * disjoint vertical band so zero labels ever collide or clip.
 */
export function computeSemicircularLayout({
  width,
  height,
  laneCount,
  orbRadius = 136,
  cardW = 192,
}: {
  width: number;
  height: number;
  laneCount: number;
  orbRadius?: number;
  cardW?: number;
}): SemicircularLayout {
  const n = Math.max(1, laneCount);
  const topPad = 24;
  const botPad = 60; // keeps clear of the bottom floating zoom bar
  const usableH = Math.max(360, height - topPad - botPad);

  const bandGap = n > 1 ? LANE_BAND_GAP : 0;
  const bandH = (usableH - bandGap * (n - 1)) / n;

  const orbY = topPad + usableH / 2;
  const arcTopY = topPad + LEAF_PILL_H * 0.5;
  const arcBotY = topPad + usableH - LEAF_PILL_H * 0.5;
  const arcHalfH = Math.max(140, (arcBotY - arcTopY) / 2);

  // Horizontal layout adapts cleanly across 1024px–1920px viewports
  const pillW = Math.min(248, Math.max(188, Math.round(width * 0.215)));
  const outerPad = 18;
  const rightSafe = width - pillW - outerPad;

  const orbX = Math.max(orbRadius - 4, Math.min(width * 0.125, orbRadius + 36));
  const orbEdge = orbX + 82; // matches close-hugging orbital ring

  const gapOrbToCard = Math.max(
    26,
    Math.min(78, (rightSafe - orbX - orbRadius - cardW) * 0.14)
  );
  const baseCardX = orbX + orbRadius + gapOrbToCard;
  const hubX = baseCardX + cardW;

  const cardXs: number[] = [];
  const cardYs: number[] = [];
  const hubXs: number[] = [];
  const bands: LaneBand[] = [];

  for (let i = 0; i < n; i++) {
    const top = topPad + i * (bandH + bandGap);
    const bottom = top + bandH;
    const centerY = (top + bottom) / 2;
    const maxVisiblePills = Math.max(
      1,
      Math.min(4, Math.floor((bandH + LEAF_MIN_GAP) / (LEAF_PILL_H + LEAF_MIN_GAP)))
    );

    cardXs.push(baseCardX);
    cardYs.push(centerY);
    hubXs.push(hubX);
    bands.push({ laneIndex: i, top, bottom, centerY, maxVisiblePills });
  }

  // 5 progressively outward invisible concentric sweeping arcs (increasing baseX AND radius/bulge)
  const minArcStart = hubX + Math.max(46, (rightSafe - hubX) * 0.14);
  const maxOuterX = Math.max(minArcStart + 36, rightSafe - 12);
  const totalSpan = Math.max(36, maxOuterX - minArcStart);
  const tierSpan = totalSpan * 0.65;
  const maxBulge = Math.min(96, totalSpan * 0.35);
  const minBulge = maxBulge * 0.55;

  const arcBaseXs: number[] = [];
  const arcBulges: number[] = [];
  for (let i = 0; i < n; i++) {
    const tierFrac = n <= 1 ? 0 : i / (n - 1);
    arcBaseXs.push(minArcStart + tierFrac * tierSpan);
    arcBulges.push(minBulge + tierFrac * (maxBulge - minBulge));
  }

  return {
    orbX,
    orbY,
    orbEdge,
    cardXs,
    cardYs,
    hubXs,
    bands,
    arcLeftX: minArcStart,
    arcBaseXs,
    arcBulges,
    arcBulge: maxBulge,
    arcTopY,
    arcBotY,
    arcHalfH,
    pillW,
  };
}

/**
 * Compute X coordinate on lane `laneIndex`'s invisible concentric sweeping arc for a given Y.
 */
export function semicircularArcX(
  y: number,
  layout: Pick<SemicircularLayout, "orbY" | "arcHalfH" | "arcLeftX" | "arcBulge"> & {
    arcBaseXs?: number[];
    arcBulges?: number[];
  },
  laneIndex = 0
): number {
  const u = Math.max(-0.96, Math.min(0.96, (y - layout.orbY) / layout.arcHalfH));
  const base = layout.arcBaseXs?.[laneIndex] ?? layout.arcLeftX;
  const bulge = layout.arcBulges?.[laneIndex] ?? layout.arcBulge;
  return base + bulge * Math.sqrt(Math.max(0, 1 - u * u));
}

/**
 * Distribute visible pills strictly inside their lane's disjoint vertical band
 * along that lane's invisible concentric orbital arc with guaranteed minimum spacing.
 * Optional `driftY` applies a bounded subtle orbital drift along the curved arc.
 */
export function computeLanePillSlots({
  band,
  count,
  layout,
  driftY = 0,
}: {
  band: LaneBand;
  count: number;
  layout: Pick<SemicircularLayout, "orbY" | "arcHalfH" | "arcLeftX" | "arcBulge"> & {
    arcBaseXs?: number[];
    arcBulges?: number[];
  };
  driftY?: number;
}): PillSlot[] {
  const n = Math.max(0, Math.min(count, band.maxVisiblePills));
  if (n === 0) return [];

  const bandH = band.bottom - band.top;
  const maxStep = Math.min(LEAF_PILL_H + 14, bandH / n);
  const step = Math.max(LEAF_PILL_H + LEAF_MIN_GAP, maxStep);
  const totalSpan = (n - 1) * step;
  const minCenterY = band.top + LEAF_PILL_H / 2;
  const maxCenterY = band.bottom - LEAF_PILL_H / 2;
  const maxDrift = Math.max(0, (bandH - (totalSpan + LEAF_PILL_H)) / 2);
  const clampedDrift = Math.max(-maxDrift, Math.min(maxDrift, driftY));
  const startCenterY =
    n === 1
      ? Math.max(minCenterY, Math.min(maxCenterY, band.centerY + clampedDrift))
      : Math.max(minCenterY, Math.min(maxCenterY - totalSpan, band.centerY - totalSpan / 2 + clampedDrift));

  const slots: PillSlot[] = [];
  for (let j = 0; j < n; j++) {
    const rawY = startCenterY + j * step;
    const clampedY = Math.max(minCenterY, Math.min(maxCenterY, rawY));
    const arcX = semicircularArcX(clampedY, layout, band.laneIndex);
    slots.push({
      arcX,
      arcY: clampedY,
      pillX: arcX + 10,
      pillY: clampedY - LEAF_PILL_H / 2,
    });
  }
  return slots;
}

/**
 * Pick a wrapped rolling window of `count` unique-title items starting at `offset`
 * so the overview arc continuously cycles through a lane's full live dataset.
 */
export function pickRollingWindow(
  items: ReadonlyArray<StreamItem>,
  offset: number,
  count: number
): StreamItem[] {
  if (count <= 0 || items.length === 0) return [];
  const seenTitles = new Set<string>();
  const seenIds = new Set<string>();
  const unique: StreamItem[] = [];
  const extras: StreamItem[] = [];

  for (const item of items) {
    if (seenIds.has(item.id)) continue;
    seenIds.add(item.id);
    const key = item.title.trim().toLowerCase();
    if (!seenTitles.has(key)) {
      seenTitles.add(key);
      unique.push(item);
    } else {
      extras.push(item);
    }
  }

  const pool = unique.length >= count ? unique : [...unique, ...extras];
  const n = Math.min(count, pool.length);
  const start = ((offset % pool.length) + pool.length) % pool.length;
  const result: StreamItem[] = [];
  for (let i = 0; i < n; i++) {
    result.push(pool[(start + i) % pool.length]);
  }
  return result;
}

/**
 * Compute a unified, single-semicircle monochrome hierarchy where all 5 stacked
 * metric boxes interleave their unboxed dot+label nodes along ONE sweeping
 * right-side semicircle so fine-line Bezier filaments form one cohesive fan.
 */
export function computeUnifiedArcLayout({
  width,
  height,
  laneCount,
  orbRadius = 136,
  cardW = 192,
}: {
  width: number;
  height: number;
  laneCount: number;
  orbRadius?: number;
  cardW?: number;
}): UnifiedArcLayout {
  const n = Math.max(1, laneCount);
  const topPad = 24;
  const botPad = 60;
  const usableH = Math.max(380, height - topPad - botPad);

  const orbY = topPad + usableH / 2;
  const arcTopY = topPad + UNIFIED_ROW_H / 2;
  const arcBotY = topPad + usableH - UNIFIED_ROW_H / 2;
  const arcHalfH = Math.max(140, (arcBotY - arcTopY) / 2);

  const minPitch = UNIFIED_ROW_H + UNIFIED_MIN_GAP;
  const maxTotalSlots = Math.max(
    n * 2,
    Math.min(
      MAX_OVERVIEW_NODES,
      Math.floor((usableH - UNIFIED_GROUP_GAP * (n - 1) + UNIFIED_MIN_GAP) / minPitch)
    )
  );
  const perLaneCount = Math.max(2, Math.min(4, Math.floor(maxTotalSlots / n)));
  const slotCount = perLaneCount * n;
  const groupGapTotal = UNIFIED_GROUP_GAP * (n - 1);
  const slotPitch =
    slotCount <= 1 ? 0 : (arcBotY - arcTopY - groupGapTotal) / (slotCount - 1);

  const labelW = Math.min(238, Math.max(182, Math.round(width * 0.195)));
  const outerPad = 18;
  const rightSafe = width - labelW - outerPad;

  const orbX = Math.max(orbRadius - 4, Math.min(width * 0.125, orbRadius + 36));
  const orbEdge = orbX + 82;

  const gapOrbToCard = Math.max(
    26,
    Math.min(78, (rightSafe - orbX - orbRadius - cardW) * 0.14)
  );
  const baseCardX = orbX + orbRadius + gapOrbToCard;
  const hubX = baseCardX + cardW;

  const fanSpan = Math.max(110, rightSafe - hubX - 12);
  const arcBulge = Math.min(180, Math.max(64, fanSpan * 0.56));
  const arcLeftX = hubX + Math.max(40, fanSpan - arcBulge);

  const cardBandSpan = Math.min(usableH * 0.78, Math.max(320, (n - 1) * 96));
  const cardTopY = orbY - cardBandSpan / 2;

  const cardXs: number[] = [];
  const cardYs: number[] = [];
  const hubXs: number[] = [];
  for (let i = 0; i < n; i++) {
    cardXs.push(baseCardX);
    cardYs.push(n === 1 ? orbY : cardTopY + (cardBandSpan * i) / (n - 1));
    hubXs.push(hubX);
  }

  const slots: UnifiedArcSlot[] = [];
  for (let s = 0; s < slotCount; s++) {
    // Contiguous lane groups along ONE semicircle (AUTO block, CLARIFY block, ...)
    const laneIndex = Math.min(n - 1, Math.floor(s / perLaneCount));
    const arcY = slotCount === 1 ? orbY : arcTopY + s * slotPitch + laneIndex * UNIFIED_GROUP_GAP;
    const u = Math.max(-0.985, Math.min(0.985, (arcY - orbY) / arcHalfH));
    const arcX = Math.min(
      rightSafe - 12,
      arcLeftX + arcBulge * Math.sqrt(Math.max(0, 1 - u * u))
    );
    slots.push({
      slotIndex: s,
      laneIndex,
      arcX,
      arcY,
      labelX: arcX + 12,
      labelY: arcY - UNIFIED_ROW_H / 2,
    });
  }

  return {
    orbX,
    orbY,
    orbEdge,
    cardXs,
    cardYs,
    hubXs,
    arcLeftX,
    arcBulge,
    arcTopY,
    arcBotY,
    arcHalfH,
    labelW,
    slotPitch,
    perLaneCount,
    slots,
  };
}

export interface UnifiedRollingPoint {
  arcX: number;
  arcY: number;
  labelX: number;
  labelY: number;
  opacity: number;
  visible: boolean;
}

/**
 * Map an item `index` in a continuous ring of `totalItems` onto the right-side
 * semicircular arc at floating-point `phase`. Uses uniform vertical progression
 * `u = sin(angle)` so top/bottom pole nodes never bunch up or overlap, while
 * `arcX` follows the exact circular profile `cos(asin(u)) = sqrt(1 - u^2)`.
 */
export function computeUnifiedRollingPoint({
  index,
  totalItems,
  phase,
  visibleSpan,
  layout,
}: {
  index: number;
  totalItems: number;
  phase: number;
  visibleSpan: number;
  layout: Pick<UnifiedArcLayout, "orbY" | "arcLeftX" | "arcBulge" | "arcHalfH">;
  startAngle?: number;
  endAngle?: number;
}): UnifiedRollingPoint {
  if (totalItems <= 0 || visibleSpan <= 0) {
    return { arcX: 0, arcY: 0, labelX: 0, labelY: 0, opacity: 0, visible: false };
  }

  const pos = (((index - phase) % totalItems) + totalItems) % totalItems;
  const useWindow = totalItems > visibleSpan;
  if (useWindow && pos > visibleSpan) {
    return { arcX: 0, arcY: 0, labelX: 0, labelY: 0, opacity: 0, visible: false };
  }

  const span = useWindow ? visibleSpan : totalItems;
  const norm = pos / span;
  const u = -0.96 + norm * 1.92;
  const arcX = layout.arcLeftX + layout.arcBulge * Math.sqrt(Math.max(0, 1 - u * u));
  const arcY = layout.orbY + layout.arcHalfH * u;

  const fadeZone = 0.12;
  const entryAlpha = norm < fadeZone ? norm / fadeZone : 1;
  const exitAlpha = norm > 1 - fadeZone ? (1 - norm) / fadeZone : 1;
  const opacity = Math.max(0, Math.min(1, Math.min(entryAlpha, exitAlpha)));

  return {
    arcX,
    arcY,
    labelX: arcX + 12,
    labelY: arcY - UNIFIED_ROW_H / 2,
    opacity,
    visible: opacity > 0.01,
  };
}

/**
 * Deduplicate intent titles across all 5 lanes so the unified rolling arc never
 * displays stacked duplicate labels; if a lane still has repeated intent titles,
 * annotate extras with a subtle `#ticketPrefix` disambiguator.
 */
export function dedupeMultiLaneGlobally<K extends string>(
  lanes: Record<K, StreamItem[]>,
  laneOrder: ReadonlyArray<K>,
  maxPerLane = 8
): Record<K, StreamItem[]> {
  const seenGlobal = new Set<string>();
  const out = {} as Record<K, StreamItem[]>;

  // Pass 1: claim globally unique titles per lane
  for (const key of laneOrder) {
    const items = lanes[key] ?? [];
    const picked: StreamItem[] = [];
    const seenIds = new Set<string>();
    for (const item of items) {
      if (picked.length >= maxPerLane) break;
      if (seenIds.has(item.id)) continue;
      const normTitle = item.title.trim().toLowerCase();
      if (!seenGlobal.has(normTitle)) {
        seenGlobal.add(normTitle);
        seenIds.add(item.id);
        picked.push(item);
      }
    }
    out[key] = picked;
  }

  // Pass 2: if a filtered lane has fewer than `Math.min(3, items.length)` unique items,
  // fill up to `Math.min(maxPerLane, items.length)` using clean `#id` disambiguators
  for (const key of laneOrder) {
    const items = lanes[key] ?? [];
    const picked = out[key];
    const target = Math.min(maxPerLane, Math.max(picked.length, Math.min(3, items.length)));
    if (picked.length >= target) continue;
    const usedIds = new Set(picked.map((p) => p.id));
    for (const item of items) {
      if (picked.length >= target) break;
      if (usedIds.has(item.id)) continue;
      usedIds.add(item.id);
      const normTitle = item.title.trim().toLowerCase();
      const shortId = item.id.slice(0, 4);
      picked.push(
        seenGlobal.has(normTitle) ? { ...item, title: `${item.title} · #${shortId}` } : item
      );
      seenGlobal.add(normTitle);
    }
  }

  return out;
}

/**
 * Click-to-focus toggle: clicking an unfocused box focuses it; clicking the
 * currently focused box returns to null (All 5 Active overview).
 */
export function resolveNextSelectedBox(
  current: OverviewLaneKey | null,
  clicked: OverviewLaneKey
): OverviewLaneKey | null {
  return current === clicked ? null : clicked;
}
