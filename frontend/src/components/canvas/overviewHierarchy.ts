import type { StreamItem } from "./ModelStreamCanvas";

export const OVERVIEW_LANE_ORDER = ["all", "pending", "high", "oos", "intents"] as const;
export type OverviewLaneKey = (typeof OVERVIEW_LANE_ORDER)[number];

export const OVERVIEW_LANE_COLORS: Record<OverviewLaneKey, string> = {
  all: "#6EE7B7", // emerald-teal
  pending: "#FBBF24", // amber-gold
  high: "#FB7185", // rose
  oos: "#A78BFA", // violet
  intents: "#EFE3B8", // champagne-gold
};

export const COMPACT_LEAF_W = 264;
export const LEAF_PILL_H = 28;
export const LEAF_MIN_GAP = 8;
export const LANE_BAND_GAP = 14;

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
 * Compute a clean, non-overlapping semicircular 5-lane hierarchy radiating from
 * the left orb through curved lane boxes to a grand right-side semicircular arc.
 * Every lane owns a strictly disjoint vertical band so zero pills ever collide.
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
  const pillW = Math.min(272, Math.max(196, Math.round(width * 0.23)));
  const outerPad = 20;
  const rightSafe = width - pillW - outerPad;

  const orbX = Math.max(orbRadius + 10, Math.min(width * 0.145, orbRadius + 56));
  const orbEdge = orbX + 82; // matches close-hugging orbital ring

  const available = Math.max(320, rightSafe - orbX - orbRadius);
  const gapOrbToCard = Math.max(32, Math.min(118, available * 0.18));
  const arcBow = Math.max(14, Math.min(44, available * 0.085));
  const baseCardX = orbX + orbRadius + gapOrbToCard;

  const cardXs: number[] = [];
  const cardYs: number[] = [];
  const hubXs: number[] = [];
  const bands: LaneBand[] = [];

  for (let i = 0; i < n; i++) {
    const top = topPad + i * (bandH + bandGap);
    const bottom = top + bandH;
    const centerY = (top + bottom) / 2;
    const frac = n === 1 ? 0.5 : i / (n - 1);
    const bowOffset = Math.sin(frac * Math.PI) * arcBow;
    const cx = baseCardX + bowOffset;
    const maxVisiblePills = Math.max(
      1,
      Math.min(4, Math.floor((bandH + LEAF_MIN_GAP) / (LEAF_PILL_H + LEAF_MIN_GAP)))
    );

    cardXs.push(cx);
    cardYs.push(centerY);
    hubXs.push(cx + cardW);
    bands.push({ laneIndex: i, top, bottom, centerY, maxVisiblePills });
  }

  const maxHubX = Math.max(...hubXs);
  const fanSpan = Math.max(76, rightSafe - maxHubX - 16);
  const arcBulge = Math.max(28, Math.min(124, fanSpan * 0.44));
  const arcLeftX = maxHubX + Math.max(34, (fanSpan - arcBulge) * 0.72);

  return {
    orbX,
    orbY,
    orbEdge,
    cardXs,
    cardYs,
    hubXs,
    bands,
    arcLeftX,
    arcBulge,
    arcTopY,
    arcBotY,
    arcHalfH,
    pillW,
  };
}

/**
 * Compute X coordinate on the grand right-side semicircular curve for a given Y.
 */
export function semicircularArcX(
  y: number,
  layout: Pick<SemicircularLayout, "orbY" | "arcHalfH" | "arcLeftX" | "arcBulge">
): number {
  const u = Math.max(-0.985, Math.min(0.985, (y - layout.orbY) / layout.arcHalfH));
  return layout.arcLeftX + layout.arcBulge * Math.sqrt(Math.max(0, 1 - u * u));
}

/**
 * Distribute visible pills strictly inside their lane's disjoint vertical band
 * with guaranteed minimum spacing (zero overlap across all 5 lanes).
 */
export function computeLanePillSlots({
  band,
  count,
  layout,
}: {
  band: LaneBand;
  count: number;
  layout: Pick<SemicircularLayout, "orbY" | "arcHalfH" | "arcLeftX" | "arcBulge">;
}): PillSlot[] {
  const n = Math.max(0, Math.min(count, band.maxVisiblePills));
  if (n === 0) return [];

  const bandH = band.bottom - band.top;
  const maxStep = Math.min(LEAF_PILL_H + 14, bandH / n);
  const step = Math.max(LEAF_PILL_H + LEAF_MIN_GAP, maxStep);
  const totalSpan = (n - 1) * step;
  const startCenterY =
    n === 1 ? band.centerY : Math.max(band.top + LEAF_PILL_H / 2, band.centerY - totalSpan / 2);

  const slots: PillSlot[] = [];
  for (let j = 0; j < n; j++) {
    const rawY = startCenterY + j * step;
    const clampedY = Math.min(band.bottom - LEAF_PILL_H / 2, rawY);
    const arcX = semicircularArcX(clampedY, layout);
    slots.push({
      arcX,
      arcY: clampedY,
      pillX: arcX + 12,
      pillY: clampedY - LEAF_PILL_H / 2,
    });
  }
  return slots;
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
