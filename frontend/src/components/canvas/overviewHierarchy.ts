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

export const COMPACT_LEAF_W = 148;

export interface CascadingLaneArc {
  laneIndex: number;
  arcX: number;
  bulge: number;
  centerY: number;
  radiusY: number;
  speed: number;
}

/**
 * Deduplicate stream items by intent title so the simultaneous 5-arc overview
 * never turns into repetitive text soup. Falls back to unique IDs if needed.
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
 * Compute staggered cascading right-side arcs (inspired by the multi-arc
 * notebook sketch): arc 0 starts closest/highest, arc n-1 sits furthest
 * right/lowest with wider vertical sweep, strictly clamped inside the viewport.
 */
export function computeCascadingLaneArcs({
  hubX,
  width,
  height,
  laneCount,
  labelWidth = COMPACT_LEAF_W,
}: {
  hubX: number;
  width: number;
  height: number;
  laneCount: number;
  labelWidth?: number;
}): CascadingLaneArc[] {
  const n = Math.max(1, laneCount);
  const safeRight = Math.max(hubX + 120, width - labelWidth - 16);
  const usableSpan = Math.max(80, safeRight - hubX);

  const startArcX = hubX + usableSpan * 0.16;
  const endArcX = hubX + usableSpan * 0.9;

  // Staggered phase speeds for subtle organic live hierarchy motion
  const baseSpeeds = [0.22, -0.18, 0.25, -0.2, 0.24];

  const arcs: CascadingLaneArc[] = [];
  for (let i = 0; i < n; i++) {
    const frac = n === 1 ? 0.5 : i / (n - 1);
    const arcX = startArcX + (endArcX - startArcX) * frac;
    const maxBulge = Math.max(10, Math.min(34, safeRight - arcX));
    const bulge = Math.min(maxBulge, 14 + frac * 18);

    // Cascade centers smoothly downward from upper third toward lower middle
    const topCenter = Math.max(115, height * 0.26);
    const botCenter = Math.min(height - 155, height * 0.62);
    const centerY = n === 1 ? height * 0.5 : topCenter + (botCenter - topCenter) * frac;

    // Gradual vertical arc growth matching the cascading layered fan sketch
    const desiredRadius = Math.max(84, height * (0.14 + frac * 0.18));
    const maxRadiusUp = Math.max(54, centerY - 56);
    const maxRadiusDown = Math.max(54, height - 76 - centerY);
    const radiusY = Math.min(desiredRadius, maxRadiusUp, maxRadiusDown);

    arcs.push({
      laneIndex: i,
      arcX,
      bulge,
      centerY,
      radiusY,
      speed: baseSpeeds[i % baseSpeeds.length],
    });
  }
  return arcs;
}

/**
 * Compute exact (x, y) point along a cascading arc for normalized slot t in [-1, 1].
 */
export function cascadingArcPoint(
  t: number,
  arc: CascadingLaneArc
): { x: number; y: number } {
  const clamped = Math.max(-1, Math.min(1, t));
  const x = arc.arcX + arc.bulge * Math.sqrt(Math.max(0, 1 - clamped * clamped));
  const y = arc.centerY + clamped * arc.radiusY;
  return { x, y };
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
