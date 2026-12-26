import { describe, expect, it } from "vitest";
import type { StreamItem } from "./ModelStreamCanvas";
import {
  LEAF_MIN_GAP,
  LEAF_PILL_H,
  MAX_FOCUSED_NODES,
  MAX_OVERVIEW_NODES,
  OVERVIEW_LANE_COLORS,
  UNIFIED_MIN_GAP,
  UNIFIED_ROW_H,
  computeLanePillSlots,
  computeSemicircularLayout,
  computeUnifiedArcLayout,
  computeUnifiedRollingPoint,
  dedupeMultiLaneGlobally,
  dedupeStreamItems,
  pickRollingWindow,
  resolveNextSelectedBox,
} from "./overviewHierarchy";

function makeItem(id: string, title: string, metric = "95.0%"): StreamItem {
  return { id, title, subtitle: "cards_fulfillment", metric, tone: "#94A3B8", tag: "AUTO" };
}

describe("overviewHierarchy", () => {
  it("uses a unified monochrome off-white/champagne-ivory palette across all five lanes", () => {
    expect(OVERVIEW_LANE_COLORS).toEqual({
      all: "#E5DCC5",
      pending: "#E2E8F0",
      high: "#DCE3EB",
      oos: "#E5E0D0",
      intents: "#D8E0E8",
    });
  });

  it("deduplicates repeated intent titles and caps the output length", () => {
    const items = [
      makeItem("1", "activate_my_card"),
      makeItem("2", "activate_my_card"),
      makeItem("3", "card_payment_not_recognised"),
      makeItem("4", "supported_cards_and_currencies"),
      makeItem("5", "why_verify_identity"),
      makeItem("6", "get_physical_card"),
      makeItem("7", "change_pin"),
    ];
    const deduped = dedupeStreamItems(items, 5);
    expect(deduped).toHaveLength(5);
    expect(deduped.map((i) => i.title)).toEqual([
      "activate_my_card",
      "card_payment_not_recognised",
      "supported_cards_and_currencies",
      "why_verify_identity",
      "get_physical_card",
    ]);

    const onlyDupes = [
      makeItem("a", "activate_my_card"),
      makeItem("b", "activate_my_card"),
      makeItem("c", "activate_my_card"),
    ];
    expect(dedupeStreamItems(onlyDupes, 2)).toHaveLength(2);
  });

  it("computes a rolling window that cycles smoothly through all unique intents", () => {
    const pool = [
      makeItem("1", "a"),
      makeItem("2", "b"),
      makeItem("3", "c"),
      makeItem("4", "d"),
      makeItem("5", "e"),
    ];
    expect(pickRollingWindow(pool, 0, 3).map((i) => i.id)).toEqual(["1", "2", "3"]);
    expect(pickRollingWindow(pool, 1, 3).map((i) => i.id)).toEqual(["2", "3", "4"]);
    expect(pickRollingWindow(pool, 4, 3).map((i) => i.id)).toEqual(["5", "1", "2"]);
    expect(pickRollingWindow(pool.slice(0, 2), 3, 3).map((i) => i.id)).toEqual(["2", "1"]);
  });

  it("arranges all 5 lanes onto a single unified semicircular sweep with zero overlap", () => {
    for (const [width, height] of [
      [1120, 680],
      [1366, 720],
      [1680, 900],
    ]) {
      const layout = computeUnifiedArcLayout({ width, height, laneCount: 5 });
      expect(layout.slots.length).toBeGreaterThanOrEqual(10);
      expect(layout.slots.length).toBeLessThanOrEqual(MAX_OVERVIEW_NODES);
      expect(layout.slots.length % 5).toBe(0);
      expect(MAX_FOCUSED_NODES).toBeGreaterThanOrEqual(24);
      expect(MAX_FOCUSED_NODES).toBeLessThanOrEqual(32);

      // All 5 boxes stacked cleanly along one vertical column
      for (let i = 1; i < layout.cardXs.length; i++) {
        expect(layout.cardXs[i]).toBeCloseTo(layout.cardXs[0], 5);
        expect(layout.cardYs[i]).toBeGreaterThan(layout.cardYs[i - 1]);
      }

      // Lanes occupy contiguous groups in order along the single semicircle
      for (let i = 1; i < layout.slots.length; i++) {
        expect(layout.slots[i].laneIndex).toBeGreaterThanOrEqual(layout.slots[i - 1].laneIndex);
      }
      expect(layout.slots[0].laneIndex).toBe(0);
      expect(layout.slots[layout.slots.length - 1].laneIndex).toBe(4);
      expect(layout.perLaneCount).toBeLessThanOrEqual(5);

      // Mid-arc bulges cleanly right of top and bottom poles
      const midIdx = Math.floor(layout.slots.length / 2);
      expect(layout.slots[midIdx].arcX).toBeGreaterThan(layout.slots[0].arcX);
      expect(layout.slots[midIdx].arcX).toBeGreaterThan(layout.slots[layout.slots.length - 1].arcX);

      // Zero vertical overlap & right-edge safety across every unboxed slot
      for (let i = 0; i < layout.slots.length; i++) {
        const s = layout.slots[i];
        expect(s.labelX + layout.labelW).toBeLessThanOrEqual(width - 14);
        if (i > 0) {
          const prev = layout.slots[i - 1];
          expect(s.labelY - (prev.labelY + UNIFIED_ROW_H)).toBeGreaterThanOrEqual(
            UNIFIED_MIN_GAP - 0.5
          );
        }
      }
    }
  });

  it("stacks 5 category boxes cleanly and places sub-nodes on 5 outward concentric arcs with zero overlap", () => {
    for (const [width, height] of [
      [1120, 680],
      [1366, 720],
      [1680, 900],
    ]) {
      const layout = computeSemicircularLayout({ width, height, laneCount: 5 });
      expect(layout.bands).toHaveLength(5);
      expect(layout.arcBulges).toHaveLength(5);

      for (let i = 1; i < layout.cardXs.length; i++) {
        expect(layout.cardXs[i]).toBeCloseTo(layout.cardXs[0], 5);
        expect(layout.cardYs[i]).toBeGreaterThan(layout.cardYs[i - 1]);
      }

      for (let i = 1; i < layout.arcBaseXs.length; i++) {
        expect(layout.arcBaseXs[i]).toBeGreaterThan(layout.arcBaseXs[i - 1]);
        expect(layout.arcBulges[i]).toBeGreaterThan(layout.arcBulges[i - 1]);
      }

      const allPills: { top: number; bottom: number; left: number; right: number }[] = [];
      const meanArcXs: number[] = [];
      for (const band of layout.bands) {
        const slots = computeLanePillSlots({
          band,
          count: band.maxVisiblePills,
          layout,
        });
        expect(slots.length).toBeGreaterThanOrEqual(2);
        meanArcXs.push(slots.reduce((acc, s) => acc + s.arcX, 0) / slots.length);
        for (const s of slots) {
          expect(s.pillX + layout.pillW).toBeLessThanOrEqual(width - 14);
          expect(s.pillY).toBeGreaterThanOrEqual(band.top - 0.1);
          expect(s.pillY + LEAF_PILL_H).toBeLessThanOrEqual(band.bottom + 0.1);
          allPills.push({
            top: s.pillY,
            bottom: s.pillY + LEAF_PILL_H,
            left: s.pillX,
            right: s.pillX + layout.pillW,
          });
        }
      }

      for (let i = 1; i < meanArcXs.length; i++) {
        expect(meanArcXs[i]).toBeGreaterThan(meanArcXs[i - 1]);
      }

      allPills.sort((a, b) => a.top - b.top);
      for (let i = 1; i < allPills.length; i++) {
        expect(allPills[i].top - allPills[i - 1].bottom).toBeGreaterThanOrEqual(LEAF_MIN_GAP - 0.5);
      }
    }
  });

  it("maps continuous floating-point phase along the semicircular arc with smooth boundary fades", () => {
    const layout = computeUnifiedArcLayout({ width: 1366, height: 720, laneCount: 5 });
    const entry = computeUnifiedRollingPoint({
      index: 0,
      totalItems: 40,
      phase: -0.5,
      visibleSpan: 20,
      layout,
    });
    const mid = computeUnifiedRollingPoint({
      index: 10,
      totalItems: 40,
      phase: 0,
      visibleSpan: 20,
      layout,
    });
    const exit = computeUnifiedRollingPoint({
      index: 19,
      totalItems: 40,
      phase: -0.5,
      visibleSpan: 20,
      layout,
    });
    const offArc = computeUnifiedRollingPoint({
      index: 30,
      totalItems: 40,
      phase: 0,
      visibleSpan: 20,
      layout,
    });

    expect(entry.visible).toBe(true);
    expect(entry.opacity).toBeGreaterThan(0);
    expect(entry.opacity).toBeLessThan(1);
    expect(mid.opacity).toBe(1);
    expect(mid.arcX).toBeGreaterThan(entry.arcX);
    expect(mid.arcX).toBeGreaterThan(exit.arcX);
    expect(exit.visible).toBe(true);
    expect(exit.opacity).toBeGreaterThan(0);
    expect(exit.opacity).toBeLessThan(1);
    expect(offArc.visible).toBe(false);
    expect(offArc.opacity).toBe(0);

    // Uniform vertical clearance >= UNIFIED_ROW_H + UNIFIED_MIN_GAP across ALL visible slots (no pole bunching)
    const visiblePts = Array.from({ length: 15 }, (_, idx) =>
      computeUnifiedRollingPoint({
        index: idx,
        totalItems: 40,
        phase: 0.37,
        visibleSpan: 15,
        layout,
      })
    ).filter((p) => p.visible);
    visiblePts.sort((a, b) => a.arcY - b.arcY);
    for (let i = 1; i < visiblePts.length; i++) {
      expect(visiblePts[i].arcY - visiblePts[i - 1].arcY).toBeGreaterThanOrEqual(
        UNIFIED_ROW_H + UNIFIED_MIN_GAP - 0.5
      );
    }
  });

  it("deduplicates intent titles globally across all 5 lanes", () => {
    const lanes = {
      all: [makeItem("t1", "activate_my_card"), makeItem("t2", "balance_inquiry")],
      pending: [makeItem("t3", "activate_my_card"), makeItem("t4", "verify_identity")],
      high: [makeItem("t5", "lost_or_stolen_card")],
      oos: [makeItem("t6", "why_verify_identity")],
      intents: [makeItem("i1", "balance_inquiry"), makeItem("i2", "card_arrival")],
    };
    const res = dedupeMultiLaneGlobally(lanes, ["all", "pending", "high", "oos", "intents"], 4);
    expect(res.all.map((i) => i.title)).toEqual(["activate_my_card", "balance_inquiry"]);
    expect(res.pending.map((i) => i.title)).toEqual(["verify_identity", "activate_my_card · #t3"]);
    expect(res.intents.map((i) => i.title)).toEqual(["card_arrival", "balance_inquiry · #i1"]);
  });

  it("toggles selected overview box cleanly back to null (All 5 Active)", () => {
    expect(resolveNextSelectedBox(null, "high")).toBe("high");
    expect(resolveNextSelectedBox("high", "oos")).toBe("oos");
    expect(resolveNextSelectedBox("oos", "oos")).toBeNull();
    expect(resolveNextSelectedBox(null, "all")).toBe("all");
  });
});
