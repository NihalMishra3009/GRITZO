import { describe, expect, it } from "vitest";
import type { StreamItem } from "./ModelStreamCanvas";
import {
  LEAF_MIN_GAP,
  LEAF_PILL_H,
  computeLanePillSlots,
  computeSemicircularLayout,
  dedupeStreamItems,
  resolveNextSelectedBox,
} from "./overviewHierarchy";

function makeItem(id: string, title: string, metric = "95.0%"): StreamItem {
  return { id, title, subtitle: "cards_fulfillment", metric, tone: "#34d399", tag: "AUTO" };
}

describe("overviewHierarchy", () => {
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

  it("places all 5 lane boxes on a semicircle with zero overlapping pills across every lane", () => {
    for (const [width, height] of [
      [1120, 680],
      [1366, 720],
      [1680, 900],
    ]) {
      const layout = computeSemicircularLayout({ width, height, laneCount: 5 });
      expect(layout.bands).toHaveLength(5);

      // Middle box bows cleanly ahead of top/bottom boxes
      expect(layout.cardXs[2]).toBeGreaterThan(layout.cardXs[0]);
      expect(layout.cardXs[2]).toBeGreaterThan(layout.cardXs[4]);

      // Disjoint vertical bands & zero overlapping pill bounding boxes globally
      const allPills: { top: number; bottom: number; left: number; right: number }[] = [];
      for (const band of layout.bands) {
        const slots = computeLanePillSlots({
          band,
          count: band.maxVisiblePills,
          layout,
        });
        expect(slots.length).toBeGreaterThanOrEqual(2);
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

      // Sort by top Y and prove guaranteed vertical gap between every adjacent pill
      allPills.sort((a, b) => a.top - b.top);
      for (let i = 1; i < allPills.length; i++) {
        expect(allPills[i].top - allPills[i - 1].bottom).toBeGreaterThanOrEqual(LEAF_MIN_GAP - 0.5);
      }
    }
  });

  it("toggles selected overview box cleanly back to null (All 5 Active)", () => {
    expect(resolveNextSelectedBox(null, "high")).toBe("high");
    expect(resolveNextSelectedBox("high", "oos")).toBe("oos");
    expect(resolveNextSelectedBox("oos", "oos")).toBeNull();
    expect(resolveNextSelectedBox(null, "all")).toBe("all");
  });
});
