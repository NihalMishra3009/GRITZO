import { describe, expect, it } from "vitest";
import type { StreamItem } from "./ModelStreamCanvas";
import {
  COMPACT_LEAF_W,
  computeCascadingLaneArcs,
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

  it("computes strictly staggered, bounded cascading arcs inside the viewport", () => {
    const width = 1280;
    const height = 680;
    const hubX = 520;
    const arcs = computeCascadingLaneArcs({
      hubX,
      width,
      height,
      laneCount: 5,
      labelWidth: COMPACT_LEAF_W,
    });
    expect(arcs).toHaveLength(5);

    for (let i = 0; i < arcs.length; i++) {
      const a = arcs[i];
      expect(a.arcX).toBeGreaterThan(hubX);
      expect(a.arcX + a.bulge + COMPACT_LEAF_W).toBeLessThanOrEqual(width - 15);
      expect(a.centerY - a.radiusY).toBeGreaterThanOrEqual(48);
      expect(a.centerY + a.radiusY).toBeLessThanOrEqual(height - 64);
      if (i > 0) {
        expect(a.arcX).toBeGreaterThan(arcs[i - 1].arcX);
        expect(a.centerY).toBeGreaterThanOrEqual(arcs[i - 1].centerY);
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
