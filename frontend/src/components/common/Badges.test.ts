import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import {
  ActionBadge,
  RiskBadge,
  StatusBadge,
  TranslatedBridgeBadge,
  isDevanagariTranslated,
} from "./Badges";

describe("TranslatedBridgeBadge", () => {
  it("renders 'Translated (HI/MR -> EN)' only when bridge_active and devanagari script are set", () => {
    const html = renderToStaticMarkup(
      createElement(TranslatedBridgeBadge, {
        result: { bridge_active: true, translated_from_script: "devanagari" },
      })
    );
    expect(html).toContain("Translated (HI/MR -&gt; EN)");
    expect(
      isDevanagariTranslated({ bridge_active: true, translated_from_script: "devanagari" })
    ).toBe(true);
  });

  it("renders nothing for English, Hinglish, inactive, or null results", () => {
    expect(
      renderToStaticMarkup(
        createElement(TranslatedBridgeBadge, {
          result: { bridge_active: false, translated_from_script: null },
        })
      )
    ).toBe("");
    expect(
      renderToStaticMarkup(
        createElement(TranslatedBridgeBadge, {
          result: { bridge_active: false, translated_from_script: "devanagari" },
        })
      )
    ).toBe("");
    expect(
      renderToStaticMarkup(
        createElement(TranslatedBridgeBadge, {
          result: { bridge_active: true, translated_from_script: null },
        })
      )
    ).toBe("");
    expect(
      renderToStaticMarkup(createElement(TranslatedBridgeBadge, { result: null }))
    ).toBe("");
  });

  it("renders ActionBadge, RiskBadge, and StatusBadge cleanly alongside TranslatedBridgeBadge", () => {
    const html =
      renderToStaticMarkup(createElement(ActionBadge, { action: "human_escalate" })) +
      renderToStaticMarkup(createElement(RiskBadge, { risk: "high" })) +
      renderToStaticMarkup(createElement(StatusBadge, { status: "pending_human_review" })) +
      renderToStaticMarkup(
        createElement(TranslatedBridgeBadge, {
          result: { bridge_active: true, translated_from_script: "devanagari" },
        })
      );
    expect(html).toContain("Human Escalate");
    expect(html).toContain("high risk");
    expect(html).toContain("pending_human_review");
    expect(html).toContain("Translated (HI/MR -&gt; EN)");
  });
});
