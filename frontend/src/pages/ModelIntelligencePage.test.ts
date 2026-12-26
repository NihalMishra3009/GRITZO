import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { HealthResponse, ModelIntelligenceSnapshot } from "../api/types";
import { ModelIntelligencePage } from "./ModelIntelligencePage";

describe("ModelIntelligencePage", () => {
  it("renders Historical Experiments Archive first, Active Serving Model card, and Baseline vs Active chart without extra tabs", () => {
    const mockSnap = {
      evidence_disclaimer: "Offline validation snapshot.",
      official_test_set_status: "SEALED",
      baseline_vs_selected: {
        baseline: {
          exp_id: "EXP-001",
          metrics: { accuracy: 0.892, macro_f1: 0.891, weighted_f1: 0.892, num_errors: 216 },
        },
        selected: {
          exp_id: "EXP-005",
          metrics: { accuracy: 0.9154, macro_f1: 0.915, weighted_f1: 0.9154, num_errors: 169 },
        },
        deltas: { num_errors: -47 },
      },
      experiment_leaderboard: {
        entries: [
          {
            exp_id: "EXP-001",
            accuracy: 0.892,
            macro_f1: 0.891,
            val_loss: 0.38,
            ece_15_bins: 0.0412,
            zero_f1_count: 0,
            num_errors: 216,
          },
        ],
      },
    } as unknown as ModelIntelligenceSnapshot;

    const html = renderToStaticMarkup(
      createElement(ModelIntelligencePage, {
        initialSnapshot: mockSnap,
        health: {
          status: "ok",
          model_id: "OE-CF-001",
          calibration_ref: "CAL-OE-CF-001",
          active_policy_id: "POLICY-BALANCED-980",
          store_raw_text: false,
          offline_mode: true,
        } as unknown as HealthResponse,
      })
    );

    const archiveIdx = html.indexOf("historical-experiments-archive");
    const heroIdx = html.indexOf("active-serving-model-hero");
    const chartIdx = html.indexOf("baseline-vs-active-chart");

    expect(archiveIdx).toBeGreaterThan(-1);
    expect(heroIdx).toBeGreaterThan(archiveIdx);
    expect(chartIdx).toBeGreaterThan(heroIdx);

    expect(html).toContain("Experiment Leaderboard (EXP-001 to EXP-006)");
    expect(html).toContain("INTENTFIT_MODEL_PROFILE=exp005");
    expect(html).toContain("OE-CF-001 + CAL-OE-CF-001 (T = 1.364035) · POLICY-BALANCED-980");
    expect(html).toContain("EXP-001 (val / archive)");
    expect(html).toContain("#007ACC");
    expect(html).toContain("+3.56 pts");

    expect(html).not.toContain("Calibration &amp; Signals");
    expect(html).not.toContain("Routing &amp; Latency");
    expect(html).not.toContain("Domain &amp; Errors");
    expect(html).not.toContain("Synthetic Probes");
    expect(html).not.toContain("Limitations");
  });
});
