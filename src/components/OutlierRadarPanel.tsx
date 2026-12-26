"use client";

/**
 * Outlier Radar sidebar: the top quantization-fragile layers with one-click
 * "Pin to FP16 / INT8" actions and diagnostic explanations assembled from the
 * layer's real statistics (outlier ratio, kurtosis, SQNR, step inflation).
 */

import { useMemo } from "react";
import { fmtDb } from "@/lib/budget-calculator";
import type { BitLensProfile, LayerProfile, PrecisionMode } from "@/types/bitlens-schema";

import { Pin, Radar, TriangleAlert } from "lucide-react";

interface OutlierRadarPanelProps {
  profile: BitLensProfile;
  onPinPrecision: (layerIndex: number, mode: PrecisionMode) => void;
  selectedLayerIndex: number;
  onSelectLayer: (index: number) => void;
}

/** Step inflation: how much the observed max stretches the range vs the p99.9 bulk. */
function stepInflation(layer: LayerProfile): number {
  const d = layer.activationDist;
  if (d.p99_9 <= 0) return 1;
  return d.absMax / d.p99_9;
}

function diagnostic(layer: LayerProfile): string {
  const omega = layer.activationDist.outlierRatio;
  const actInt8 = layer.metricsByPrecision.W8A8.activationSqnrDb;
  const stretch = stepInflation(layer);
  if (omega > 20 && actInt8 < 22) {
    return `Activation outlier ratio Omega = ${omega.toFixed(1)}x drops W8A8 activation SQNR to ${fmtDb(
      actInt8,
    )}. Asymmetric per-tensor steps stretch ${stretch.toFixed(
      1,
    )}x beyond the p99.9 bulk; enable SmoothQuant or keep this layer in FP16.`;
  }
  if (layer.activationDist.kurtosis > 15) {
    return `Activation excess kurtosis ${layer.activationDist.kurtosis.toFixed(
      1,
    )} with Omega = ${omega.toFixed(1)}x: sparse bursts dominate the tail. Per-channel or per-token dynamic activation quantization absorbs this cheaply.`;
  }
  const weightInt4 = layer.metricsByPrecision.W4A8.weightSqnrDb;
  if (weightInt4 < 14) {
    return `Weight tails collapse 4-bit weight SQNR to ${fmtDb(
      weightInt4,
    )}; keep weights in W8A8 or FP16 and re-run the calibration pass after weight clipping.`;
  }
  return `Flagged sensitive (Omega = ${omega.toFixed(
    1,
  )}x). Standard W8A8 per-channel quantization holds ${fmtDb(
    layer.metricsByPrecision.W8A8.combinedSqnrDb,
  )} on this layer.`;
}

export function OutlierRadarPanel({
  profile,
  onPinPrecision,
  selectedLayerIndex,
  onSelectLayer,
}: OutlierRadarPanelProps) {
  const fragile = useMemo(() => {
    const scored = profile.layers.map((layer) => {
      const actInt8 = layer.metricsByPrecision.W8A8.combinedSqnrDb;
      const score = (layer.isOutlierSensitive ? 1000 : 0) + (80 - actInt8);
      return { layer, score };
    });
    scored.sort((a, b) => b.score - a.score);
    // Cap at 8 so a fully flagged ViT-style profile (qkv + fc1 + proj + fc2
    // emergence outliers) fits on the radar; the panel body scrolls.
    return scored.slice(0, 8).map((s) => s.layer);
  }, [profile]);

  return (
    <aside className="bl-panel flex min-w-0 flex-col rounded-xl overflow-hidden">
      <div className="flex items-center gap-1.5 border-b border-[#19233c] px-3.5 py-2.5">
        <Radar className="size-3.5 text-[#fb7185]" aria-hidden />
        <h2 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[#b5c4df]">
          Outlier Radar
        </h2>
        <span className="ml-auto font-mono text-[10px] text-[#8ea0c2]">
          top {fragile.length} fragile
        </span>
      </div>
      <p className="border-b border-[#19233c] bg-[#070a14] px-3.5 py-1.5 font-mono text-[9.5px] text-[#8ea0c2]">
        thresholds: Omega &gt; 20x rose / kurtosis &gt; 15 amber / flagged layers carry a
        warning glyph
      </p>
      <div className="flex max-h-[520px] flex-col gap-2 overflow-y-auto p-2.5">
        {fragile.length === 0 && (
          <p className="p-2 text-[11px] text-[#8ea0c2]">
            No fragile layers detected in this profile.
          </p>
        )}
        {fragile.map((layer) => {
          const omega = layer.activationDist.outlierRatio;
          const kurt = layer.activationDist.kurtosis;
          const int8 = layer.metricsByPrecision.W8A8.combinedSqnrDb;
          const int4 = layer.metricsByPrecision.W4A8.combinedSqnrDb;
          const selected = layer.index === selectedLayerIndex;
          return (
            <div
              key={layer.index}
              className={`rounded-lg border p-2.5 transition-colors ${
                selected
                  ? "border-[#3fd8f0]/65 bg-[#0e1b33]"
                  : "border-[#19233c] bg-[#060913] hover:border-[#2c3c64]"
              }`}
            >
              <button
                type="button"
                onClick={() => onSelectLayer(layer.index)}
                className="block w-full text-left"
              >
                <div className="flex items-center gap-1.5">
                  {layer.isOutlierSensitive && (
                    <TriangleAlert className="size-3 shrink-0 text-[#fb7185]" aria-hidden />
                  )}
                  <span
                    className="truncate font-mono text-[11px] font-semibold text-[#f2f5fc]"
                    title={layer.name}
                  >
                    {layer.name}
                  </span>
                  <span className="ml-auto shrink-0 font-mono text-[9.5px] text-[#8ea0c2]">
                    {layer.moduleType}
                  </span>
                </div>
                <div className="flex flex-wrap gap-1 pt-1.5 font-mono text-[9.5px] tabular-nums">
                  <span className={`rounded px-1.5 py-0.5 ${omega > 20 ? "bg-[#2c121b] text-[#fda4af]" : "bg-[#11172a] text-[#a7b6d2]"}`}>
                    Omega {omega.toFixed(1)}x
                  </span>
                  <span className={`rounded px-1.5 py-0.5 ${kurt > 15 ? "bg-[#2b1e0a] text-[#ffbe6b]" : "bg-[#11172a] text-[#a7b6d2]"}`}>
                    kurt {kurt.toFixed(1)}
                  </span>
                  <span className="rounded bg-[#11172a] px-1.5 py-0.5 text-[#dbe4f7]">
                    w8a8 {int8.toFixed(1)} dB
                  </span>
                  <span className="rounded bg-[#11172a] px-1.5 py-0.5 text-[#9fb0ce]">
                    w4a8 {int4.toFixed(1)} dB
                  </span>
                </div>
              </button>
              <p className="mt-2 border-t border-[#18223a] pt-1.5 text-[10.5px] leading-relaxed text-[#9fb0ce]">
                {diagnostic(layer)}
              </p>
              <div className="flex gap-1.5 pt-2">
                <button
                  type="button"
                  onClick={() => onPinPrecision(layer.index, "FP16")}
                  className="flex items-center gap-1 rounded-md border border-[#3fd8f0]/40 bg-[#081b2a] px-2 py-0.5 font-mono text-[9.5px] font-medium text-[#3fd8f0] transition-colors hover:border-[#3fd8f0]"
                >
                  <Pin className="size-2.5" aria-hidden />
                  Pin FP16
                </button>
                <button
                  type="button"
                  onClick={() => onPinPrecision(layer.index, "W8A8")}
                  className="flex items-center gap-1 rounded-md border border-[#3ee6a8]/40 bg-[#081f1a] px-2 py-0.5 font-mono text-[9.5px] font-medium text-[#3ee6a8] transition-colors hover:border-[#3ee6a8]"
                >
                  <Pin className="size-2.5" aria-hidden />
                  Pin W8A8
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
