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
  const actInt8 = layer.metricsByPrecision.INT8.activationSqnrDb;
  const stretch = stepInflation(layer);
  if (omega > 20 && actInt8 < 22) {
    return `Activation outlier ratio Omega = ${omega.toFixed(1)}x drops INT8 SQNR to ${fmtDb(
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
  const weightInt4 = layer.metricsByPrecision.INT4.weightSqnrDb;
  if (weightInt4 < 14) {
    return `Weight tails collapse INT4 SQNR to ${fmtDb(
      weightInt4,
    )}; keep weights in INT8 or FP16 and re-run the calibration pass after weight clipping.`;
  }
  return `Flagged sensitive (Omega = ${omega.toFixed(
    1,
  )}x). Standard W8A8 per-channel quantization holds ${fmtDb(
    layer.metricsByPrecision.INT8.combinedSqnrDb,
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
      const actInt8 = layer.metricsByPrecision.INT8.combinedSqnrDb;
      const score = (layer.isOutlierSensitive ? 1000 : 0) + (80 - actInt8);
      return { layer, score };
    });
    scored.sort((a, b) => b.score - a.score);
    // Cap at 8 so a fully flagged ViT-style profile (qkv + fc1 + proj + fc2
    // emergence outliers) fits on the radar; the panel body scrolls.
    return scored.slice(0, 8).map((s) => s.layer);
  }, [profile]);

  return (
    <aside className="flex min-w-0 flex-col rounded-lg border border-slate-800 bg-slate-900/60">
      <div className="flex items-center gap-1.5 border-b border-slate-800 px-3 py-2">
        <Radar className="size-3.5 text-rose-400" aria-hidden />
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Outlier Radar
        </h2>
        <span className="ml-auto font-mono text-[10px] text-slate-600">
          top {fragile.length} fragile
        </span>
      </div>
      <p className="border-b border-slate-800 px-3 py-1.5 font-mono text-[9.5px] text-slate-600">
        thresholds: Omega &gt; 20x rose / kurtosis &gt; 15 amber / flagged layers carry a
        warning glyph
      </p>
      <div className="flex max-h-[520px] flex-col gap-2 overflow-y-auto p-2">
        {fragile.length === 0 && (
          <p className="p-2 text-[11px] text-slate-500">
            No fragile layers detected in this profile.
          </p>
        )}
        {fragile.map((layer) => {
          const omega = layer.activationDist.outlierRatio;
          const kurt = layer.activationDist.kurtosis;
          const int8 = layer.metricsByPrecision.INT8.combinedSqnrDb;
          const int4 = layer.metricsByPrecision.INT4.combinedSqnrDb;
          const selected = layer.index === selectedLayerIndex;
          return (
            <div
              key={layer.index}
              className={`rounded-md border p-2 transition-colors ${
                selected
                  ? "border-cyan-700 bg-cyan-950/40"
                  : "border-slate-800 bg-slate-950/60 hover:border-slate-600"
              }`}
            >
              <button
                type="button"
                onClick={() => onSelectLayer(layer.index)}
                className="block w-full text-left"
              >
                <div className="flex items-center gap-1.5">
                  {layer.isOutlierSensitive && (
                    <TriangleAlert className="size-3 shrink-0 text-rose-400" aria-hidden />
                  )}
                  <span
                    className="truncate font-mono text-[11px] font-semibold text-slate-200"
                    title={layer.name}
                  >
                    {layer.name}
                  </span>
                  <span className="ml-auto shrink-0 font-mono text-[9px] text-slate-600">
                    {layer.moduleType}
                  </span>
                </div>
                <div className="flex flex-wrap gap-1 pt-1.5 font-mono text-[9.5px] tabular-nums">
                  <span className={`rounded px-1 py-0.5 ${omega > 20 ? "bg-rose-950 text-rose-300" : "bg-slate-800 text-slate-400"}`}>
                    Omega {omega.toFixed(1)}x
                  </span>
                  <span className={`rounded px-1 py-0.5 ${kurt > 15 ? "bg-amber-950 text-amber-300" : "bg-slate-800 text-slate-400"}`}>
                    kurt {kurt.toFixed(1)}
                  </span>
                  <span className="rounded bg-slate-800 px-1 py-0.5 text-slate-300">
                    i8 {int8.toFixed(1)} dB
                  </span>
                  <span className="rounded bg-slate-800 px-1 py-0.5 text-slate-400">
                    i4 {int4.toFixed(1)} dB
                  </span>
                </div>
              </button>
              <p className="mt-1.5 border-t border-slate-800/70 pt-1.5 text-[10px] leading-relaxed text-slate-500">
                {diagnostic(layer)}
              </p>
              <div className="flex gap-1.5 pt-2">
                <button
                  type="button"
                  onClick={() => onPinPrecision(layer.index, "FP16")}
                  className="flex items-center gap-1 rounded border border-cyan-800 bg-cyan-950/60 px-1.5 py-0.5 font-mono text-[9.5px] text-cyan-300 transition-colors hover:border-cyan-600"
                >
                  <Pin className="size-2.5" aria-hidden />
                  Pin FP16
                </button>
                <button
                  type="button"
                  onClick={() => onPinPrecision(layer.index, "INT8")}
                  className="flex items-center gap-1 rounded border border-emerald-800 bg-emerald-950/60 px-1.5 py-0.5 font-mono text-[9.5px] text-emerald-300 transition-colors hover:border-emerald-600"
                >
                  <Pin className="size-2.5" aria-hidden />
                  Pin INT8
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
