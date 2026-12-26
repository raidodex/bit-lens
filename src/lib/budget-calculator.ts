/**
 * Real-time recalculation of Flash, Peak SRAM and network SQNR.
 *
 * Every value is recomputed live from the profile's per-layer tensors, so
 * toggling a layer's precision pill updates the header HUD, flamegraph,
 * table and exporter instantly without any backend.
 *
 * Memory formulas (identical to `python/bitlens/memory_planner.py`):
 *
 *   Flash_i(bW)  = ceil(P_i * bW / 8) + ScaleOverhead_i(bW)
 *                  ScaleOverhead = bW in {8,4}
 *                    ? (weight ndim <= 1 ? 4 : 4 * C_out)   [per-tensor vs per-channel scales]
 *                    : 0
 *   SRAM_i(bA)   = ceil((E_in_i + E_out_i) * bA / 8)
 *   PeakSRAM     = max_i SRAM_i
 *
 * The schema stores per-mode metrics rather than raw element counts, but the
 * total activation element count is recoverable exactly from the INT8 working
 * set: `ceil(N * 8 / 8) === N` for integer N, so
 * `N_i = metricsByPrecision.INT8.workingSramBytes`. That count is always
 * single-inference: the Python profiler normalizes calibration batches by
 * 1 / B before writing the profile.
 */

import {
  PRECISION_ACTIVATION_BITS,
  PRECISION_WEIGHT_BITS,
  type BitLensProfile,
  type HardwareTargetSpec,
  type LayerProfile,
  type PrecisionMode,
} from "@/types/bitlens-schema";

/** Layer index to selected precision mode. */
export type PrecisionMap = Record<number, PrecisionMode>;

const ceilDiv = (value: number, divisor: number): number =>
  Math.ceil(value / divisor);

/** Output channels of a layer: axis 0 of Conv/Linear weights or axis 1 of ConvTranspose. */
export function layerOutChannels(layer: LayerProfile): number {
  const shape = layer.weightDist.shape;
  if (shape.length === 0) return 0;
  if (layer.moduleType.startsWith("ConvTranspose") && shape.length >= 2) {
    return shape[1];
  }
  return shape[0];
}

/** True for 1D normalization weights (LayerNorm / BN / GN gammas). */
export function isPerTensorWeight(layer: LayerProfile): boolean {
  return layer.weightDist.shape.length <= 1;
}

/** Total activation elements (input + output) of one layer, exact. */
export function layerActivationElements(layer: LayerProfile): number {
  const w8 = layer.metricsByPrecision.W8A8 ?? layer.metricsByPrecision.W4A8;
  return w8 ? w8.workingSramBytes : layer.activationDist.numElements * 2;
}

/** Flash bytes for one layer's weights at the given mode. */
export function layerFlashBytes(layer: LayerProfile, mode: PrecisionMode): number {
  const bits = PRECISION_WEIGHT_BITS[mode];
  const base = ceilDiv(layer.paramCount * bits, 8);
  // 1D normalization weights quantize per-tensor: one 4-byte FP32 scale
  // instead of one per output channel.
  const overhead =
    bits === 8 || bits === 4
      ? isPerTensorWeight(layer)
        ? 4
        : 4 * layerOutChannels(layer)
      : 0;
  return base + overhead;
}

/** Working-set SRAM bytes for one layer at the given activation mode. */
export function layerSramBytes(layer: LayerProfile, mode: PrecisionMode): number {
  const bits = PRECISION_ACTIVATION_BITS[mode];
  return ceilDiv(layerActivationElements(layer) * bits, 8);
}

/** Combined SQNR of a layer under the given mode (from the profile). */
export function layerSqnrDb(layer: LayerProfile, mode: PrecisionMode): number {
  const m = layer.metricsByPrecision[mode];
  return m ? m.combinedSqnrDb : 80;
}

export interface BudgetSummary {
  totalFlashBytes: number;
  fp32FlashBytes: number;
  compressionRatio: number;
  flashWithinBudget: boolean;
  flashUtilization: number;
  peakSramBytes: number;
  peakLayerIndex: number;
  peakLayerName: string;
  sramWithinBudget: boolean;
  sramUtilization: number;
  /** FLOPs-weighted mean combined SQNR across layers at their selected modes. */
  networkSqnrDb: number;
  modeCounts: Record<PrecisionMode, number>;
}

/** Aggregate the full budget for a profile under a precision map. */
export function computeBudget(
  profile: BitLensProfile,
  precisionMap: PrecisionMap,
  target: HardwareTargetSpec,
): BudgetSummary {
  let totalFlash = 0;
  let fp32Flash = 0;
  let peakSram = 0;
  let peakIndex = -1;
  let peakName = "";
  let sqnrWeighted = 0;
  let flopTotal = 0;
  const modeCounts: Record<PrecisionMode, number> = {
    FP32: 0,
    FP16: 0,
    W8A8: 0,
    W4A8: 0,
    W4A4: 0,
  };

  for (const layer of profile.layers) {
    const mode = precisionMap[layer.index] ?? "W8A8";
    modeCounts[mode] += 1;
    totalFlash += layerFlashBytes(layer, mode);
    fp32Flash += layerFlashBytes(layer, "FP32");
    const sram = layerSramBytes(layer, mode);
    if (sram > peakSram) {
      peakSram = sram;
      peakIndex = layer.index;
      peakName = layer.name;
    }
    const weight = Math.max(layer.flops, 1);
    sqnrWeighted += layerSqnrDb(layer, mode) * weight;
    flopTotal += weight;
  }

  return {
    totalFlashBytes: totalFlash,
    fp32FlashBytes: fp32Flash,
    compressionRatio: totalFlash > 0 ? fp32Flash / totalFlash : 1,
    flashWithinBudget: totalFlash <= target.maxFlashBytes,
    flashUtilization: totalFlash / target.maxFlashBytes,
    peakSramBytes: peakSram,
    peakLayerIndex: peakIndex,
    peakLayerName: peakName,
    sramWithinBudget: peakSram <= target.maxSramBytes,
    sramUtilization: peakSram / target.maxSramBytes,
    networkSqnrDb: flopTotal > 0 ? sqnrWeighted / flopTotal : 80,
    modeCounts,
  };
}

// ---------------------------------------------------------------------------
// Formatting helpers (DevTools telemetry style)
// ---------------------------------------------------------------------------

/** Adaptive byte formatting: 812 B / 48.2 KB / 1.86 MB. */
export function fmtBytes(bytes: number): string {
  if (!Number.isFinite(bytes)) return "-";
  const abs = Math.abs(bytes);
  if (abs < 1024) return `${Math.round(bytes)} B`;
  if (abs < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/** SQNR in dB with one decimal. */
export function fmtDb(db: number): string {
  if (!Number.isFinite(db)) return "-";
  return `${db.toFixed(1)} dB`;
}

/** Compact integer formatting: 1,885,944. */
export function fmtInt(value: number): string {
  return Math.round(value).toLocaleString("en-US");
}

/** Compact parameter / FLOP counts: 1.89M / 3.63G. */
export function fmtCompact(value: number): string {
  const abs = Math.abs(value);
  if (abs >= 1e9) return `${(value / 1e9).toFixed(2)}G`;
  if (abs >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
  if (abs >= 1e3) return `${(value / 1e3).toFixed(1)}K`;
  return `${Math.round(value)}`;
}

/** Percentage with one decimal. */
export function fmtPct(ratio: number): string {
  return `${(ratio * 100).toFixed(1)}%`;
}

/** SQNR health band: emerald >= 30, amber 20-30, rose < 20. */
export function sqnrBand(db: number): "excellent" | "good" | "risk" {
  if (db >= 30) return "excellent";
  if (db >= 20) return "good";
  return "risk";
}

/** Tailwind class bundles for each SQNR band. */
export const SQNR_BAND_CLASSES: Record<"excellent" | "good" | "risk", string> = {
  excellent: "text-emerald-400",
  good: "text-amber-400",
  risk: "text-rose-400",
};

/** Consistent per-mode accent classes across the whole studio. */
export const PRECISION_CLASSES: Record<PrecisionMode, { pill: string; dot: string; text: string }> = {
  FP32: {
    pill: "bg-slate-700 text-slate-200 border-slate-600",
    dot: "bg-slate-400",
    text: "text-slate-300",
  },
  FP16: {
    pill: "bg-cyan-950 text-cyan-300 border-cyan-800",
    dot: "bg-cyan-400",
    text: "text-cyan-300",
  },
  W8A8: {
    pill: "bg-emerald-950 text-emerald-300 border-emerald-800",
    dot: "bg-emerald-400",
    text: "text-emerald-300",
  },
  W4A8: {
    pill: "bg-violet-950 text-violet-300 border-violet-700",
    dot: "bg-violet-400",
    text: "text-violet-300",
  },
  W4A4: {
    pill: "bg-amber-950 text-amber-300 border-amber-800",
    dot: "bg-amber-400",
    text: "text-amber-300",
  },
};
