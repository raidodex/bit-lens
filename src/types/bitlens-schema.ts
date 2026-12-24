/**
 * Strict TypeScript interfaces for `.bitlens.json` profiles (schema 1.0.0).
 *
 * This is the single data contract shared with the Python package
 * (`python/bitlens/schema.py` serializes to exactly these keys). Any field
 * added here must be mirrored there and vice versa.
 */

export type PrecisionMode = "FP32" | "FP16" | "INT8" | "INT4";

export const PRECISION_MODES: PrecisionMode[] = ["FP32", "FP16", "INT8", "INT4"];

/** Bit-width of each precision mode, used by every memory formula. */
export const PRECISION_BITS: Record<PrecisionMode, number> = {
  FP32: 32,
  FP16: 16,
  INT8: 8,
  INT4: 4,
};

export interface PrecisionMetrics {
  weightSqnrDb: number;
  activationSqnrDb: number;
  combinedSqnrDb: number;
  flashBytes: number;
  workingSramBytes: number;
}

export interface TensorDistribution {
  shape: number[];
  numElements: number;
  min: number;
  max: number;
  absMax: number;
  mean: number;
  std: number;
  medianAbs: number;
  /** 99.9th percentile of |x| (robust absmax bound, upper clip bound). */
  p99_9: number;
  /**
   * 0.1st percentile of the signed values (lower clip bound). Optional for
   * backward compatibility with profiles written before the field existed;
   * renderers fall back to the legacy symmetric bound.
   */
  p00_1?: number;
  kurtosis: number;
  outlierRatio: number;
  histogramBins: number[]; // length 129 (bin edges)
  histogramCounts: number[]; // length 128 (bin frequencies)
}

export interface LayerProfile {
  index: number;
  name: string; // e.g. "features.0.conv"
  moduleType: string; // e.g. "Conv2d", "Linear", "LayerNorm"
  paramCount: number;
  flops: number;
  weightDist: TensorDistribution;
  activationDist: TensorDistribution;
  metricsByPrecision: Record<PrecisionMode, PrecisionMetrics>;
  isOutlierSensitive: boolean;
  recommendedPrecision: PrecisionMode;
  recommendationNote: string;
}

export interface HardwareTargetSpec {
  id: string; // e.g. "stm32h7-1mb"
  name: string; // e.g. "STM32H743 (Cortex-M7)"
  maxFlashBytes: number; // e.g. 2097152 (2 MB)
  maxSramBytes: number; // e.g. 1048576 (1 MB)
  supportedPrecisions: PrecisionMode[];
}

export interface BitLensProfile {
  schemaVersion: "1.0.0";
  modelName: string;
  timestamp: string;
  inputShape: number[];
  totalParams: number;
  totalFlops: number;
  defaultHardwareTarget: string;
  layers: LayerProfile[];
}

// ---------------------------------------------------------------------------
// Validation for uploaded profiles (no external schema dependency)
// ---------------------------------------------------------------------------

export interface ProfileParseResult {
  ok: boolean;
  profile?: BitLensProfile;
  error?: string;
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function checkDist(raw: unknown, where: string, errors: string[]): void {
  if (typeof raw !== "object" || raw === null) {
    errors.push(`${where}: missing distribution object`);
    return;
  }
  const d = raw as Record<string, unknown>;
  for (const key of ["min", "max", "absMax", "mean", "std", "medianAbs", "p99_9", "kurtosis", "outlierRatio"]) {
    if (!isFiniteNumber(d[key])) errors.push(`${where}.${key}: expected a finite number`);
  }
  // p00_1 is additive and optional: profiles from older bitlens releases
  // still validate and render with the legacy clip bound.
  if (d.p00_1 !== undefined && !isFiniteNumber(d.p00_1)) {
    errors.push(`${where}.p00_1: expected a finite number`);
  }
  if (!Array.isArray(d.histogramBins) || d.histogramBins.length !== 129) {
    errors.push(`${where}.histogramBins: expected 129 bin edges`);
  }
  if (!Array.isArray(d.histogramCounts) || d.histogramCounts.length !== 128) {
    errors.push(`${where}.histogramCounts: expected 128 bin frequencies`);
  }
}

/**
 * Validate an unknown JSON payload as a BitLensProfile. Returns a typed
 * profile on success or a human-readable error list for the dropzone UI.
 */
export function parseBitLensProfile(raw: unknown): ProfileParseResult {
  const errors: string[] = [];
  if (typeof raw !== "object" || raw === null) {
    return { ok: false, error: "The file does not contain a JSON object." };
  }
  const doc = raw as Record<string, unknown>;
  if (doc.schemaVersion !== "1.0.0") {
    return {
      ok: false,
      error: `schemaVersion ${String(doc.schemaVersion)} is not supported (expected 1.0.0).`,
    };
  }
  if (typeof doc.modelName !== "string" || doc.modelName.length === 0) {
    errors.push("modelName: expected a non-empty string");
  }
  if (!Array.isArray(doc.layers) || doc.layers.length === 0) {
    return { ok: false, error: "The profile contains no layers." };
  }
  doc.layers.forEach((layerRaw: unknown, i: number) => {
    if (errors.length > 8) return; // keep the message list short
    const where = `layers[${i}]`;
    if (typeof layerRaw !== "object" || layerRaw === null) {
      errors.push(`${where}: not an object`);
      return;
    }
    const layer = layerRaw as Record<string, unknown>;
    if (typeof layer.name !== "string") errors.push(`${where}.name: expected a string`);
    if (typeof layer.moduleType !== "string") errors.push(`${where}.moduleType: expected a string`);
    for (const key of ["index", "paramCount", "flops"]) {
      if (typeof layer[key] !== "number") errors.push(`${where}.${key}: expected a number`);
    }
    const metrics = layer.metricsByPrecision as Record<string, unknown> | undefined;
    if (typeof metrics !== "object" || metrics === null) {
      errors.push(`${where}.metricsByPrecision: missing`);
    } else {
      for (const mode of PRECISION_MODES) {
        const m = metrics[mode] as Record<string, unknown> | undefined;
        if (typeof m !== "object" || m === null) {
          errors.push(`${where}.metricsByPrecision.${mode}: missing`);
          continue;
        }
        for (const key of ["weightSqnrDb", "activationSqnrDb", "combinedSqnrDb"]) {
          if (!isFiniteNumber(m[key])) errors.push(`${where}.metricsByPrecision.${mode}.${key}: expected a number`);
        }
        for (const key of ["flashBytes", "workingSramBytes"]) {
          if (typeof m[key] !== "number") errors.push(`${where}.metricsByPrecision.${mode}.${key}: expected a number`);
        }
      }
    }
    checkDist(layer.weightDist, `${where}.weightDist`, errors);
    checkDist(layer.activationDist, `${where}.activationDist`, errors);
  });
  if (errors.length > 0) {
    return { ok: false, error: `Invalid profile: ${errors.slice(0, 5).join("; ")}` };
  }
  return { ok: true, profile: raw as BitLensProfile };
}
