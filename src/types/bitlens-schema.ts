/**
 * Strict TypeScript interfaces for `.bitlens.json` profiles (schema 1.0.0).
 *
 * This is the single data contract shared with the Python package
 * (`python/bitlens/schema.py` serializes to exactly these keys). Any field
 * added here must be mirrored there and vice versa.
 */

export type PrecisionMode = "FP32" | "FP16" | "W8A8" | "W4A8" | "W4A4";

export const PRECISION_MODES: PrecisionMode[] = ["FP32", "FP16", "W8A8", "W4A8", "W4A4"];

/** Weight bit-width of each precision mode. */
export const PRECISION_WEIGHT_BITS: Record<PrecisionMode, number> = {
  FP32: 32,
  FP16: 16,
  W8A8: 8,
  W4A8: 4,
  W4A4: 4,
};

/** Activation bit-width of each precision mode. */
export const PRECISION_ACTIVATION_BITS: Record<PrecisionMode, number> = {
  FP32: 32,
  FP16: 16,
  W8A8: 8,
  W4A8: 8,
  W4A4: 4,
};

export const PRECISION_BITS: Record<PrecisionMode, number> = PRECISION_WEIGHT_BITS;

export function normalizePrecisionMode(mode: unknown): PrecisionMode | null {
  if (typeof mode !== "string") return null;
  if (mode === "FP32" || mode === "FP16" || mode === "W8A8" || mode === "W4A8" || mode === "W4A4") {
    return mode;
  }
  if (mode === "INT8") return "W8A8";
  if (mode === "INT4") return "W4A4";
  return null;
}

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
  schemaVersion: "1.0.0" | "1.1.0";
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

function isNonNegativeInt(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= 0;
}

function isNonNegativeNumber(v: unknown): v is number {
  return isFiniteNumber(v) && v >= 0;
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
  if (isFiniteNumber(d.min) && isFiniteNumber(d.max) && d.min > d.max) {
    errors.push(`${where}: min (${d.min}) exceeds max (${d.max})`);
  }
  if (isFiniteNumber(d.absMax) && d.absMax < 0) errors.push(`${where}.absMax: expected >= 0`);
  if (isFiniteNumber(d.std) && d.std < 0) errors.push(`${where}.std: expected >= 0`);
  if (isFiniteNumber(d.outlierRatio) && d.outlierRatio < 0) errors.push(`${where}.outlierRatio: expected >= 0`);
  if (!isNonNegativeInt(d.numElements)) errors.push(`${where}.numElements: expected non-negative integer`);
  if (!Array.isArray(d.shape) || d.shape.length === 0 || !d.shape.every((s) => typeof s === "number" && Number.isInteger(s) && s >= 0)) {
    errors.push(`${where}.shape: expected non-empty array of non-negative integers`);
  }
  if (d.p00_1 !== undefined && !isFiniteNumber(d.p00_1)) {
    errors.push(`${where}.p00_1: expected a finite number`);
  }
  if (
    !Array.isArray(d.histogramBins) ||
    d.histogramBins.length !== 129 ||
    !d.histogramBins.every(isFiniteNumber)
  ) {
    errors.push(`${where}.histogramBins: expected 129 finite bin edges`);
  }
  if (
    !Array.isArray(d.histogramCounts) ||
    d.histogramCounts.length !== 128 ||
    !d.histogramCounts.every(isNonNegativeInt)
  ) {
    errors.push(`${where}.histogramCounts: expected 128 non-negative integer frequencies`);
  }
}

function parseMetricsEntry(m: unknown, where: string, errors: string[]): PrecisionMetrics | null {
  if (typeof m !== "object" || m === null) {
    errors.push(`${where}: missing`);
    return null;
  }
  const rec = m as Record<string, unknown>;
  for (const key of ["weightSqnrDb", "activationSqnrDb", "combinedSqnrDb"]) {
    if (!isFiniteNumber(rec[key])) errors.push(`${where}.${key}: expected a finite number`);
  }
  for (const key of ["flashBytes", "workingSramBytes"]) {
    if (!isNonNegativeNumber(rec[key])) errors.push(`${where}.${key}: expected a non-negative number`);
  }
  return rec as unknown as PrecisionMetrics;
}

/**
 * Validate an unknown JSON payload as a BitLensProfile, upgrading legacy
 * v1.0.0 INT8/INT4 keys cleanly into canonical W8A8 / W4A8 / W4A4 modes.
 */
export function parseBitLensProfile(raw: unknown): ProfileParseResult {
  const errors: string[] = [];
  if (typeof raw !== "object" || raw === null) {
    return { ok: false, error: "The file does not contain a JSON object." };
  }
  const doc = raw as Record<string, unknown>;
  if (doc.schemaVersion !== "1.0.0" && doc.schemaVersion !== "1.1.0") {
    return {
      ok: false,
      error: `schemaVersion ${String(doc.schemaVersion)} is not supported (expected 1.0.0 or 1.1.0).`,
    };
  }
  if (typeof doc.modelName !== "string" || doc.modelName.trim().length === 0) {
    errors.push("modelName: expected a non-empty string");
  }
  if (!isNonNegativeNumber(doc.totalParams ?? 0)) {
    errors.push("totalParams: expected non-negative number");
  }
  if (!isNonNegativeNumber(doc.totalFlops ?? 0)) {
    errors.push("totalFlops: expected non-negative number");
  }
  if (!Array.isArray(doc.layers) || doc.layers.length === 0) {
    return { ok: false, error: "The profile contains no layers." };
  }

  const seenIndices = new Set<number>();
  const normalizedLayers: LayerProfile[] = [];

  doc.layers.forEach((layerRaw: unknown, i: number) => {
    if (errors.length > 8) return;
    const where = `layers[${i}]`;
    if (typeof layerRaw !== "object" || layerRaw === null) {
      errors.push(`${where}: not an object`);
      return;
    }
    const layer = layerRaw as Record<string, unknown>;
    if (typeof layer.name !== "string" || layer.name.length === 0) {
      errors.push(`${where}.name: expected a non-empty string`);
    }
    if (typeof layer.moduleType !== "string" || layer.moduleType.length === 0) {
      errors.push(`${where}.moduleType: expected a non-empty string`);
    }
    if (!isNonNegativeInt(layer.index)) {
      errors.push(`${where}.index: expected a non-negative integer`);
    } else if (seenIndices.has(layer.index)) {
      errors.push(`${where}.index: duplicate layer index ${layer.index}`);
    } else {
      seenIndices.add(layer.index);
    }
    for (const key of ["paramCount", "flops"]) {
      if (!isNonNegativeNumber(layer[key])) errors.push(`${where}.${key}: expected a non-negative number`);
    }

    const recNorm = normalizePrecisionMode(layer.recommendedPrecision);
    if (!recNorm) {
      errors.push(`${where}.recommendedPrecision: unsupported mode ${String(layer.recommendedPrecision)}`);
    }

    const rawMetrics = layer.metricsByPrecision as Record<string, unknown> | undefined;
    const normalizedMetrics: Partial<Record<PrecisionMode, PrecisionMetrics>> = {};
    if (typeof rawMetrics !== "object" || rawMetrics === null) {
      errors.push(`${where}.metricsByPrecision: missing`);
    } else if (rawMetrics.W8A8 !== undefined && rawMetrics.W4A8 !== undefined && rawMetrics.W4A4 !== undefined) {
      for (const mode of PRECISION_MODES) {
        const parsed = parseMetricsEntry(rawMetrics[mode], `${where}.metricsByPrecision.${mode}`, errors);
        if (parsed) normalizedMetrics[mode] = parsed;
      }
    } else {
      // Legacy v1.0.0 schema upgrade: INT8 -> W8A8, INT4 -> W4A4, synthesize W4A8
      const fp32 = parseMetricsEntry(rawMetrics.FP32, `${where}.metricsByPrecision.FP32`, errors);
      const fp16 = parseMetricsEntry(rawMetrics.FP16, `${where}.metricsByPrecision.FP16`, errors);
      const m8 = parseMetricsEntry(rawMetrics.W8A8 ?? rawMetrics.INT8, `${where}.metricsByPrecision.INT8`, errors);
      const m4 = parseMetricsEntry(rawMetrics.W4A4 ?? rawMetrics.INT4, `${where}.metricsByPrecision.INT4`, errors);
      if (fp32 && fp16 && m8 && m4) {
        normalizedMetrics.FP32 = fp32;
        normalizedMetrics.FP16 = fp16;
        normalizedMetrics.W8A8 = m8;
        normalizedMetrics.W4A4 = m4;
        normalizedMetrics.W4A8 = {
          weightSqnrDb: m4.weightSqnrDb,
          activationSqnrDb: m8.activationSqnrDb,
          combinedSqnrDb: Math.min(m4.weightSqnrDb, m8.activationSqnrDb),
          flashBytes: m4.flashBytes,
          workingSramBytes: m8.workingSramBytes,
        };
      }
    }
    checkDist(layer.weightDist, `${where}.weightDist`, errors);
    checkDist(layer.activationDist, `${where}.activationDist`, errors);

    if (errors.length === 0 && recNorm) {
      normalizedLayers.push({
        ...(layer as unknown as LayerProfile),
        recommendedPrecision: recNorm,
        metricsByPrecision: normalizedMetrics as Record<PrecisionMode, PrecisionMetrics>,
      });
    }
  });

  if (errors.length > 0) {
    return { ok: false, error: `Invalid profile: ${errors.slice(0, 5).join("; ")}` };
  }
  return {
    ok: true,
    profile: {
      ...(doc as unknown as BitLensProfile),
      layers: normalizedLayers,
    },
  };
}
