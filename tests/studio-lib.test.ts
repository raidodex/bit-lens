import test from "node:test";
import assert from "node:assert/strict";

import { PRELOADED_MODELS } from "../src/data/preloaded-profiles";
import { getTarget } from "../src/data/hardware-targets";
import {
  computeBudget,
  isPerTensorWeight,
  layerFlashBytes,
  layerSramBytes,
} from "../src/lib/budget-calculator";
import { autoFitToHardware } from "../src/lib/pareto-optimizer";
import { generateAllConfigs } from "../src/lib/config-generators";
import {
  parseBitLensProfile,
  type BitLensProfile,
  type LayerProfile,
  type PrecisionMode,
} from "../src/types/bitlens-schema";

function makeSyntheticNormLayer(): LayerProfile {
  const bins = Array.from({ length: 129 }, (_, i) => i * 0.01);
  const counts = Array.from({ length: 128 }, (_, i) => (i === 0 ? 32 : 0));
  return {
    index: 0,
    name: "norm",
    moduleType: "LayerNorm",
    paramCount: 32,
    flops: 64,
    weightDist: {
      shape: [32],
      numElements: 32,
      min: 0.9,
      max: 1.1,
      absMax: 1.1,
      mean: 1.0,
      std: 0.05,
      medianAbs: 1.0,
      p99_9: 1.1,
      kurtosis: 0,
      outlierRatio: 1.1,
      histogramBins: bins,
      histogramCounts: counts,
    },
    activationDist: {
      shape: [1, 32],
      numElements: 32,
      min: -1,
      max: 1,
      absMax: 1,
      mean: 0,
      std: 0.5,
      medianAbs: 0.4,
      p99_9: 1,
      kurtosis: 0,
      outlierRatio: 2.5,
      histogramBins: bins,
      histogramCounts: counts,
    },
    metricsByPrecision: {
      FP32: { weightSqnrDb: 80, activationSqnrDb: 80, combinedSqnrDb: 80, flashBytes: 128, workingSramBytes: 256 },
      FP16: { weightSqnrDb: 74, activationSqnrDb: 74, combinedSqnrDb: 74, flashBytes: 64, workingSramBytes: 128 },
      W8A8: { weightSqnrDb: 48, activationSqnrDb: 46, combinedSqnrDb: 46, flashBytes: 36, workingSramBytes: 64 },
      W4A8: { weightSqnrDb: 22, activationSqnrDb: 46, combinedSqnrDb: 22, flashBytes: 20, workingSramBytes: 64 },
      W4A4: { weightSqnrDb: 22, activationSqnrDb: 20, combinedSqnrDb: 20, flashBytes: 20, workingSramBytes: 32 },
    },
    isOutlierSensitive: false,
    recommendedPrecision: "W8A8",
    recommendationNote: "Keep Layer in INT8/FP16",
  };
}

test("1D normalization layers use per-tensor 4B scale and distinct W4A8/W4A4 SRAM", () => {
  const norm = makeSyntheticNormLayer();
  assert.equal(isPerTensorWeight(norm), true);
  assert.equal(layerFlashBytes(norm, "FP32"), 128);
  assert.equal(layerFlashBytes(norm, "FP16"), 64);
  assert.equal(layerFlashBytes(norm, "W8A8"), 36);
  assert.equal(layerFlashBytes(norm, "W4A8"), 20);
  assert.equal(layerFlashBytes(norm, "W4A4"), 20);
  assert.equal(layerSramBytes(norm, "W8A8"), 64);
  assert.equal(layerSramBytes(norm, "W4A8"), 64);
  assert.equal(layerSramBytes(norm, "W4A4"), 32);
});

test("all preloaded benchmark profiles pass strict schema validation & byte parity", () => {
  assert.ok(PRELOADED_MODELS.length >= 3);
  for (const m of PRELOADED_MODELS) {
    const parsed = parseBitLensProfile(m.profile);
    assert.equal(parsed.ok, true, `${m.id}: ${parsed.error}`);
    for (const l of m.profile.layers) {
      assert.equal(layerFlashBytes(l, "W8A8"), l.metricsByPrecision.W8A8.flashBytes);
      assert.equal(layerSramBytes(l, "W8A8"), l.metricsByPrecision.W8A8.workingSramBytes);
      assert.equal(layerFlashBytes(l, "W4A8"), l.metricsByPrecision.W4A8.flashBytes);
      assert.equal(layerSramBytes(l, "W4A8"), l.metricsByPrecision.W4A8.workingSramBytes);
    }
  }
});

test("autoFitToHardware converges deterministically and respects target caps", () => {
  const mobileNet = PRELOADED_MODELS[0].profile;
  const target = getTarget("stm32h7-1mb");
  const r1 = autoFitToHardware(mobileNet, target);
  const r2 = autoFitToHardware(mobileNet, target);

  assert.equal(r1.converged, true);
  assert.ok(r1.finalFlashBytes <= target.maxFlashBytes);
  assert.ok(r1.finalPeakSramBytes <= target.maxSramBytes);
  assert.deepEqual(r1.precisionMap, r2.precisionMap);

  const m4 = getTarget("stm32f4-512k");
  const rM4 = autoFitToHardware(mobileNet, m4);
  for (const l of mobileNet.layers) {
    assert.ok(
      m4.supportedPrecisions.includes(rM4.precisionMap[l.index]),
      `unsupported precision ${rM4.precisionMap[l.index]} on ${m4.id}`,
    );
  }
});

test("config exporters match budget peak SRAM and cover every layer", () => {
  const profile: BitLensProfile = PRELOADED_MODELS[0].profile;
  const target = getTarget("stm32h7-1mb");
  const pMap: Record<number, PrecisionMode> = {};
  for (const l of profile.layers) pMap[l.index] = l.recommendedPrecision;

  const budget = computeBudget(profile, pMap, target);
  const expectedArenaKb = Math.round(
    Math.max(4096, Math.ceil((budget.peakSramBytes * 1.25) / 1024) * 1024) / 1024,
  );

  const configs = generateAllConfigs(profile, pMap, target);
  assert.equal(configs.length, 3);
  const [torchao, ort, tflm] = configs;
  assert.ok(torchao.code.includes("apply_bitlens_plan"));
  assert.ok(ort.code.includes("quantize_static"));
  assert.ok(tflm.companionFiles && tflm.companionFiles[0].code.includes(`#define BITLENS_TENSOR_ARENA_SIZE (${expectedArenaKb} * 1024)`));
});

test("parseBitLensProfile rejects malformed uploads clearly", () => {
  assert.equal(parseBitLensProfile(null).ok, false);
  assert.equal(parseBitLensProfile({ schemaVersion: "0.9.0", layers: [] }).ok, false);
  assert.equal(parseBitLensProfile({ schemaVersion: "1.0.0", modelName: "", layers: [] }).ok, false);
});
