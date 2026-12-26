import test from "node:test";
import assert from "node:assert/strict";

import { PRELOADED_MODELS } from "../src/data/preloaded-profiles";
import { getTarget } from "../src/data/hardware-targets";
import { generateAllConfigs } from "../src/lib/config-generators";
import { autoFitToHardware } from "../src/lib/pareto-optimizer";
import { parseBitLensProfile, type BitLensProfile } from "../src/types/bitlens-schema";
import { parseProfileJsonText, validateProfileFile } from "../src/lib/upload-validation";

test("TFLite Micro TS generator keeps Python pure and emits companion C header", () => {
  const profile = PRELOADED_MODELS[0].profile;
  const target = getTarget("stm32h7-1mb");
  const pMap: Record<number, "FP32" | "FP16" | "W8A8" | "W4A8" | "W4A4"> = {};
  for (const l of profile.layers) {
    pMap[l.index] = l.recommendedPrecision;
  }
  const configs = generateAllConfigs(profile, pMap, target);
  const tflm = configs.find((c) => c.runtime === "tflitemicro");
  assert.ok(tflm);
  assert.ok(!tflm.code.includes("static unsigned char bitlens_tensor_arena"));
  assert.ok(tflm.companionFiles && tflm.companionFiles.length >= 1);
  assert.ok(tflm.companionFiles[0].code.includes("static unsigned char bitlens_tensor_arena"));
  for (const token of [
    "#ifndef BITLENS_ALIGN16",
    "_Alignas(16)",
    "alignas(16)",
    "__attribute__((aligned(16)))",
    "__declspec(align(16))",
    'error "Unsupported compiler',
  ]) {
    assert.ok(tflm.companionFiles[0].code.includes(token), `missing ${token} in C header`);
  }
});

test("ORT TS generator uses CalibrationDataReader instead of invalid calibration_data", () => {
  const profile = PRELOADED_MODELS[0].profile;
  const target = getTarget("stm32h7-1mb");
  const configs = generateAllConfigs(profile, {}, target);
  const ort = configs.find((c) => c.runtime === "onnxruntime");
  assert.ok(ort);
  assert.ok(ort.code.includes("calibration_data_reader="));
  assert.ok(!ort.code.includes("calibration_data=["));
});

test("autoFitToHardware handles sparse non-zero-based layer indices cleanly", () => {
  const base = PRELOADED_MODELS[0].profile;
  const sparse: BitLensProfile = {
    ...base,
    layers: [
      { ...base.layers[0], index: 10 },
      { ...base.layers[1], index: 25 },
    ],
  };
  const target = getTarget("stm32f4-512k");
  const res = autoFitToHardware(sparse, target);
  assert.ok(10 in res.precisionMap);
  assert.ok(25 in res.precisionMap);
});

test("parseBitLensProfile rejects negative stats or invalid enum values", () => {
  const base = structuredClone(PRELOADED_MODELS[0].profile) as unknown as Record<string, unknown>;
  const layers = base.layers as Record<string, unknown>[];
  layers[0].paramCount = -5;
  assert.equal(parseBitLensProfile(base).ok, false);
});

test("upload validation enforces empty/oversized caps and invalid JSON", () => {
  assert.ok(validateProfileFile({ name: "empty.bitlens.json", size: 0 })?.includes("empty"));
  assert.ok(
    validateProfileFile({ name: "huge.bitlens.json", size: 60 * 1024 * 1024 })?.includes("50 MB"),
  );
  assert.equal(validateProfileFile({ name: "ok.bitlens.json", size: 2048 }), null);
  assert.equal(parseProfileJsonText("").ok, false);
  assert.equal(parseProfileJsonText("{bad json").ok, false);
});

test("parseBitLensProfile upgrades legacy v1.0.0 INT8/INT4 profiles seamlessly", () => {
  const modern = structuredClone(PRELOADED_MODELS[0].profile);
  const legacyLayer = {
    ...modern.layers[0],
    recommendedPrecision: "INT4",
    metricsByPrecision: {
      FP32: modern.layers[0].metricsByPrecision.FP32,
      FP16: modern.layers[0].metricsByPrecision.FP16,
      INT8: modern.layers[0].metricsByPrecision.W8A8,
      INT4: modern.layers[0].metricsByPrecision.W4A4,
    },
  };
  const legacyDoc = {
    ...modern,
    schemaVersion: "1.0.0",
    layers: [legacyLayer],
  };
  const parsed = parseBitLensProfile(legacyDoc);
  assert.equal(parsed.ok, true, parsed.error ?? "legacy parse failed");
  assert.equal(parsed.profile?.layers[0].recommendedPrecision, "W4A4");
  assert.ok(parsed.profile?.layers[0].metricsByPrecision.W4A8);
});

test("TorchAO TS generator toggles INCLUDE_BATCHNORM based on profiled layers", () => {
  const base = structuredClone(PRELOADED_MODELS[0].profile);
  const target = getTarget("stm32h7-1mb");
  const withoutBn = generateAllConfigs(base, {}, target).find((c) => c.runtime === "torchao");
  assert.ok(withoutBn);
  assert.ok(withoutBn.code.includes("INCLUDE_BATCHNORM = False"));

  base.layers[0] = { ...base.layers[0], name: "stem.1", moduleType: "BatchNorm2d" };
  const withBn = generateAllConfigs(base, {}, target).find((c) => c.runtime === "torchao");
  assert.ok(withBn);
  assert.ok(withBn.code.includes("INCLUDE_BATCHNORM = True"));
});

test("Python and TypeScript TFLite Micro arena parity on equivalent layer budgets", () => {
  const base = structuredClone(PRELOADED_MODELS[0].profile);
  const synLayer = {
    ...base.layers[0],
    index: 0,
    name: "layer0",
    metricsByPrecision: {
      FP32: { weightSqnrDb: 80, activationSqnrDb: 80, combinedSqnrDb: 80, flashBytes: 128, workingSramBytes: 4096 },
      FP16: { weightSqnrDb: 70, activationSqnrDb: 70, combinedSqnrDb: 70, flashBytes: 64, workingSramBytes: 2048 },
      W8A8: { weightSqnrDb: 48, activationSqnrDb: 46, combinedSqnrDb: 46, flashBytes: 36, workingSramBytes: 1024 },
      W4A8: { weightSqnrDb: 24, activationSqnrDb: 46, combinedSqnrDb: 24, flashBytes: 20, workingSramBytes: 1024 },
      W4A4: { weightSqnrDb: 24, activationSqnrDb: 20, combinedSqnrDb: 20, flashBytes: 20, workingSramBytes: 512 },
    },
  };
  const doc: BitLensProfile = { ...base, modelName: "Toy", layers: [synLayer] };
  const target = getTarget("stm32h7-1mb");

  const fp32Tflm = generateAllConfigs(doc, { 0: "FP32" }, target).find((c) => c.runtime === "tflitemicro")!;
  const w4a4Tflm = generateAllConfigs(doc, { 0: "W4A4" }, target).find((c) => c.runtime === "tflitemicro")!;
  assert.ok(fp32Tflm.code.includes("BITLENS_TENSOR_ARENA_BYTES = 5120"));
  assert.ok(fp32Tflm.companionFiles![0].code.includes("#define BITLENS_TENSOR_ARENA_SIZE (5 * 1024)"));
  assert.ok(w4a4Tflm.code.includes("BITLENS_TENSOR_ARENA_BYTES = 4096"));
  assert.ok(w4a4Tflm.companionFiles![0].code.includes("#define BITLENS_TENSOR_ARENA_SIZE (4 * 1024)"));
});

