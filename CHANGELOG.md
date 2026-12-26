# Changelog

All notable changes to **BitLens** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and schema/package versions align with semantic versioning.

## [Unreleased] — Schema v1.1.0 & Security Hardening

### Security
- **ONNX external-data traversal guard (`profiler.py`, `pyproject.toml`):** Raised minimum `onnx` dependency to `>= 1.21.0` (`requires-python >= 3.10`) and replaced single-step `onnx.load()` with two-phase validated loading (`load_external_data=False`, validating all graph/subgraph external tensor locations and symlinks stay strictly inside the model directory prior to loading external blobs).
- **Standalone HTML report DOM XSS elimination (`html_bundler.py`):** Replaced `tr.innerHTML` and legend `innerHTML` string concatenation with `document.createElement` + `textContent`, escaped `<`/`>`/`&`/`\u2028`/`\u2029` inside embedded JSON payloads, validated `target_id` through `get_target`, and HTML-escaped static attribute/text substitutions.
- **Exporter string & filename safety (`config_export.py`, `config-generators.ts`):** Escaped comments/docstrings and switched Python string literal emission to `repr()` / `JSON.stringify()` with sanitized output filename stems.
- **Safe calibration loader (`cli.py`):** Added `--calibration-data` for `.npy`/`.npz` arrays loaded strictly with `allow_pickle=False`.
- **Upload validation (`ProfileDropzone.tsx`, `upload-validation.ts`, `bitlens-schema.ts`):** Enforced 0-byte and 50 MB upload limits plus strict enum, `shape`, unique non-negative layer index, and non-negativity checks in both TypeScript and Python loaders.

### Fixed
- **TFLite Micro exporter (`config_export.py`, `config-generators.ts`, `ConfigExporterModal.tsx`):** Separated the pure Python conversion script from the companion `_arena.h` CMSIS-NN C header, calculated arena SRAM across the actual mixed-precision `plan` (instead of a single default precision), aligned Python/TS arena formulas, and rejected unsupported precision strings with `ValueError` instead of silent fallback.
- **ONNX Runtime exporter (`config_export.py`, `config-generators.ts`):** Fixed `quantize_static()` export to implement a `CalibrationDataReader` (`BitLensCalibrationReader`) and added `resolve_ort_nodes_to_exclude()` to map BitLens layer names to ONNX graph node names with explicit mismatch errors.
- **Canonical precision modes (`W8A8`, `W4A8`, `W4A4`):** Upgraded schema to `1.1.0` distinguishing `W4A8` (4-bit weights, 8-bit activations & 8-bit SRAM) from `W4A4` (4-bit weights & 4-bit activations/SRAM) and `W8A8` across Python, TypeScript UI, Pareto solver, memory planner, exporters, and preloaded profiles, while preserving automatic `1.0.0` (`INT8`/`INT4`) profile migration.
- **Asymmetric quantization range (`quant_math.py`, `TensorHistogramCanvas.tsx`, `html_bundler.py`):** Extended asymmetric calibration bounds to `[min(lo, 0.0), max(hi, 0.0)]` so `0.0` remains exact, and rejected `NaN`/`Inf` tensors cleanly.
- **ONNX importer (`profiler.py`):** Fixed 4D `BatchNormalization` parameter broadcasting (`[1, C, 1, 1]`), registered module buffers so `.to(device)` works cleanly, added 1D/2D/3D `Conv` & pooling support (including `groups > 1` input channels and asymmetric `F.pad`), and honored node `epsilon`.
- **Profiler & solver edge cases (`quant_math.py`, `profiler.py`, `pareto-optimizer.ts`):** Made `excess_kurtosis` scale-invariant, fixed `ConvTranspose*` axis-1 output channel & MAC accounting, accumulated multi-call module FLOPs, added `GroupNorm` (plus opt-in `--include-batchnorm` for `BatchNorm*`), restored `model.training` in `finally`, fixed sparse index lookup in `autoFitToHardware`, and added FP16 dtype boundary adapter hooks in exported `torchao` scripts.
- **CI/CD (`.github/workflows/ci.yml`):** Added top-level `permissions: contents: read`, SHA-pinned GitHub Actions, ONNX/ORT runtime test coverage, Python bytecode compilation checks, and preloaded-profile synchronization checks.

## [1.0.0] — Initial Release
- Single-pass PyTorch forward-hook quantization profiler, numpy SQNR/kurtosis/outlier engine, standalone HTML bundler, CLI (`bitlens profile`, `targets`, `demo`, `export-config`), and Next.js static BitLens Studio workbench.
