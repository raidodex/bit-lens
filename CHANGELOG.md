# Changelog

All notable changes to **BitLens** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), with package/app version (`1.0.0`) and `.bitlens.json` profile schema version (`1.1.0`) tracked independently.

## [Unreleased] — Package 1.0.0 / Schema v1.1.0 & Security Hardening

### Security
- **ONNX external-data traversal guard (`profiler.py`, `pyproject.toml`):** Raised minimum `onnx` dependency to `>= 1.21.0` (`requires-python >= 3.10`) and replaced single-step `onnx.load()` with two-phase descriptor-validated loading (`onnx.load_from_string()` after identity-checked read, recursive inspection across `GraphProto`, nested subgraphs, sparse initializers, and `FunctionProto` nodes/subgraphs, plus private temporary directory staging prior to `load_external_data_for_model`). Documented residual OS-level Windows reparse-point TOCTOU assumptions in `SECURITY.md`.
- **TorchAO BatchNorm coverage & CI parity (`config_export.py`, `config-generators.ts`):** Derived `INCLUDE_BATCHNORM` from `profile.layers` in both Python and TypeScript TorchAO exporters so default profiles (`include_batchnorm=False`) exclude BatchNorm from `targets` cleanly without masking genuinely missing profiled layers, while `include_batchnorm=True` retains strict coverage validation.
- **Standalone HTML report fixes & DOM XSS elimination (`html_bundler.py`):** Replaced `tr.innerHTML` and legend `innerHTML` string concatenation with `document.createElement` + `textContent`, escaped `<`/`>`/`&`/`\u2028`/`\u2029` inside embedded JSON payloads, fixed the `#m-target` `<b id="m-target"></b>` tag replacement + target allowlist enforcement, and updated table headers to `SQNR W8A8`, `SQNR W4A8`, `SQNR W4A4`, and `flash W8A8`.
- **TFLite Micro companion header & alignment portability (`config_export.py`, `config-generators.ts`):** Paired `COMPANION_HEADER` with the requested `output` stem (`<stem>_arena.h`) and added cross-compiler `BITLENS_ALIGN16` macros supporting C11 `_Alignas(16)`, C++11 `alignas(16)`, GCC/Clang `__attribute__((aligned(16)))`, and MSVC `__declspec(align(16))` (with `#error` on unsupported compilers).
- **Packaging & CI (`.github/workflows/ci.yml`, `pyproject.toml`):** Fixed invalid `[test,onnx]` extra to `[test,ort]`, replaced missing `python/README.md` reference with inline PEP 621 `[project.readme]` metadata verified via `sdist` + `wheel` builds, and added a dedicated `torchao` CI job running `TestTorchaoPlanEndToEnd` with zero skips permitted.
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
