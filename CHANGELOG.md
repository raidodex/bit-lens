# Changelog

All notable changes to **BitLens** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), with package/app version (`1.0.0`) and `.bitlens.json` profile schema version (`1.1.0`) tracked independently.

## [Unreleased]

## [1.0.0] — 2026-12-27

Initial public `v1.0.0` release preparation (`package = 1.0.0`, `.bitlens.json` schema `1.1.0`).

### Core Functionality
- **PyTorch & ONNX Profiling:** Single-pass forward-hook quantization profiler (`bitlens profile`, `bitlens demo`) with `.pt`/`.pth` and `.onnx` model ingestion (1D/2D/3D Conv, ConvTranspose, Linear, LayerNorm, GroupNorm, pooling, BatchNormalization folding/broadcasting, and opt-in `--include-batchnorm`).
- **Quantization & SQNR Evaluation:** Per-channel symmetric weight simulation, zero-including asymmetric per-tensor activation simulation, scale-invariant excess kurtosis, outlier ratio flagging, and explicit `FP32`, `FP16`, `W8A8`, `W4A8`, and `W4A4` precision workflows (with backward-compatible `1.0.0` `INT8`/`INT4` profile migration).
- **MCU Flash & Peak SRAM Planning:** Exact per-channel/per-tensor weight scale accounting, single-inference liveness Peak SRAM estimation, built-in STM32F4, STM32H7, ESP32-S3, Raspberry Pi Zero 2W, and Jetson Orin Nano presets, and a greedy Pareto budget optimizer (`autoFitToHardware`).
- **Runtime Configuration Exporters:** Python CLI (`bitlens export-config`) and matching browser-studio exporters for **TFLite Micro** (pure-Python conversion script paired with companion CMSIS-NN `_arena.h` C header), **ONNX Runtime** (`quantize_static` with `BitLensCalibrationReader` and validated node exclusions), and **TorchAO** (mixed-precision `quantize_` plans with FP16 boundary dtype adapter hooks).
- **Browser-Based Studio & Standalone HTML Reports:** Zero-backend Next.js static BitLens Studio (`Header HUD`, `Layer Flamegraph`, `Deep Tensor Inspector`, `Outlier Radar`, `Mixed-Precision Sandbox`, `Auto-Fit`, and `1-Click Export`) plus self-contained offline HTML reports (`html_bundler.py`).

### Security & Reliability
- **ONNX External-Data Validation & Staging Hardening (`onnx >= 1.21.0`, `requires-python >= 3.10`):** Reads protobufs from identity-checked descriptors (`O_NOFOLLOW` where OS-supported), inspects external-data paths and metadata recursively across `GraphProto`, nested subgraphs, sparse initializers/attributes, and `FunctionProto` definitions, rejects traversal/drive/UNC/backslash/symlink escapes, and copies validated blobs into a private temporary directory before loading external weights. Residual Windows reparse-point filesystem race assumptions remain documented in [SECURITY.md](SECURITY.md).
- **Checkpoint & Calibration Safety Guards:** Defaults `torch.load` to `weights_only=True` on `.pt`/`.pth`/`.ckpt` files unless `--trust-pickle` is explicitly passed, and loads `.npy`/`.npz` calibration batches (`--calibration-data`) strictly with `allow_pickle=False` plus finite/shape validation.
- **Standalone HTML Report Hardening:** Eliminated DOM XSS sinks by constructing tables and legends via `document.createElement` / `textContent`, escaping embedded JSON (`<`, `>`, `&`, `\u2028`, `\u2029`), fixing `#m-target` resolution against the target allowlist, and aligning table columns to `SQNR W8A8`, `SQNR W4A8`, `SQNR W4A4`, and `flash W8A8`.
- **TorchAO BatchNorm Plan Coverage & Manual Plan-Key Scope:** Synchronized Python and TypeScript TorchAO exporters (`INCLUDE_BATCHNORM`) with profiled layers so default profiles (`include_batchnorm=False`) exclude BatchNorm cleanly while explicit BatchNorm profiling and missing core layer checks retain strict `RuntimeError` validation. Documented that manually supplied `plan` dictionary keys absent from `profile.layers` (including misspelled layer names and unprofiled `BatchNorm*` entries when `include_batchnorm=False`) are silently ignored by `_resolve_plan()` rather than raising, so mismatched layers fall back to `default_precision` and unprofiled BatchNorm stays excluded.
- **TFLite Micro Companion Header & Alignment Portability:** Paired `COMPANION_HEADER` directly with requested nested/custom output filenames (`<stem>_arena.h`) and added cross-compiler `BITLENS_ALIGN16` 16-byte alignment macros covering C11 (`_Alignas(16)`), C++11 (`alignas(16)`), GCC/Clang, and MSVC (failing explicitly with `#error` on unsupported compilers; native C11/C++11/GNU99 compilation tested via Clang 22.1.8, while native MSVC CRT linking remains unverified locally due to absent Windows SDK CRT headers).
- **Upload Validation, Packaging & CI:** Enforced 0-byte and 50 MB upload limits plus strict schema validation; updated Python packaging metadata (`[project.readme]`, PEP 639 MIT `license` / `license-files = ["LICENSE"]` with the full MIT license text bundled into both wheel and sdist, `[test,ort]` extras) verified with clean `sdist` and `wheel` builds; hardened GitHub Actions (`permissions: contents: read`, SHA-pinned actions, `Next.js Studio`, `Python 3.11`/`3.12`, and dedicated zero-skip `TorchAO E2E Verification`).
