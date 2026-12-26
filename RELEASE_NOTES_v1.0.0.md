# BitLens v1.0.0 Release Notes

**Release Version:** `1.0.0` (Git tag target: `v1.0.0`)  
**Profile Schema Version:** `1.1.0` (with automatic upgrade for legacy `1.0.0` `.bitlens.json` profiles)  
**Repository:** https://github.com/raidodex/bit-lens  
**Live Browser Studio:** https://bit-lens-v1.vercel.app/  
**Studio Home:** [Raido Dex](https://raidodex.vercel.app/)

---

## 1. What is BitLens?

BitLens is a quantization profiling and embedded memory-planning toolkit built around two parts:

1. **Python Profiler & CLI (`bitlens`):** Attaches non-intrusive PyTorch forward hooks (or converts an ONNX graph to an equivalent PyTorch module) in a single calibration pass, computing weight and activation distributions, per-layer SQNR estimates, outlier flags, and MCU Flash / Peak Activation SRAM footprints.
2. **Zero-Backend Browser Studio:** A static Next.js web application for inspecting `.bitlens.json` reports locally in the browser (no network upload), tuning per-layer precisions (`FP32`, `FP16`, `W8A8`, `W4A8`, `W4A4`), auto-fitting hardware targets, and exporting runtime configurations.

---

## 2. Main Capabilities

- **Single-Pass PyTorch & ONNX Profiling:** Hooks `Conv1d`/`2d`/`3d`, `ConvTranspose1d`/`2d`/`3d`, `Linear`, `LayerNorm`, `GroupNorm`, and opt-in `BatchNorm1d`/`2d`/`3d` (`--include-batchnorm`), recording per-sample FLOPs, single-inference `workingSramBytes`, and calibrated 128-bin histograms.
- **Canonical Precision Modes (`W8A8`, `W4A8`, `W4A4`, `FP16`, `FP32`):** Separates 4-bit-weight / 8-bit-activation quantization (`W4A8`, 8-bit SRAM) from full 4-bit quantization (`W4A4`, 4-bit SRAM), uses zero-including `[min(lo, 0), max(hi, 0)]` asymmetric activation calibration, and preserves scale-invariant excess kurtosis and post-ReLU outlier detection.
- **MCU Flash & Peak SRAM Planner:** Evaluates models against STM32F4 (`512 KB` / `128 KB`), STM32H7 (`2 MB` / `1 MB`), ESP32-S3 (`8 MB` / `512 KB`), Raspberry Pi Zero 2W (`64 MB` / `16 MB`), and Jetson Orin Nano (`256 MB` / `64 MB`) target presets with greedy sensitivity-aware optimization.
- **Production Config Exporters (Python CLI & Browser Studio):**
  - **TorchAO:** Generates mixed-precision `quantize_` plans with FP16 boundary dtype adapter hooks and automatic `INCLUDE_BATCHNORM` handling synchronized with profiled layers.
  - **ONNX Runtime:** Generates `quantize_static` QDQ scripts with a `BitLensCalibrationReader` implementation and validated node exclusion mapping (`resolve_ort_nodes_to_exclude`).
  - **TFLite Micro:** Emits a pure-Python conversion script paired with a companion `_arena.h` CMSIS-NN C header containing portable 16-byte alignment macros (`BITLENS_ALIGN16`) sized from the active mixed-precision Peak SRAM solve.
- **Self-Contained Offline HTML Reports:** Single-file HTML reports (`bitlens profile --html` / `write_standalone_html`) built with DOM-safe rendering (`createElement` / `textContent`), escaped embedded JSON, and allowlist-validated hardware target headers.

---

## 3. Installation & Quickstart

### Installation Source

Install the Python package (`1.0.0`, Python `>= 3.10`) from the `v1.0.0` GitHub source or release artifacts:

```bash
pip install "git+https://github.com/raidodex/bit-lens.git@v1.0.0#subdirectory=python"
```

For development and ONNX Runtime tests from a cloned repository:

```bash
pip install -e "./python[test,ort]"
```

Optionally install `torchao` (`0.18.0` verified with `torch >= 2.6, < 2.16` CPU) if executing generated TorchAO plans locally.

### Verified Quickstart Commands

```bash
# Profile the built-in demonstration ConvNet and emit JSON + standalone HTML report
bitlens demo --export demo.bitlens.json --html demo-report.html

# List built-in MCU / edge hardware target budgets
bitlens targets

# Profile an ONNX graph with a real calibration batch (.npy / .npz, allow_pickle=False)
bitlens profile model.onnx --input-shape 1,3,224,224 --calibration-data calib.npy --target stm32h7-1mb --export model.bitlens.json

# Regenerate deployment configs from an existing .bitlens.json profile
bitlens export-config model.bitlens.json --runtime tflitemicro --output export_tflm.py
```

Or open the browser Studio locally (`npm install && npm run dev`) or online at https://bit-lens-v1.vercel.app/.

---

## 4. Important Distinctions & Limitations

- **Bundled Studio Profiles vs. User Model Profiling:** The three bundled presets in the browser Studio (**MobileNetV3-Small**, **ResNet-18**, and **ViT-Tiny**) are synthesized statistical model representations evaluated through `bitlens.quant_math` for immediate exploration. They are **not** weights or benchmarks captured from trained checkpoints. Real model metrics require running `bitlens profile` on your own `.onnx` graph or PyTorch `nn.Module`.
- **SRAM & Hardware Estimates:** `workingSramBytes` estimates input + output activation working buffers for single-inference sequential execution and `_arena.h` applies a `1.25x` safety margin; interpreter/runtime scratchpads and vendor SDK overhead vary by firmware target. Tested hardware presets are budget references rather than exhaustive board-support certifications across every MCU vendor SDK.
- **Compiler & Platform Notes:** `_arena.h` `BITLENS_ALIGN16` compilation was verified with Clang 22.1.8 (`-std=c11`, `-std=c++11`, and `-std=gnu99`). The MSVC `_MSC_VER` preprocessor branch was verified statically/via preprocessor, while full MSVC CRT compilation and CUDA profiler device transfers were not executed in the release-verification environment.
- **TorchAO Manual Plan Keys (`_resolve_plan()`):** When supplying a manual `plan` dictionary to `export_config()` / `_resolve_plan()`, keys absent from `profile.layers`—including misspelled layer names and `BatchNorm1d`/`2d`/`3d` entries when the model was profiled with default `include_batchnorm=False`—are silently ignored rather than raising a key error. As a result, a misspelled layer receives `default_precision` instead of its intended precision override, and unprofiled BatchNorm layers remain excluded from TorchAO quantization targets (only modules present in `profile.layers` are validated for complete plan coverage by `apply_bitlens_plan()`).
- **Security Boundaries (`SECURITY.md`):**
  - `.pt`/`.pth` checkpoint loading defaults to `weights_only=True` and refuses full pickled modules unless `--trust-pickle` is passed; only profile checkpoints from trusted sources (`weights_only=True` still carries upstream DoS caveats).
  - ONNX two-phase loading validates external-data references across graphs, subgraphs, sparse tensors, and `FunctionProto` definitions and stages validated shards into a private temporary directory (`onnx >= 1.21.0`). On Windows, OS `os.open` lacks atomic `O_NOFOLLOW` against mid-open directory reparse points; store untrusted `.onnx` models in user-owned, non-world-writable directories.
  - Note: whole external weight shards referenced by an ONNX model are buffered in memory while copying into temporary staging.

---

## 5. Security Reporting & License

- **Security Advisories:** Do not file public issues for security vulnerabilities. Report privately via GitHub Security Advisories for `raidodex/bit-lens` or email `raido.dex@gmail.com` (details in [SECURITY.md](SECURITY.md)).
- **License:** MIT License ([LICENSE](LICENSE)).
