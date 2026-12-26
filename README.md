# BitLens

![BitLens Demo](docs/bit.gif)

**Chrome DevTools for neural network quantization.** Profile any PyTorch or ONNX model in one calibration pass, see exactly which layers break across `W8A8`, `W4A8`, and `W4A4`, auto-fit MCU Flash and SRAM budgets, and export ready-to-run configs for torchao, ONNX Runtime and TFLite Micro.

![BitLens Studio](docs/studio-preview.png)

[![Source: GitHub](https://img.shields.io/badge/github-raidodex%2Fbit--lens-22d3ee)](https://github.com/raidodex/bit-lens)
[![License: MIT](https://img.shields.io/badge/license-MIT-emerald)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-slate)](python/pyproject.toml)
[![Next.js](https://img.shields.io/badge/studio-Next.js%2016-slate)](src/app/page.tsx)
[![Tests](https://img.shields.io/badge/tests-107%20pytest%20%2B%2013%20TS-brightgreen)](python/tests/)
[![Live Studio](https://img.shields.io/badge/live-studio-amber)](https://bit-lens-v1.vercel.app/)
[![Schema](https://img.shields.io/badge/schema-1.1.0-slate)](python/bitlens/schema.py)
[![Raido Dex](https://img.shields.io/badge/studio-Raido%20Dex-702EFF)](https://raidodex.vercel.app/)

> You wrote the model. The MCU has 512 KB of Flash. Something has to give.
> BitLens tells you exactly what, where, and for how many dB.

## Why

Quantizing for embedded targets is still a spreadsheet-and-prayer workflow: run a coarse accuracy eval, guess which layers to keep in FP16, blow the SRAM budget, repeat. BitLens replaces the guesswork with per-layer evidence: weight and activation distributions, outlier ratios, kurtosis, simulated SQNR for `FP32` / `FP16` / `W8A8` / `W4A8` / `W4A4`, exact Flash bytes and Peak Activation SRAM, all captured with non-intrusive forward hooks in a single calibration pass.

## 30-second quickstart

**Python** (PyTorch or ONNX, Python >= 3.10; install from the `v1.0.0` GitHub source or release assets):

```bash
pip install "git+https://github.com/raidodex/bit-lens.git@v1.0.0#subdirectory=python"
bitlens demo --export demo.bitlens.json --html demo-report.html   # try it instantly
bitlens profile model.onnx --input-shape 1,3,224,224 --target stm32h7-1mb --export model.bitlens.json
# Optional real calibration batch (.npy / .npz loaded safely with allow_pickle=False):
bitlens profile model.onnx --input-shape 1,3,224,224 --calibration-data calib.npy --export model.bitlens.json
# For full pickled nn.Module .pt checkpoints from a trusted origin only:
bitlens profile model.pt --trust-pickle --input-shape 1,3,224,224 --target stm32h7-1mb --export model.bitlens.json
```

The profiler calibrates on a batch of 16 samples by default (`--calibration-batch`) or a caller-provided `.npy` / `.npz` tensor (`--calibration-data`) so trailing normalization and classifier layers see smooth 128-bin histograms, while SRAM, FLOPs and `inputShape` always describe a single inference (`B = 1`). By default `bitlens profile` attempts `weights_only=True` deserialization and blocks full pickled `nn.Module` deserialization unless `--trust-pickle` is passed; this reduces arbitrary pickle code-execution exposure on the CLI but does not make arbitrary untrusted checkpoint files completely safe against residual denial-of-service or memory-corruption risks (prefer trusted checkpoints or `.onnx` graphs; see [SECURITY.md](SECURITY.md)). ONNX imports use `onnx >= 1.21.0` with two-phase external-data path validation inside the model directory. Current test verification covers **107 passed, 0 skipped, 0 failed** Python tests when optional `torchao` (`0.18.0`) is installed, **102 passed, 5 skipped, 0 failed** when `torchao` is absent (the five skips are the optional `torchao` runtime E2E tests), and **13 passed, 0 failed** TypeScript studio tests (`npm test`).

```python
import torch
from bitlens import profile

# Prefer trusted checkpoints (weights_only=True for state dicts, or pass an instantiated nn.Module)
model = MyModel().eval()
doc = profile(model, torch.randn(1, 3, 224, 224), export="model.bitlens.json",
              html="report.html", target="stm32f4-512k")
```

**Web Studio** (zero backend, runs from a static export, from the repository root):

```bash
npm install && npm run dev
```

Drop `model.bitlens.json` onto [bit-lens-v1.vercel.app](https://bit-lens-v1.vercel.app/) (or local dev), or inspect the three bundled reference benchmarks (**MobileNetV3-Small**, **ResNet-18**, and **ViT-Tiny** — synthesized statistical architectures evaluated through `bitlens.quant_math`). Toggle per-layer `FP32 | FP16 | W8A8 | W4A8 | W4A4`, hit **Auto-Fit to Hardware**, export the config. Legacy `schemaVersion: "1.0.0"` (`INT8` / `INT4`) profiles continue to load cleanly and migrate to canonical `W8A8` / `W4A8` / `W4A4`.

## Architecture

```text
                        ┌──────────────────────────────────────────────┐
                        │                your model                    │
                        │        torch nn.Module / ONNX graph          │
                        └───────────────┬──────────────────────────────┘
                                        │ single calibration pass
                                        │ register_forward_hook (non-intrusive)
                        ┌───────────────▼──────────────┐
   python/bitlens       │           profiler           │  execution order tracker
                        │  weights + input activations │  FLOPs accounting
                        └───────┬──────────────┬───────┘
                                │              │
                 ┌──────────────▼───┐   ┌──────▼──────────────┐
                 │   quant_math     │   │    memory_planner   │
                 │ SQNR FP16/8/4    │   │ Flash bytes + scale │
                 │ kurtosis, Omega  │   │ Peak SRAM waterfall │
                 │ sym + asym grids │   │ (liveness solve)    │
                 └──────────────┬───┘   └──────┬──────────────┘
                                └───────┬───────┘
                        ┌───────────────▼────────────────┐
                        │  schema.py  ->  .bitlens.json  │  camelCase, schema 1.1.0
                        └───────┬────────────────┬──────┘
              strict TS mirror │                │ single-file standalone
                        ┌──────▼──────┐  ┌──────▼──────────┐
                        │ bitlens-    │  │  html_bundler    │
                        │ studio (web)│  │  (HTML report)   │
                        │ Next.js 16  │  │  no CDN, offline │
                        └──────┬──────┘  └─────────────────┘
                               │ live client-side recalc
              ┌────────────────┼───────────────────┐
      ┌───────▼───────┐ ┌──────▼──────┐ ┌─────────▼─────────┐
      │ budget        │ │ pareto      │ │ config generators │
      │ calculator    │ │ optimizer   │ │ torchao / ORT /   │
      │ flash/sram/   │ │ greedy      │ │ TFLite Micro      │
      │ sqnr          │ │ knapsack    │ │ (.py / .h)        │
      └───────────────┘ └─────────────┘ └───────────────────┘
```

## What the profiler captures (per layer, per tensor)

| Metric | Definition |
|---|---|
| Outlier ratio `Omega` | `max(abs(X)) / (median(abs(X)) + 1e-8)`; the median runs over the non-zero support when a tensor is more than 20% zeros (post-ReLU), so rectified streams are not falsely flagged. Layers above 20x are flagged |
| Excess kurtosis `K` | Scale-invariant `mean(((X - mu) / sigma)^4) - 3`; heavy tails above 15 are flagged |
| SQNR (dB) | `10 log10(sum((T - mu)^2) / (sum((T - That)^2) + 1e-12))`, clamped at 80 dB |
| Weight quantization | symmetric, per-channel along output axis (`0` for Conv/Linear, `1` for ConvTranspose); 1D normalization weights (`LayerNorm`, `GroupNorm`, and opt-in `BatchNorm` via `--include-batchnorm`) quantize per-tensor with a single scale |
| Activation quantization | asymmetric per-tensor with zero-point over zero-including range `[min(lo, 0), max(hi, 0)]` |
| Flash bytes | `ceil(P * b_W / 8) + 4 * C_out` per-channel scale overhead at 8-bit / 4-bit weights (`4` B for 1D normalization weights) |
| Working SRAM | `ceil((E_in + E_out) * b_A / 8)`, input + output buffers simultaneously alive (`b_A = 8` for `W8A8` & `W4A8`, `b_A = 4` for `W4A4`), always reported for single-inference batch size 1 |
| Peak SRAM | max over the liveness waterfall (estimated sequential working set; runtime scratchpad overhead excluded) |

The recommendation engine assigns one of five verdicts per layer: SmoothQuant or dynamic per-token activation quantization (outlier-crushed activations below 22 dB -> `FP16`), keep in `W8A8` with an explicit outlier warning (sensitive but healthy SQNR; outlier-sensitive layers never drop to 4-bit), keep in `W8A8` (4-bit weight degradation below 14 dB), safe for `W4A8` (4-bit weights + 8-bit activations), or standard `W8A8` per-channel. Calibration collects distributions across `--calibration-batch` (default 16) or `--calibration-data` while every deployment number stays single-inference. (`Conv*` + `BatchNorm*` pairs are assumed folded at deployment by default; pass `--include-batchnorm` to hook standalone `BatchNorm1d/2d/3d` modules.)

## The studio

Dark, dense, DevTools-flavored (`bg-slate-950`, crisp monospace telemetry):

- **Header HUD**: animated Flash and Peak SRAM gauges (crimson pulse when over budget), compression ratio vs FP32, FLOPs-weighted network SQNR health, hardware target switcher
- **Layer Flamegraph** (HTML5 canvas): weight Flash waterfall with SRAM lifetime overlay and dashed ceiling, or the SQNR skyline with outlier warning glyphs; hover tooltips, click to inspect
- **Deep Tensor Inspector**: 128-bin weight and activation histograms with the live quantization grid drawn over them (`W8A8`: 64 representative ticks across symmetric weights and asymmetric activations; `W4A8`: 16 symmetric weight levels and 64 representative asymmetric activation ticks; `W4A4`: 16 symmetric weight levels and 16 asymmetric activation levels) and the shaded clipping zone outside ±p99.9
- **Outlier Radar**: flagged quantization-fragile layers (capped at 8 in the sidebar) with real diagnostics (step inflation, kurtosis, SQNR) and one-click Pin to FP16 / W8A8
- **Mixed-Precision Sandbox**: searchable, sortable, virtualized layer table with `FP32 | FP16 | W8A8 | W4A8 | W4A4` pill toggles
- **Auto-Fit to Hardware**: greedy sensitivity-aware solver; downgrades by smallest SQNR loss per KB saved until the budget holds, then upgrades the most sensitive layers until 92% utilization
- **1-Click Export**: pure Python torchao mixed-precision script with FP16 dtype boundary hooks, ONNX Runtime `quantize_static` (`CalibrationDataReader` + node exclusion mapping), and TFLite Micro conversion script + separate companion `_arena.h` CMSIS-NN C header sized from the active mixed-precision Peak SRAM solve. Note on manual TorchAO `plan` dictionaries: `_resolve_plan()` validates precision names but iterates over `profile.layers`, so manual keys absent from `profile.layers`—such as misspelled layer names or `BatchNorm1d`/`2d`/`3d` entries when profiled with default `include_batchnorm=False`—are silently ignored (leaving mismatched layers at `default_precision` and unprofiled BatchNorm excluded from TorchAO targets rather than raising).

## Hardware targets

| Target | Flash | SRAM | Precisions |
|---|---|---|---|
| STM32F4 / Cortex-M4 | 512 KB | 128 KB | FP32, W8A8, W4A8, W4A4 |
| STM32H7 / Cortex-M7 | 2 MB | 1 MB | FP32, FP16, W8A8, W4A8, W4A4 |
| ESP32-S3 AI SoC | 8 MB | 512 KB | FP32, FP16, W8A8, W4A8, W4A4 |
| Raspberry Pi Zero 2W | 64 MB | 16 MB | FP32, FP16, W8A8, W4A8, W4A4 |
| Jetson Orin Nano | 256 MB | 64 MB | FP32, FP16, W8A8, W4A8, W4A4 |

## BitLens vs the alternatives

| Capability | BitLens | Netron | Manual Matplotlib |
|---|---|---|---|
| Per-layer weight + activation distributions | yes, one pass | no (structure only) | hours of scripting per model |
| Simulated SQNR for FP16 / W8A8 / W4A8 / W4A4 | yes, sym + asym grids | no | write it yourself, verify it yourself |
| Outlier ratio + kurtosis flagging | built-in thresholds | no | ad hoc |
| Flash / Peak SRAM budgeting vs MCU targets | exact bytes + scales | no | spreadsheet |
| Mixed-precision Pareto auto-fit | greedy solver in-UI | no | manual iteration |
| Export to torchao / ORT / TFLM | 1-click, 3 runtimes | no | hand-written configs |
| Interactive quantization grid on histograms | live canvas overlay | no | static PNG |
| Standalone shareable report | single-file HTML | .onnx viewer only | screenshot |
| Zero backend, static hosting | yes | yes | n/a |

## Repository layout

The Next.js studio lives at the repository root; the Python package is a `python/` subtree.

```text
bitlens/
├── README.md
├── SECURITY.md                               # Security model & vulnerability reporting
├── CHANGELOG.md                              # Release & remediation history
├── LICENSE                                   # MIT
├── package.json                              # studio scripts (app at repo root)
├── next.config.ts                            # output: 'export' for Vercel / GH Pages
├── tailwind.config.ts / postcss.config.mjs   # Tailwind 4 + dark DevTools theme
├── docs/
│   └── studio-preview.png                    # hero screenshot
├── public/                                   # logo, robots.txt
├── src/                                      # bitlens-studio (Next.js 16 App Router)
│   ├── types/bitlens-schema.ts               # strict mirror & migration of Python schema
│   ├── data/                                 # preloaded profiles, hardware targets
│   ├── lib/                                  # budget-calculator, pareto-optimizer, config-generators, upload-validation
│   └── components/                           # HUD, flamegraph, histograms, table, radar, exporter, dropzone
├── tests/                                    # TypeScript studio unit & regression tests (`npm test`)
├── scripts/
│   ├── generate_preloaded_profiles.py        # regenerates src/data/preloaded-profiles.ts
│   └── run-studio-tests.mjs                  # compiles & executes TypeScript test suite
├── download/                                 # generated demo artifacts (bitlens demo output)
└── python/                                   # install via ./python (`pip install -e ./python`)
    ├── pyproject.toml                        # PEP 621, torch / numpy / onnx>=1.21.0 / rich / typer
    ├── bitlens/
    │   ├── __init__.py                       # exports profile(), HardwareTargetSpec, export_config()
    │   ├── profiler.py                       # forward-hook engine, two-phase safe ONNX importer
    │   ├── quant_math.py                     # quantizers, SQNR, scale-invariant kurtosis, recommendations
    │   ├── memory_planner.py                 # Flash calculator + Peak SRAM liveness waterfall
    │   ├── hardware_targets.py               # STM32F4/H7, ESP32-S3, Pi Zero 2W, Jetson presets
    │   ├── schema.py                         # typed dataclasses + camelCase JSON serializer (1.1.0)
    │   ├── config_export.py                  # torchao / ORT CalibrationDataReader / TFLM .py + _arena.h
    │   ├── html_bundler.py                   # standalone single-file HTML report (DOM-safe)
    │   └── cli.py                            # bitlens profile / targets / demo / export-config
    └── tests/
        ├── test_quant_math.py                # SQNR, grids, outlier flags, planner, schema
        ├── test_profiler_e2e.py              # toy ConvNet + ONNX round-trip + torchao plan end to end
        └── test_order12_regressions.py       # security, XSS, ONNX traversal, W4A8/W4A4 & exporter regressions
```

## Data contract & versioning

`.bitlens.json` is one flat document (`schemaVersion: "1.1.0"`, with automatic upgrade support for legacy `"1.0.0"` uploads) with per-layer `weightDist` / `activationDist` (129 bin edges + 128 counts), `metricsByPrecision` for all five modes (`FP32`, `FP16`, `W8A8`, `W4A8`, `W4A4`), outlier flags and recommendations.

Package/application versions (`1.0.0` in `package.json`, `python/pyproject.toml`, and `bitlens.__version__`) and the `.bitlens.json` schema version (`1.1.0`) are intentionally versioned independently: `1.1.0` marks the profile contract change separating `W4A8` from `W4A4`, not a `1.1.0` Python or studio package release.

The Python serializer (`python/bitlens/schema.py`) and the TypeScript interfaces (`src/types/bitlens-schema.ts`) are strict mirrors; the studio validates uploads against the same contract. Regenerate the preloaded benchmarks with:

```bash
python3 scripts/generate_preloaded_profiles.py   # drives the real bitlens math, numpy only
```

## Development

```bash
# Python package (core + ONNX / ONNX Runtime tests; add torchao for TorchAO E2E runtime tests)
cd python && pip install -e ".[test,ort]" && python -m pytest tests/ -q

# Web studio (from the repository root)
npm install && npm run lint && npm run typecheck && npm test && npm run build

# Regenerate preloaded benchmark profiles
python3 scripts/generate_preloaded_profiles.py
```

The Python test suite (**107 passed, 0 skipped, 0 failed** when optional `torchao` (`0.18.0`) is installed; **102 passed, 5 skipped, 0 failed** when optional `torchao` is absent because the 5 `torchao` E2E tests skip cleanly, plus **13 passed, 0 failed** TypeScript studio tests via `npm test`) verifies the SQNR math against closed-form bounds (uniform 8-bit lands at 48.1 dB, matching `10 log10(4 * 127^2)` exactly), zero-including asymmetric quantization grids, scale-invariant excess kurtosis, the post-ReLU zero-inflation guard on the outlier ratio, per-tensor quantization of 1D normalization weights, separate `W8A8` / `W4A8` / `W4A4` SRAM and metric accounting, ONNX external-data path validation across graphs and `FunctionProto` definitions, DOM-safe HTML report bundling, `--trust-pickle` and `allow_pickle=False` calibration guards, ONNX Runtime `CalibrationDataReader` execution, and pure-Python + companion C header TFLite Micro exports.

## Security & Studio

- **Security Policy:** See [SECURITY.md](SECURITY.md) (`--trust-pickle` boundary & private reporting at `raido.dex@gmail.com`).
- **Part of [Raido Dex](https://raidodex.vercel.app):** [OmenDeck](https://github.com/raidodex/OmenDeck) &middot; [StreamLite](https://github.com/raidodex/StreamLite) &middot; [BitLens](https://bit-lens-v1.vercel.app/).

## License

MIT. See [LICENSE](LICENSE).
