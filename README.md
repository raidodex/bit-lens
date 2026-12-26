# BitLens

![BitLens Demo](docs/bit.gif)

**Chrome DevTools for neural network quantization.** Profile any PyTorch or ONNX model in one calibration pass, see exactly which layers break at INT8 and INT4, auto-fit MCU Flash and SRAM budgets, and export ready-to-run configs for torchao, ONNX Runtime and TFLite Micro.

![BitLens Studio](docs/studio-preview.png)

[![Source: GitHub](https://img.shields.io/badge/github-raidodex%2Fbit--lens-22d3ee)](https://github.com/raidodex/bit-lens)
[![License: MIT](https://img.shields.io/badge/license-MIT-emerald)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-slate)](python/pyproject.toml)
[![Next.js](https://img.shields.io/badge/studio-Next.js%2016-slate)](src/app/page.tsx)
[![Tests](https://img.shields.io/badge/tests-83%20pytest%20%2B%205%20TS-brightgreen)](python/tests/)
[![Live Studio](https://img.shields.io/badge/live-studio-amber)](https://bit-lens-v1.vercel.app/)
[![Schema](https://img.shields.io/badge/schema-1.0.0-slate)](python/bitlens/schema.py)
[![Raido Dex](https://img.shields.io/badge/studio-Raido%20Dex-702EFF)](https://raidodex.vercel.app/)

> You wrote the model. The MCU has 512 KB of Flash. Something has to give.
> BitLens tells you exactly what, where, and for how many dB.

## Why

Quantizing for embedded targets is still a spreadsheet-and-prayer workflow: run a coarse accuracy eval, guess which layers to keep in FP16, blow the SRAM budget, repeat. BitLens replaces the guesswork with per-layer evidence: weight and activation distributions, outlier ratios, kurtosis, simulated SQNR for FP16 / INT8 / INT4, exact Flash bytes and Peak Activation SRAM, all captured with non-intrusive forward hooks in a single calibration pass.

## 30-second quickstart

**Python** (PyTorch or ONNX; install from GitHub source — PyPI distribution not yet published):

```bash
pip install "git+https://github.com/raidodex/bit-lens.git#subdirectory=python"
bitlens demo --export demo.bitlens.json --html demo-report.html   # try it instantly
bitlens profile model.onnx --input-shape 1,3,224,224 --target stm32h7-1mb --export model.bitlens.json
# For full pickled nn.Module .pt checkpoints from a trusted origin only:
bitlens profile model.pt --trust-pickle --input-shape 1,3,224,224 --target stm32h7-1mb --export model.bitlens.json
```

The profiler calibrates on a batch of 16 samples by default (`--calibration-batch`) so trailing LayerNorm and classifier layers see enough activation values for smooth 128-bin histograms, while SRAM, FLOPs and the recorded `inputShape` always describe a single inference. By default `bitlens profile` attempts `weights_only=True` deserialization and blocks full pickled `nn.Module` deserialization unless `--trust-pickle` is passed; this reduces arbitrary pickle code-execution exposure on the CLI but does not make arbitrary untrusted checkpoint files completely safe against residual denial-of-service or memory-corruption risks (prefer trusted checkpoints or `.onnx` graphs; see [SECURITY.md](SECURITY.md)). Testing covers **83 passing pytest + 5 optional skipped (`88` collected, `onnx`/`torchao` extras)** and **5 TypeScript studio tests** (`npm test`).

```python
import torch
from bitlens import profile

model = torch.load("model.pt", map_location="cpu")
doc = profile(model, torch.randn(1, 3, 224, 224), export="model.bitlens.json",
              html="report.html", target="stm32f4-512k")
```

**Web Studio** (zero backend, runs from a static export, from the repository root):

```bash
npm install && npm run dev
```

Drop `model.bitlens.json` onto [bit-lens-v1.vercel.app](https://bit-lens-v1.vercel.app/) (or local dev), or inspect the three bundled reference benchmarks (**MobileNetV3-Small**, **ResNet-18**, and **ViT-Tiny** — synthesized statistical architectures evaluated through the real `bitlens.quant_math` engine). Toggle per-layer `FP32 | FP16 | INT8 | INT4`, hit **Auto-Fit to Hardware**, export the config.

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
                        │  schema.py  ->  .bitlens.json  │  camelCase, schema 1.0.0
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
| Excess kurtosis `K` | `m4 / (var^2 + eps) - 3`; heavy tails above 15 are flagged |
| SQNR (dB) | `10 log10(sum((T - mu)^2) / (sum((T - That)^2) + 1e-12))`, clamped at 80 dB |
| Weight quantization | symmetric, per-channel along axis 0 (Conv / Linear); 1D normalization weights (LayerNorm / BatchNorm / GroupNorm gamma) quantize per-tensor with a single scale |
| Activation quantization | asymmetric per-tensor with zero-point |
| Flash bytes | `ceil(P * bits / 8) + 4 * C_out` per-channel scale overhead at INT8 / INT4 (one 4-byte scale for 1D normalization weights) |
| Working SRAM | `ceil((E_in + E_out) * bits / 8)`, input + output buffers simultaneously alive, always reported for single-inference batch size 1 |
| Peak SRAM | max over the liveness waterfall (what TFLite Micro arena sizing needs) |

The recommendation engine then assigns one of five verdicts per layer: SmoothQuant or dynamic per-token activation quantization (outlier-crushed activations below 22 dB), keep in INT8 with an explicit outlier warning (sensitive but healthy SQNR; outlier-sensitive layers are never sent to INT4), keep in INT8/FP16 (INT4 weight degradation below 14 dB), safe for W4A8, or standard W8A8 per-channel. Calibration collects distributions across the whole batch (`--calibration-batch`, default 16 samples) while every deployment number stays single-inference.

## The studio

Dark, dense, DevTools-flavored (`bg-slate-950`, crisp monospace telemetry):

- **Header HUD**: animated Flash and Peak SRAM gauges (crimson pulse when over budget), compression ratio vs FP32, FLOPs-weighted network SQNR health, hardware target switcher
- **Layer Flamegraph** (HTML5 canvas): weight Flash waterfall with SRAM lifetime overlay and dashed ceiling, or the SQNR skyline with outlier warning glyphs; hover tooltips, click to inspect
- **Deep Tensor Inspector**: 128-bin weight and activation histograms with the live quantization grid drawn over them (16 levels for INT4, 64 representative ticks for INT8, symmetric vs asymmetric as appropriate) and the shaded clipping zone outside ±p99.9
- **Outlier Radar**: top-5 fragile layers with real diagnostics (step inflation, kurtosis, SQNR) and one-click Pin to FP16 / INT8
- **Mixed-Precision Sandbox**: searchable, sortable, virtualized layer table with FP32 | FP16 | INT8 | INT4 pill toggles
- **Auto-Fit to Hardware**: greedy sensitivity-aware solver; downgrades by smallest SQNR loss per KB saved until the budget holds, then upgrades the most sensitive layers until 92% utilization
- **1-Click Export**: torchao mixed-precision script, ONNX Runtime `quantize_static` overrides, TFLite Micro conversion plus the CMSIS-NN arena header sized from the profiled peak

## Hardware targets

| Target | Flash | SRAM | Precisions |
|---|---|---|---|
| STM32F4 / Cortex-M4 | 512 KB | 128 KB | FP32, INT8, INT4 |
| STM32H7 / Cortex-M7 | 2 MB | 1 MB | FP32, FP16, INT8, INT4 |
| ESP32-S3 AI SoC | 8 MB | 512 KB | FP32, FP16, INT8, INT4 |
| Raspberry Pi Zero 2W | 64 MB | 16 MB | FP32, FP16, INT8, INT4 |
| Jetson Orin Nano | 256 MB | 64 MB | FP32, FP16, INT8, INT4 |

## BitLens vs the alternatives

| Capability | BitLens | Netron | Manual Matplotlib |
|---|---|---|---|
| Per-layer weight + activation distributions | yes, one pass | no (structure only) | hours of scripting per model |
| Simulated SQNR for FP16 / INT8 / INT4 | yes, sym + asym grids | no | write it yourself, verify it yourself |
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
├── LICENSE                                   # MIT
├── package.json                              # studio scripts (app at repo root)
├── next.config.ts                            # output: 'export' for Vercel / GH Pages
├── tailwind.config.ts / postcss.config.mjs   # Tailwind 4 + dark DevTools theme
├── docs/
│   └── studio-preview.png                    # hero screenshot
├── public/                                   # logo, robots.txt
├── src/                                      # bitlens-studio (Next.js 16 App Router)
│   ├── types/bitlens-schema.ts               # strict mirror of the Python schema
│   ├── data/                                 # preloaded profiles, hardware targets
│   ├── lib/                                  # budget-calculator, pareto-optimizer, config-generators
│   ├── components/                           # HUD, flamegraph, histograms, table, radar, exporter, dropzone
│   └── app/                                  # layout, globals, unified studio page
├── scripts/
│   ├── generate_preloaded_profiles.py        # regenerates src/data/preloaded-profiles.ts
│   └── probe_outliers.py                     # verifies preloaded outlier bands
├── download/                                 # generated demo artifacts (bitlens demo output)
└── python/                                   # install via ./python (`pip install -e ./python`)
    ├── pyproject.toml                        # PEP 621, torch / numpy / onnx / rich / typer
    ├── bitlens/
    │   ├── __init__.py                       # exports profile(), HardwareTargetSpec, export_config()
    │   ├── profiler.py                       # forward-hook engine, execution order, ONNX importer
    │   ├── quant_math.py                     # quantizers, SQNR, kurtosis, outlier ratio, recommendations
    │   ├── memory_planner.py                 # Flash calculator + Peak SRAM liveness waterfall
    │   ├── hardware_targets.py               # STM32F4/H7, ESP32-S3, Pi Zero 2W, Jetson presets
    │   ├── schema.py                         # typed dataclasses + camelCase JSON serializer
    │   ├── config_export.py                  # torchao / ORT / TFLM config generation
    │   ├── html_bundler.py                   # standalone single-file HTML report
    │   └── cli.py                            # bitlens profile / targets / demo / export-config
    └── tests/
        ├── test_quant_math.py                # SQNR, grids, outlier flags, planner, schema
        └── test_profiler_e2e.py               # toy ConvNet + ONNX round-trip + torchao plan end to end
```

## Data contract

`.bitlens.json` is one flat document (`schemaVersion: "1.0.0"`) with per-layer `weightDist` / `activationDist` (129 bin edges + 128 counts), `metricsByPrecision` for all four modes, outlier flags and recommendations. The Python serializer (`python/bitlens/schema.py`) and the TypeScript interfaces (`src/types/bitlens-schema.ts`) are strict mirrors; the studio validates uploads against the same contract. Regenerate the preloaded benchmarks with:

```bash
python3 scripts/generate_preloaded_profiles.py   # drives the real bitlens math, numpy only
```

## Development

```bash
# Python package
cd python && pip install -e .[test] && python -m pytest tests/ -q

# Web studio (from the repository root)
npm install && npm run lint && npm run typecheck && npm test && npm run build

# Regenerate preloaded benchmark profiles
python3 scripts/generate_preloaded_profiles.py
```

The Python test suite (**83 unit & E2E tests** passing with PyTorch + **5 optional E2E tests** for `onnx` & `torchao` skipped cleanly when optional extras are absent, plus **5 TypeScript studio tests** via `npm test`) verifies the SQNR math against closed-form bounds (uniform INT8 lands at 48.1 dB, matching `10 log10(4 * 127^2)` exactly), symmetric and asymmetric grid construction, the post-ReLU zero-inflation guard on the outlier ratio, per-tensor quantization of 1D normalization weights, the outlier-flag / recommendation consistency invariant, flash and SRAM formulas (including the 36 B LayerNorm INT8 footprint), calibration-batch SRAM normalization, `--trust-pickle` CLI protection, JSON round-trips, gradient non-mutation, the demo network's genuine outlier showcase (Omega > 25x with all three verdict families present), ONNX import round-trip, and exported `torchao` / ONNX Runtime / TFLite Micro configs.

## Security & Studio

- **Security Policy:** See [SECURITY.md](SECURITY.md) (`--trust-pickle` boundary & private reporting at `raido.dex@gmail.com`).
- **Part of [Raido Dex](https://raidodex.vercel.app):** [OmenDeck](https://github.com/raidodex/OmenDeck) &middot; [StreamLite](https://github.com/raidodex/StreamLite) &middot; [BitLens](https://bit-lens-v1.vercel.app/).

## License

MIT. See [LICENSE](LICENSE).
