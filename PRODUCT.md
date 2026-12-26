# BitLens — Product & Studio Surface Definition

## Product Truth
- **Name:** BitLens (`v1.0.0`, part of the Raido Dex open-source engineering suite).
- **Audience:** Embedded ML engineers, TinyML developers, edge AI practitioners, and curious hardware/ML builders targeting STM32, ESP32-S3, Raspberry Pi, and edge GPUs.
- **Mechanism:** Single calibration-pass PyTorch / ONNX profiler (`python/` package, installable from GitHub release source) + zero-backend Next.js web workbench (`bit-lens-v1.vercel.app`) computing exact per-layer Flash weights, per-tensor/per-channel scale overhead, working-set Activation SRAM, SQNR (`dB`), outlier ratios (`Omega`), excess kurtosis, Pareto hardware auto-fit (`FP32` / `FP16` / `W8A8` / `W4A8` / `W4A4`), and production exporters (`torchao`, `ONNX Runtime`, `TFLite Micro` C arena headers). Preloaded web studio benchmarks are synthesized statistical architectures evaluated through the real `bitlens.quant_math` engine.
- **Hard Constraints:** Zero backend, static Next.js export (`output: "export"` -> `out/`), zero invented metrics (every chart and hero readout reflects real schemas and preloaded models), MIT-licensed software with Raido Dex studio identity and cross-links.
