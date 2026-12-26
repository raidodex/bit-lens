# Security Policy

## Supported Versions
| Component | Status | Notes |
|---|---|---|
| `python/bitlens` `1.0.x` | Supported | Local Python/PyTorch/ONNX profiling package |
| `bit-lens-v1.vercel.app` (Web Studio) | Supported | Zero-backend static Next.js client application |

## Trust Boundaries & Checkpoint Loading
- **Model File Loading (`bitlens profile`):** Full PyTorch `.pt` / `.pth` / `.ckpt` module files use Python `pickle`, which can execute arbitrary code when deserialized from an untrusted source.
- Starting with this branch, `bitlens profile` attempts `weights_only=True` deserialization by default and **blocks full pickled `nn.Module` deserialization unless `--trust-pickle` is explicitly passed**. Using `weights_only=True` reduces arbitrary pickle code-execution exposure, but does not make arbitrary untrusted `.pt`/`.pth` checkpoints safe against residual denial-of-service or memory-corruption risks in PyTorch deserialization.
- When inspecting third-party or community weights, prefer `.onnx` conversion (`load_onnx_as_module`) or inspect architecture Python source directly and pass the instantiated `nn.Module` via `bitlens.profile(model, sample_input)`.
- **Browser Processing:** Uploaded `.bitlens.json` profiles are parsed strictly in-browser; model weights never leave your machine and zero uploaded model data is sent to any backend server.

## Reporting a Vulnerability
Please report security issues privately via email rather than opening a public issue:
- **Email:** `raido.dex@gmail.com`
- **Subject:** `[SECURITY][BitLens] Brief description`
- Include reproduction steps, sample non-sensitive payload details, and your environment (`Python`/`PyTorch`/`OS` version). Expect an initial acknowledgment within 72 hours.
