# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities in BitLens.

Report security issues privately via GitHub Security Advisories for `raidodex/bit-lens` (`Security -> Advisories -> Report a vulnerability`) or by emailing `raido.dex@gmail.com`. Include reproduction steps, sample non-sensitive inputs if relevant, and BitLens version/commit details.

---

## Security Architecture & Boundaries

BitLens is designed as a local/offline profiler and zero-backend web workbench:

1. **PyTorch Checkpoint Loading (`--trust-pickle` Gate):**
   - PyTorch `.pt` / `.pth` / `.ckpt` files can execute arbitrary code when deserialized via Python `pickle` (`weights_only=False`).
   - `bitlens profile` attempts safe tensor deserialization (`weights_only=True`) first and **refuses** full pickled `nn.Module` deserialization unless you explicitly pass `--trust-pickle`. Note that `weights_only=True` still carries residual DoS/memory-corruption cautions in upstream PyTorch documentation; only profile checkpoints from sources you trust, or export models to ONNX / pass an instantiated `nn.Module` in Python.
2. **ONNX External-Data Loading Guard (`onnx >= 1.21.0`):**
   - `bitlens` requires `onnx >= 1.21.0` and parses `.onnx` protobufs once from an identity-checked file descriptor (`O_NOFOLLOW` where OS-supported), then validates every `TensorProto.EXTERNAL` reference recursively across the main graph, nested subgraph attributes, sparse initializers, and `FunctionProto` definitions before staging validated blobs into a private temporary directory for `load_external_data_for_model()`.
   - Absolute paths, Windows drive/UNC paths, backslashes, NUL bytes, `..` traversal, missing files, non-regular files, negative offsets, and symlinks/junctions escaping the model directory are rejected with `ValueError`.
   - **Residual TOCTOU boundary:** Because Windows lacks `O_NOFOLLOW` semantics on path opens for directory-level reparse points, a brief window remains if an untrusted process has concurrent write access to the model directory during load; store untrusted models inside user-owned, non-world-writable directories.
3. **NumPy Calibration Data (`allow_pickle=False`):**
   - `--calibration-data` accepts `.npy` / `.npz` archives strictly with `allow_pickle=False` and validates finite tensor values and shape rank before calibration.
4. **Standalone HTML Report Generation (`html_bundler.py`):**
   - All profile and target metadata inserted into static HTML is escaped (`html.escape(..., quote=True)`), target IDs resolve through an explicit allowlist, embedded JSON escapes `<`, `>`, `&`, U+2028, and U+2029, and client-side table/legend DOM updates use `document.createElement` + `textContent` rather than `innerHTML`.
5. **TFLite Micro Exporter Separation (`config_export.py` & Studio Exporter):**
   - TFLite Micro exports emit pure, syntactically valid Python conversion scripts separately from companion CMSIS-NN `_arena.h` C headers so generated `.py` scripts never contain raw C declarations.
6. **Client-Side Web Workbench (`ProfileDropzone`):**
   - Uploaded `.bitlens.json` profiles are parsed strictly in-browser with no network upload, capped at 50 MB, and validated for schema version, finite distributions, non-negative counts/sizes, and unique layer indices.
