"""Production quantization config export for BitLens profiles.

``export_config`` turns a profile plus a per-layer precision plan into
ready-to-run artifacts for the three major deployment runtimes:

* ``torchao``: a mixed-precision Python script built on
  ``torchao.quantization.quantize_`` with per-submodule configs.
* ``onnxruntime``: a ``quantize_static`` script with QDQ format, per-channel
  weights and node exclusions for the layers kept at higher precision.
* ``tflitemicro``: a full-integer conversion script plus a C header that
  sizes the tensor arena from the profile's Peak Activation SRAM solve.

The plan maps layer names to precision modes; any layer absent from the plan
falls back to ``default_precision``. The web studio generates equivalent
configs from the same profile, so Python and web exports always agree.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .memory_planner import normalize_precision
from .schema import PRECISION_MODES, BitLensProfile

SUPPORTED_RUNTIMES = ("torchao", "onnxruntime", "tflitemicro")

# Core module types always tracked by ``bitlens.profile()``.
_TORCHAO_CORE_TYPES = (
    "Conv1d",
    "Conv2d",
    "Conv3d",
    "ConvTranspose1d",
    "ConvTranspose2d",
    "ConvTranspose3d",
    "Linear",
    "LayerNorm",
    "GroupNorm",
)
# BatchNorm layers are only profiled when ``include_batchnorm=True``.
_TORCHAO_BATCHNORM_TYPES = (
    "BatchNorm1d",
    "BatchNorm2d",
    "BatchNorm3d",
)
_TORCHAO_MODULE_TYPES = _TORCHAO_CORE_TYPES + _TORCHAO_BATCHNORM_TYPES

_TORCHAO_CORE_TYPES_SRC = ",\n".join(
    f"            {name!r}" for name in _TORCHAO_CORE_TYPES
)
_TORCHAO_BATCHNORM_TYPES_SRC = ",\n".join(
    f"            {name!r}" for name in _TORCHAO_BATCHNORM_TYPES
)


def _safe_filename_stem(name: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return stem or "model"


def _safe_comment(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace('"""', '\\"\\"\\"')
        .replace("'''", "\\'\\'\\'")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("*/", "* /")
    )


def _layer_flash_sram(layer, canonical_mode: str) -> Tuple[int, int]:
    metrics = layer.metrics_by_precision
    if canonical_mode in metrics:
        m = metrics[canonical_mode]
        return int(m.flash_bytes), int(m.working_sram_bytes)
    if canonical_mode == "W8A8" and "INT8" in metrics:
        m = metrics["INT8"]
        return int(m.flash_bytes), int(m.working_sram_bytes)
    if canonical_mode == "W4A4" and "INT4" in metrics:
        m = metrics["INT4"]
        return int(m.flash_bytes), int(m.working_sram_bytes)
    if canonical_mode == "W4A8":
        flash = int(metrics["INT4"].flash_bytes) if "INT4" in metrics else 0
        sram = int(metrics["INT8"].working_sram_bytes) if "INT8" in metrics else 0
        if flash > 0 or sram > 0:
            return flash, sram
    raise ValueError(f"Missing metrics for precision mode {canonical_mode!r} on layer {layer.name!r}")


def _resolve_plan(
    profile: BitLensProfile,
    plan: Optional[Dict[str, str]],
    default_precision: str,
) -> List[Tuple[object, str]]:
    default_norm = normalize_precision(default_precision)
    resolved: List[Tuple[object, str]] = []
    if plan:
        for layer_name, mode in plan.items():
            normalize_precision(mode)
    for layer in profile.layers:
        raw_mode = (plan or {}).get(layer.name, default_norm)
        resolved.append((layer, normalize_precision(raw_mode)))
    return resolved


def _plan_buckets(
    profile: BitLensProfile,
    plan: Optional[Dict[str, str]],
    default_precision: str,
) -> Dict[str, List[str]]:
    """Group layer names by assigned canonical and legacy-compatible precision keys."""
    resolved = _resolve_plan(profile, plan, default_precision)
    buckets: Dict[str, List[str]] = {
        "FP32": [],
        "FP16": [],
        "W8A8": [],
        "W4A8": [],
        "W4A4": [],
        "INT8": [],
        "INT4": [],
    }
    for layer, mode in resolved:
        buckets[mode].append(layer.name)
        if mode == "W8A8":
            buckets["INT8"].append(layer.name)
        elif mode in ("W4A8", "W4A4"):
            buckets["INT4"].append(layer.name)
    return buckets


def _py_list(names: List[str], indent: str = "    ") -> str:
    """Render a Python list literal of quoted layer names."""
    if not names:
        return "[]"
    if len(names) <= 2:
        return "[" + ", ".join(repr(n) for n in names) + "]"
    body = ",\n".join(f"{indent}    {n!r}" for n in names)
    return "[\n" + body + ",\n" + indent + "]"


def _arena_size_bytes(
    profile: BitLensProfile,
    plan: Optional[Dict[str, str]] = None,
    default_precision: str = "W8A8",
) -> int:
    """Peak working SRAM across layers under the resolved mixed-precision plan."""
    resolved = _resolve_plan(profile, plan, default_precision)
    peak = 0
    for layer, mode in resolved:
        _, sram = _layer_flash_sram(layer, mode)
        peak = max(peak, sram)
    return peak


def _arena_aligned_bytes(peak_sram: int) -> int:
    """1.25x conservative safety margin over peak SRAM, rounded up to whole KB (floor 4 KB)."""
    if peak_sram <= 0:
        return 4096
    raw = math.ceil((peak_sram * 1.25) / 1024) * 1024
    return max(4096, raw)


def generate_torchao_config(
    profile: BitLensProfile,
    plan: Optional[Dict[str, str]] = None,
    default_precision: str = "W8A8",
) -> str:
    """PyTorch torchao mixed-precision script for the given plan."""
    default_norm = normalize_precision(default_precision)
    buckets = _plan_buckets(profile, plan, default_norm)
    include_batchnorm = any(
        layer.module_type in _TORCHAO_BATCHNORM_TYPES for layer in profile.layers
    )
    script_name = _safe_filename_stem(profile.model_name)
    safe_name = _safe_comment(profile.model_name)

    return f'''"""BitLens mixed-precision quantization plan for {safe_name}.

Generated by bitlens export_config against the torchao config API
(``quantize_`` + ``IntxWeightOnlyConfig``; recent torchao releases). Layer
names are torch named_modules keys. W4A8 / W4A4 map to symmetric per-output-channel
weight-only INT4 on ``nn.Linear``; W8A8 uses dynamic activation + weight INT8 on
``nn.Linear``; FP16 layers are cast via ``.half()`` with dtype boundary hooks so
mixed FP32/FP16 execution does not crash on Half/Float tensor mismatches.

BatchNorm policy: ``bitlens.profile()`` defaults to ``include_batchnorm=False``.
When ``INCLUDE_BATCHNORM`` is False, BatchNorm1d/2d/3d modules are intentionally
excluded from ``targets`` so they remain FP32 without failing coverage checks.
When ``INCLUDE_BATCHNORM`` is True, BatchNorm modules are included in ``targets``
and must be covered by the plan.
"""
import torch
from torch import nn
from torchao.quantization import (
    Int8DynamicActivationInt8WeightConfig,
    IntxWeightOnlyConfig,
    MappingType,
    PerAxis,
    quantize_,
)

MODEL_NAME = {profile.model_name!r}
INCLUDE_BATCHNORM = {include_batchnorm!r}
W8A8_LAYERS = {_py_list(buckets["W8A8"])}
W4A8_LAYERS = {_py_list(buckets["W4A8"])}
W4A4_LAYERS = {_py_list(buckets["W4A4"])}
INT8_LAYERS = W8A8_LAYERS
INT4_LAYERS = [*W4A8_LAYERS, *W4A4_LAYERS]
FP16_LAYERS = {_py_list(buckets["FP16"])}
FP32_LAYERS = {_py_list(buckets["FP32"])}


def _cast_value_dtype(value, target_dtype):
    if torch.is_tensor(value) and value.is_floating_point() and value.dtype != target_dtype:
        return value.to(dtype=target_dtype)
    if isinstance(value, tuple):
        return tuple(_cast_value_dtype(v, target_dtype) for v in value)
    if isinstance(value, list):
        return [_cast_value_dtype(v, target_dtype) for v in value]
    return value


def _attach_fp16_boundary_hooks(module: nn.Module) -> None:
    def pre_hook(_mod, inputs):
        return _cast_value_dtype(inputs, torch.float16)

    def post_hook(_mod, _inputs, output):
        return _cast_value_dtype(output, torch.float32)

    module.register_forward_pre_hook(pre_hook)
    module.register_forward_hook(post_hook)


def apply_bitlens_plan(model: nn.Module) -> nn.Module:
    """Apply the BitLens mixed-precision plan to a loaded model in place."""
    model = model.cpu().eval()
    target_types = (
{_TORCHAO_CORE_TYPES_SRC},
    )
    if INCLUDE_BATCHNORM:
        target_types = target_types + (
{_TORCHAO_BATCHNORM_TYPES_SRC},
        )
    # Every profiled module type resolves inside ``targets`` so unmapped
    # core layers (or unmapped BatchNorms when INCLUDE_BATCHNORM is True) fail loudly.
    targets = {{
        name: module
        for name, module in model.named_modules()
        if type(module).__name__ in target_types
    }}

    # Symmetric per-output-channel weight-only INT4, the same scheme the
    # BitLens profiler simulates when it scores INT4 weight SQNR.
    int4_config = IntxWeightOnlyConfig(
        weight_dtype=torch.int4,
        granularity=PerAxis(0),
        mapping_type=MappingType.SYMMETRIC,
    )

    for name in INT8_LAYERS:
        # Int8DynamicActivationInt8WeightConfig supports nn.Linear only.
        if isinstance(targets[name], nn.Linear):
            quantize_(targets[name], Int8DynamicActivationInt8WeightConfig())
    for name in INT4_LAYERS:
        # Weight-only INT4 also supports nn.Linear only.
        if isinstance(targets[name], nn.Linear):
            quantize_(targets[name], int4_config)
    for name in FP16_LAYERS:
        targets[name].half()
        _attach_fp16_boundary_hooks(targets[name])
    # FP32 layers are left untouched.

    covered = set(INT8_LAYERS) | set(INT4_LAYERS) | set(FP16_LAYERS) | set(FP32_LAYERS)
    missing = [name for name in targets if name not in covered]
    if missing:
        raise RuntimeError(f"Plan did not cover layers: {{missing}}")
    return model


if __name__ == "__main__":
    # model = torch.load({f"{script_name}.pt"!r}, map_location="cpu", weights_only=True)
    # model = apply_bitlens_plan(model)
    print("Point the commented lines at your model checkpoint to apply the plan.")
'''


def generate_onnxruntime_config(
    profile: BitLensProfile,
    plan: Optional[Dict[str, str]] = None,
    default_precision: str = "W8A8",
) -> str:
    """ONNX Runtime quantize_static script with CalibrationDataReader and validated node exclusions."""
    default_norm = normalize_precision(default_precision)
    buckets = _plan_buckets(profile, plan, default_norm)
    exclude_nodes = buckets["FP16"] + buckets["FP32"]
    model_file = _safe_filename_stem(profile.model_name)
    safe_name = _safe_comment(profile.model_name)
    input_sig = ", ".join(str(s) for s in profile.input_shape[1:])
    input_model = f"{model_file}.onnx"
    output_model = f"{model_file}_w8a8.onnx"

    return f'''"""BitLens ONNX Runtime static quantization plan for {safe_name}.

Generated by bitlens export_config. W8A8 layers are quantized statically with
QDQ format and per-channel weight axes; layers pinned to FP16/FP32 are
excluded from integer quantization via ONNX graph node resolution. W4A8 /
W4A4 nodes are listed separately for MatMulNBits weight-only quantization
where the runtime supports it.
"""
from typing import Dict, Iterable, List, Optional
import numpy as np
import onnx
import onnxruntime as ort
import onnxruntime.quantization as rtq
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType

MODEL_NAME = {profile.model_name!r}
INPUT_MODEL = {input_model!r}
OUTPUT_MODEL = {output_model!r}
CALIBRATION_FILE = "calibration.npy"  # float32 array of shape (N, {input_sig})

# BitLens layer names kept out of integer quantization (FP16/FP32 pins).
LAYER_EXCLUSIONS = {_py_list(exclude_nodes)}
# Weight-only INT4 candidates (onnxruntime >= 1.16, MatMulNBits kernels).
W4_CANDIDATE_NODES = {_py_list(buckets["W4A8"] + buckets["W4A4"])}


class BitLensCalibrationReader(CalibrationDataReader):
    """Stream single-sample or batched calibration arrays to onnxruntime.quantization."""

    def __init__(self, input_name: str, samples: np.ndarray) -> None:
        self._input_name = input_name
        self._samples = np.asarray(samples, dtype=np.float32)
        self._index = 0

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        if self._index >= self._samples.shape[0]:
            return None
        sample = self._samples[self._index : self._index + 1]
        self._index += 1
        return {{self._input_name: sample}}

    def rewind(self) -> None:
        self._index = 0


def resolve_ort_nodes_to_exclude(
    model_path: str,
    layer_names: Iterable[str],
    *,
    strict: bool = True,
) -> List[str]:
    """Map BitLens layer names to actual ONNX node names present in ``model_path``."""
    targets = list(layer_names)
    if not targets:
        return []
    onnx_model = onnx.load(model_path, load_external_data=False)
    graph_nodes = [n.name for n in onnx_model.graph.node if n.name]
    matched: List[str] = []
    unmatched: List[str] = []
    for name in targets:
        hits = [
            node_name
            for node_name in graph_nodes
            if node_name == name
            or node_name.endswith(f"/{{name}}")
            or f"/{{name}}/" in node_name
            or node_name.replace(".", "/") == name.replace(".", "/")
        ]
        if not hits:
            unmatched.append(name)
        else:
            for hit in hits:
                if hit not in matched:
                    matched.append(hit)
    if unmatched and strict:
        raise ValueError(
            f"BitLens exclusion names {{unmatched}} did not match any named ONNX nodes in {{model_path!r}}. "
            f"Available ONNX node names: {{graph_nodes[:12]}}"
        )
    return matched


def quantize(
    input_model: str = INPUT_MODEL,
    output_model: str = OUTPUT_MODEL,
    calibration_data: Optional[np.ndarray] = None,
    *,
    strict_exclusions: bool = True,
) -> None:
    if calibration_data is None:
        calibration_data = np.load(CALIBRATION_FILE, allow_pickle=False).astype(np.float32)
    sess = ort.InferenceSession(input_model, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    reader = BitLensCalibrationReader(input_name, calibration_data[:128])
    nodes_to_exclude = resolve_ort_nodes_to_exclude(
        input_model, LAYER_EXCLUSIONS, strict=strict_exclusions
    )
    rtq.quantize_static(
        model_input=input_model,
        model_output=output_model,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=nodes_to_exclude,
        extra_options={{"ActivationSymmetric": True, "WeightSymmetric": True}},
    )


if __name__ == "__main__":
    quantize()
    print(f"Quantized model written to {{OUTPUT_MODEL}}")
'''


def generate_tflitemicro_header(
    profile: BitLensProfile,
    plan: Optional[Dict[str, str]] = None,
    default_precision: str = "W8A8",
) -> str:
    """Generate the companion C header sizing the TFLite Micro tensor arena."""
    default_norm = normalize_precision(default_precision)
    resolved = _resolve_plan(profile, plan, default_norm)
    peak_sram = _arena_size_bytes(profile, plan, default_norm)
    arena = _arena_aligned_bytes(peak_sram)
    flash_w8a8 = sum(_layer_flash_sram(layer, "W8A8")[0] for layer in profile.layers)
    flash_plan = sum(_layer_flash_sram(layer, mode)[0] for layer, mode in resolved)
    safe_name = _safe_comment(profile.model_name)

    return f'''/* BitLens CMSIS-NN / TFLite Micro arena config for {safe_name}.
 * Generated by bitlens export_config. Estimated single-inference memory solve:
 *   estimated peak activation SRAM ({default_norm} default): {peak_sram} bytes
 *   estimated flash at full W8A8: {flash_w8a8} bytes
 *   estimated flash under current plan: {flash_plan} bytes
 * Note: TFLite Micro runtime scratchpad/interpreter overhead is not included.
 */
#ifndef BITLENS_ARENA_CONFIG_H
#define BITLENS_ARENA_CONFIG_H

/* 1.25x safety margin over the profiled peak, rounded up to whole KB. */
#define BITLENS_TENSOR_ARENA_SIZE ({arena // 1024} * 1024)

/* Portable 16-byte alignment for CMSIS-NN / TFLite Micro SIMD kernels. */
#ifndef BITLENS_ALIGN16
#  if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#    define BITLENS_ALIGN16 _Alignas(16)
#  elif defined(__cplusplus) && __cplusplus >= 201103L
#    define BITLENS_ALIGN16 alignas(16)
#  elif defined(__GNUC__) || defined(__clang__)
#    define BITLENS_ALIGN16 __attribute__((aligned(16)))
#  elif defined(_MSC_VER)
#    define BITLENS_ALIGN16 __declspec(align(16))
#  else
#    error "Unsupported compiler: define BITLENS_ALIGN16 for 16-byte tensor arena alignment."
#  endif
#endif

BITLENS_ALIGN16
static unsigned char bitlens_tensor_arena[BITLENS_TENSOR_ARENA_SIZE];

#endif /* BITLENS_ARENA_CONFIG_H */
'''


def generate_tflitemicro_config(
    profile: BitLensProfile,
    plan: Optional[Dict[str, str]] = None,
    default_precision: str = "W8A8",
    *,
    companion_header: Optional[str] = None,
) -> str:
    """Pure Python TFLite Micro conversion script (paired with generate_tflitemicro_header)."""
    default_norm = normalize_precision(default_precision)
    buckets = _plan_buckets(profile, plan, default_norm)
    peak_sram = _arena_size_bytes(profile, plan, default_norm)
    arena = _arena_aligned_bytes(peak_sram)
    resolved = _resolve_plan(profile, plan, default_norm)
    flash_plan = sum(_layer_flash_sram(layer, mode)[0] for layer, mode in resolved)
    model_file = _safe_filename_stem(profile.model_name)
    safe_name = _safe_comment(profile.model_name)
    tflite_out = f"{model_file}_int8.tflite"
    header_out = companion_header or f"{model_file}_arena.h"
    safe_header_doc = _safe_comment(header_out)

    return f'''"""BitLens TFLite Micro conversion for {safe_name}.

Generated by bitlens export_config. Runs full-integer post-training
quantization with a representative calibration set. Pair with the
companion C header {safe_header_doc} generated via --runtime tflitemicro -o.
"""
from pathlib import Path
import numpy as np
import tensorflow as tf

MODEL_NAME = {profile.model_name!r}
FP16_LAYERS = {_py_list(buckets["FP16"])}
W4A8_PINNED_LAYERS = {_py_list(buckets["W4A8"])}
W4A4_PINNED_LAYERS = {_py_list(buckets["W4A4"])}
ESTIMATED_PEAK_SRAM_BYTES = {peak_sram}
BITLENS_TENSOR_ARENA_BYTES = {arena}
ESTIMATED_FLASH_PLAN_BYTES = {flash_plan}
OUTPUT_TFLITE = {tflite_out!r}
COMPANION_HEADER = {header_out!r}


def representative_dataset(calibration: np.ndarray):
    """Yield calibration batches shaped {tuple(profile.input_shape)}."""
    for i in range(calibration.shape[0]):
        yield [calibration[i : i + 1].astype(np.float32)]


def convert(model, calibration: np.ndarray) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_dataset(calibration)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()
    Path(OUTPUT_TFLITE).write_bytes(tflite_model)
    return tflite_model


if __name__ == "__main__":
    print(
        f"Ready to convert {{MODEL_NAME}} -> {{OUTPUT_TFLITE}}; "
        f"pair with {{COMPANION_HEADER}} (arena={{BITLENS_TENSOR_ARENA_BYTES}} B)"
    )
'''


def export_config(
    profile: BitLensProfile,
    runtime: str = "torchao",
    plan: Optional[Dict[str, str]] = None,
    default_precision: str = "W8A8",
    output: Optional[str | Path] = None,
) -> str:
    """Generate a ready-to-run quantization config for one runtime.

    Parameters
    ----------
    profile:
        The profile document produced by :func:`bitlens.profile`.
    runtime:
        One of ``"torchao"``, ``"onnxruntime"``, ``"tflitemicro"``.
    plan:
        Optional mapping of layer name to precision mode. Layers missing from
        the plan use ``default_precision``.
    default_precision:
        Fallback precision mode (default ``"W8A8"``).
    output:
        Optional file path; when given the config is written there. For
        ``tflitemicro``, the companion C arena header is also written beside it.

    Returns
    -------
    str
        The generated Python config script contents.
    """
    if runtime not in SUPPORTED_RUNTIMES:
        raise ValueError(
            f"Unknown runtime {runtime!r}; expected one of {SUPPORTED_RUNTIMES}"
        )
    out_path = Path(output) if output else None
    header_path = out_path.with_name(f"{out_path.stem}_arena.h") if out_path else None
    if runtime == "torchao":
        text = generate_torchao_config(profile, plan, default_precision)
    elif runtime == "onnxruntime":
        text = generate_onnxruntime_config(profile, plan, default_precision)
    else:
        text = generate_tflitemicro_config(
            profile,
            plan,
            default_precision,
            companion_header=header_path.name if header_path else None,
        )
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        if runtime == "tflitemicro" and header_path is not None:
            header_path.write_text(
                generate_tflitemicro_header(profile, plan, default_precision),
                encoding="utf-8",
            )
    return text


def recommended_plan(profile: BitLensProfile) -> Dict[str, str]:
    """The profile's built-in recommendation plan (layer name to precision)."""
    return {layer.name: layer.recommended_precision for layer in profile.layers}
