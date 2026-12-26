"""PyTorch forward-hook engine and execution graph order tracker.

The profiler attaches non-intrusive ``register_forward_hook`` callbacks to
every Conv / Linear / LayerNorm leaf module, runs a single calibration forward
pass, and records per-layer weight and input-activation tensors (detached,
moved to CPU, cast to float32; the autograd graph is never touched). One pass
produces the complete ``.bitlens.json`` profile: distributions, outlier flags,
SQNR for FP16/INT8/INT4, Flash footprints and Peak Activation SRAM.

Torch and ONNX are imported lazily inside the functions that need them, so the
numpy assembly core stays importable in torch-free environments (CI unit tests
for the quantizer, the preloaded-benchmark generator).

ONNX models are ingested by converting the graph into an equivalent torch
module first: Conv / Gemm / LayerNormalization nodes become real
``nn.Conv2d`` / ``nn.Linear`` / ``nn.LayerNorm`` submodules with bit-exact
imported weights, so the standard hook engine profiles them like any native
PyTorch model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import memory_planner
from . import quant_math as qm
from .hardware_targets import DEFAULT_TARGET_ID
from .schema import (
    PRECISION_MODES,
    BitLensProfile,
    LayerProfile,
    PrecisionMetrics,
    TensorDistribution,
    now_iso_utc,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from torch import nn


# ---------------------------------------------------------------------------
# Torch-free layer assembly (shared by the profiler, ONNX importer and the
# studio's preloaded-benchmark generator)
# ---------------------------------------------------------------------------

def _distribution_from_tensor(t: np.ndarray, shape: Sequence[int]) -> TensorDistribution:
    """Build a :class:`TensorDistribution` from one flattened tensor."""
    stats = qm.basic_stats(t)
    edges, counts = qm.histogram_128(t)
    return TensorDistribution(
        shape=[int(s) for s in shape],
        num_elements=int(np.asarray(t).size),
        min=stats["min"],
        max=stats["max"],
        abs_max=stats["abs_max"],
        mean=stats["mean"],
        std=stats["std"],
        median_abs=stats["median_abs"],
        p99_9=stats["p99_9"],
        kurtosis=stats["kurtosis"],
        outlier_ratio=stats["outlier_ratio"],
        p00_1=stats["p00_1"],
        histogram_bins=[float(e) for e in edges],
        histogram_counts=[int(c) for c in counts],
    )


def _precision_metrics(
    weight: np.ndarray,
    activation: np.ndarray,
    param_count: int,
    out_channels: int,
    in_elements: int,
    out_elements: int,
    mode: str,
) -> PrecisionMetrics:
    """Compute :class:`PrecisionMetrics` for one mode.

    Multi-dimensional weights use symmetric per-channel quantization along
    the output-channel axis; 1D normalization weights (LayerNorm / BatchNorm /
    GroupNorm gammas) use symmetric per-tensor quantization with a single
    scale, so their SQNR reflects the degradation a deployment actually
    sees and their Flash scale overhead is one FP32 word. Activations use
    asymmetric per-tensor quantization. FP16 is a plain binary16 round-trip.
    FP32 is the lossless baseline (SQNR pinned to the 80 dB ceiling).
    """
    bits = qm.PRECISION_BITS[mode]
    if mode == "FP32":
        weight_recon = weight
        activation_recon = activation
    elif mode == "FP16":
        weight_recon = qm.quantize_fp16(weight)
        activation_recon = qm.quantize_fp16(activation)
    else:
        if weight.ndim <= 1:
            weight_recon, _ = qm.quantize_symmetric_per_tensor(weight, bits)
        else:
            weight_recon, _ = qm.quantize_symmetric_per_channel(weight, bits, axis=0)
        activation_recon, _, _ = qm.quantize_asymmetric_per_tensor(activation, bits)

    weight_sqnr = qm.sqnr_db(weight, weight_recon)
    activation_sqnr = qm.sqnr_db(activation, activation_recon)
    combined = qm.combined_sqnr_db(weight, weight_recon, activation, activation_recon)
    flash = memory_planner.weight_flash_bytes(
        param_count, mode, out_channels, weight_ndim=int(weight.ndim)
    )
    sram = memory_planner.working_sram_bytes(in_elements, out_elements, mode)

    return PrecisionMetrics(
        weight_sqnr_db=weight_sqnr,
        activation_sqnr_db=activation_sqnr,
        combined_sqnr_db=combined,
        flash_bytes=flash,
        working_sram_bytes=sram,
    )


def assemble_layer(
    index: int,
    name: str,
    module_type: str,
    weight: np.ndarray,
    activation_in: np.ndarray,
    activation_shape: Sequence[int],
    in_elements: int,
    out_elements: int,
    flops: int,
) -> LayerProfile:
    """Assemble a complete :class:`LayerProfile` from raw tensors.

    This is the single assembly path shared by the live torch profiler, the
    ONNX importer and the studio's preloaded-benchmark generator, which keeps
    every consumer numerically consistent with :mod:`bitlens.quant_math`.
    """
    weight = np.asarray(weight, dtype=np.float32)
    activation_in = np.asarray(activation_in, dtype=np.float32).ravel()

    param_count = int(weight.size)
    out_channels = int(weight.shape[0]) if weight.ndim >= 1 else 0

    weight_dist = _distribution_from_tensor(weight.ravel(), weight.shape)
    activation_dist = _distribution_from_tensor(activation_in, activation_shape)

    metrics = {
        mode: _precision_metrics(
            weight,
            activation_in,
            param_count,
            out_channels,
            in_elements,
            out_elements,
            mode,
        )
        for mode in PRECISION_MODES
    }

    act_int8_sqnr = metrics["INT8"].activation_sqnr_db
    weight_int4_sqnr = metrics["INT4"].weight_sqnr_db
    sensitive = qm.is_outlier_sensitive(
        activation_dist.outlier_ratio, activation_dist.kurtosis
    )
    recommended, note = qm.recommend_precision(
        weight_int4_sqnr,
        act_int8_sqnr,
        activation_dist.outlier_ratio,
        activation_dist.kurtosis,
    )

    return LayerProfile(
        index=index,
        name=name,
        module_type=module_type,
        param_count=param_count,
        flops=int(flops),
        weight_dist=weight_dist,
        activation_dist=activation_dist,
        metrics_by_precision=metrics,
        is_outlier_sensitive=sensitive,
        recommended_precision=recommended,
        recommendation_note=note,
    )


# ---------------------------------------------------------------------------
# FLOPs accounting (shape-driven, module-type aware)
# ---------------------------------------------------------------------------

def _conv_flops(weight_shape: Sequence[int], out_shape: Sequence[int], has_bias: bool) -> int:
    """FLOPs for a Conv layer from its concrete weight and output shapes.

    ``2 * MACs`` with ``MACs = out_numel * (C_in / groups * kH * kW)``; the
    ``C_in / groups`` term is read directly off the weight tensor's axis 1.
    """
    kernel = int(np.prod(weight_shape[2:])) if len(weight_shape) > 2 else 1
    cin_per_group = int(weight_shape[1]) * kernel
    out_numel = int(np.prod(out_shape)) if len(out_shape) else 0
    macs = out_numel * cin_per_group
    adds = out_numel if has_bias else 0
    return int(2 * macs + adds)


def _linear_flops(weight_shape: Sequence[int], in_elements: int, has_bias: bool) -> int:
    """FLOPs for a Linear layer: ``2 * batch * in_features * out_features``."""
    out_features, in_features = int(weight_shape[0]), int(weight_shape[1])
    batch = max(1, int(in_elements) // max(1, in_features))
    adds = batch * out_features if has_bias else 0
    return int(2 * batch * in_features * out_features + adds)


def _layernorm_flops(in_elements: int) -> int:
    """FLOPs for LayerNorm: two reduction passes plus normalize and affine.

    The 5-ops-per-element constant covers mean, variance, normalization,
    scaling and shifting over the normalized span.
    """
    return int(5 * in_elements)


# ---------------------------------------------------------------------------
# Live torch profiling engine
# ---------------------------------------------------------------------------

_PROFILED_TYPE_NAMES = (
    "Conv1d", "Conv2d", "Conv3d",
    "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d",
    "Linear", "LayerNorm",
)


def _is_profiled(module: Any) -> bool:
    return type(module).__name__ in _PROFILED_TYPE_NAMES


class _LayerRecord:
    """Raw capture buffers for one hooked module."""

    __slots__ = ("name", "module", "order", "weight", "in_flat", "in_shape", "out_shape", "calls")

    def __init__(self, name: str, module: Any, order: int) -> None:
        self.name = name
        self.module = module
        self.order = order
        self.weight: Optional[np.ndarray] = None
        self.in_flat: Optional[np.ndarray] = None
        self.in_shape: Tuple[int, ...] = ()
        self.out_shape: Tuple[int, ...] = ()
        self.calls = 0


def profile(
    model: Any,
    sample_input: Any,
    export: Optional[str] = None,
    html: Optional[str] = None,
    target: str = DEFAULT_TARGET_ID,
    device: str = "cpu",
    model_name: Optional[str] = None,
) -> BitLensProfile:
    """Profile ``model`` with a single calibration forward pass.

    Parameters
    ----------
    model:
        Any ``torch.nn.Module``. The pass runs under ``torch.no_grad()`` on
        ``device`` and never mutates the model or its gradients.
    sample_input:
        A tensor (or tuple of tensors) shaped like a calibration batch whose
        leading dimension ``B`` is the number of samples. Distributions are
        collected across all ``B`` samples (so trailing ``Linear`` /
        ``LayerNorm`` layers see ``B`` times their per-sample element count,
        e.g. 512 values for a 32-wide layer at ``B = 16``), while every
        deployment-facing number stays single-inference: ``workingSramBytes``
        and ``flops`` are normalized by ``1 / B`` and ``inputShape`` records
        batch size 1.
    export:
        Optional ``.bitlens.json`` output path.
    html:
        Optional standalone single-file HTML report path.
    target:
        Hardware target id from :mod:`bitlens.hardware_targets`.
    device:
        Torch device string for the calibration pass.
    model_name:
        Optional display name override (defaults to the class name).

    Returns
    -------
    BitLensProfile
        The fully assembled profile document.
    """
    import torch

    model = model.to(device).eval()
    if isinstance(sample_input, (tuple, list)):
        sample_args = tuple(t.to(device) if hasattr(t, "to") else t for t in sample_input)
    else:
        sample_args = (sample_input.to(device),)

    # The calibration batch size is the leading dimension of the first input
    # tensor. Everything deployment-facing below is normalized to a
    # single-inference batch of 1, so MCU SRAM budgets are never inflated by
    # the calibration batch.
    first_arg = sample_args[0]
    raw_input_shape = [int(s) for s in first_arg.shape] if hasattr(first_arg, "shape") else []
    calibration_batch = raw_input_shape[0] if len(raw_input_shape) >= 2 else 1
    calibration_batch = max(1, calibration_batch)

    records: Dict[str, _LayerRecord] = {}
    order_counter = 0
    hooks: List[Any] = []

    def _make_hook(record: _LayerRecord) -> Callable[..., None]:
        def hook(module: Any, args: Tuple[Any, ...], output: Any) -> None:
            nonlocal order_counter
            if record.calls == 0:
                record.order = order_counter
                order_counter += 1
            record.calls += 1
            first_tensor = next((a for a in args if hasattr(a, "detach")), None)
            if first_tensor is not None:
                flat = first_tensor.detach().to("cpu", torch.float32).numpy().ravel()
                record.in_flat = (
                    flat if record.in_flat is None else np.concatenate([record.in_flat, flat])
                )
                record.in_shape = tuple(int(s) for s in first_tensor.shape)
            if hasattr(output, "detach") and hasattr(output, "shape"):
                record.out_shape = tuple(int(s) for s in output.shape)
            weight = getattr(module, "weight", None)
            if weight is not None and hasattr(weight, "detach"):
                record.weight = weight.detach().to("cpu", torch.float32).numpy().copy()

        return hook

    for name, module in model.named_modules():
        if _is_profiled(module):
            record = _LayerRecord(name, module, order_counter)
            records[name] = record
            hooks.append(module.register_forward_hook(_make_hook(record)))

    try:
        with torch.no_grad():
            model(*sample_args)
    finally:
        for handle in hooks:
            handle.remove()

    layers: List[LayerProfile] = []
    ordered = sorted(records.values(), key=lambda r: r.order)
    for layer_index, record in enumerate(ordered):
        module_type = type(record.module).__name__
        weight = record.weight
        activation = record.in_flat
        if weight is None or activation is None:
            continue  # module never fired with tensor IO during the pass
        in_elements = int(np.prod(record.in_shape)) if record.in_shape else int(activation.size)
        out_elements = int(np.prod(record.out_shape)) if record.out_shape else 0
        # Per-sample (single-inference) element counts drive the SRAM plan.
        in_elements_single = max(1, in_elements // calibration_batch)
        out_elements_single = max(0, out_elements // calibration_batch)
        # Distribution shape is the per-sample activation shape (batch dim
        # stripped), matching the preloaded-profile convention.
        act_shape = (
            tuple(record.in_shape[1:]) if len(record.in_shape) >= 2 else record.in_shape
        )

        if module_type.startswith("Conv"):
            has_bias = getattr(record.module, "bias", None) is not None
            flops = _conv_flops(tuple(weight.shape), record.out_shape, bool(has_bias))
        elif module_type == "Linear":
            has_bias = getattr(record.module, "bias", None) is not None
            flops = _linear_flops(tuple(weight.shape), in_elements, bool(has_bias))
        else:
            flops = _layernorm_flops(in_elements)
        flops = max(1, flops // calibration_batch)  # single-inference FLOPs

        layers.append(
            assemble_layer(
                index=layer_index,
                name=record.name or module_type,
                module_type=module_type,
                weight=weight,
                activation_in=activation,
                activation_shape=act_shape,
                in_elements=in_elements_single,
                out_elements=out_elements_single,
                flops=flops,
            )
        )

    if len(raw_input_shape) >= 2:
        input_shape = [1] + raw_input_shape[1:]  # single-inference shape
    else:
        input_shape = list(raw_input_shape)
    total_params = sum(int(p.numel()) for p in model.parameters())
    total_flops = sum(layer.flops for layer in layers)

    profile_doc = BitLensProfile(
        model_name=model_name or model.__class__.__name__,
        timestamp=now_iso_utc(),
        input_shape=[int(s) for s in input_shape],
        total_params=total_params,
        total_flops=total_flops,
        default_hardware_target=target,
        layers=layers,
    )

    if export:
        from .schema import profile_to_json_file

        profile_to_json_file(profile_doc, export)
    if html:
        from .html_bundler import write_standalone_html

        write_standalone_html(profile_doc, html, target_id=target)
    return profile_doc


# ---------------------------------------------------------------------------
# ONNX importer: graph interpreter with real torch submodules
# ---------------------------------------------------------------------------

def _attr_ints(node: Any, name: str, default: List[int]) -> List[int]:
    for attr in node.attribute:
        if attr.name == name:
            if len(attr.ints):
                return [int(v) for v in attr.ints]
            return [int(attr.i)]
    return list(default)


def _attr_int(node: Any, name: str, default: int) -> int:
    for attr in node.attribute:
        if attr.name == name:
            return int(attr.i)
    return int(default)



def _axes_source(node: Any, input_names: List[str], initializers: Dict[str, "np.ndarray"]) -> List[int]:
    """Read axes either from the node attribute (opset <= 12 style) or from an
    initializer input (opset 13+/18 style, where axes moved to inputs)."""
    for attr in node.attribute:
        if attr.name == "axes":
            if len(attr.ints):
                return [int(v) for v in attr.ints]
            return [int(attr.i)]
    for name in input_names:
        if name in initializers:
            arr = initializers[name]
            if arr.size and arr.dtype.kind in "iu":
                return [int(v) for v in arr.tolist()]
    return []


def load_onnx_as_module(path: str) -> Any:
    """Convert an ONNX model into an equivalent torch ``nn.Module``.

    Conv / Gemm / LayerNormalization nodes become real ``nn.Conv2d`` /
    ``nn.Linear`` / ``nn.LayerNorm`` submodules with bit-exact imported
    weights, so the hook profiler sees them like native PyTorch layers. All
    other supported ops execute functionally in graph order through a small
    tensor-environment interpreter, which keeps residual connections and
    multi-input ops intact.

    Supported ops: Conv, Gemm, LayerNormalization, BatchNormalization
    (folded to an affine), MatMul, Add, Sub, Mul, Div, Relu, LeakyRelu,
    Sigmoid, Tanh, MaxPool, AveragePool, GlobalAveragePool, Flatten, Reshape,
    Transpose, Squeeze, Unsqueeze, Concat, Slice, Constant, Dropout (identity),
    Identity, Softmax, ReduceMean. Anything else raises ``ValueError`` naming
    the unsupported op types.
    """
    import numpy as np
    import onnx
    import torch
    import torch.nn.functional as F
    from torch import nn

    onnx_model = onnx.load(path)
    graph = onnx_model.graph

    initializers: Dict[str, np.ndarray] = {}
    for init in graph.initializer:
        raw = onnx.numpy_helper.to_array(init)
        if raw.dtype.kind in "iu":
            # Integer initializers carry axes / shapes / slice bounds; keep
            # them as int64 so _axes_source can recognize them.
            initializers[init.name] = np.array(raw, dtype=np.int64, copy=True)
        else:
            initializers[init.name] = np.array(raw, dtype=np.float32, copy=True)
    tensor_init = {
        name: torch.from_numpy(arr)
        for name, arr in initializers.items()
        if arr.dtype == np.float32
    }

    class _OnnxModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.program: List[Dict[str, Any]] = []
            self.submodule_counter = 0

        def _add_submodule(self, prefix: str, module: nn.Module) -> str:
            key = f"{prefix}_{self.submodule_counter}"
            self.submodule_counter += 1
            setattr(self, key, module)
            return key

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            env: Dict[str, torch.Tensor] = dict(tensor_init)
            env[graph_input_names[0]] = x
            for op in self.program:
                kind = op["kind"]
                src = op["inputs"]
                out = op["output"]
                if kind == "Conv":
                    env[out] = getattr(self, op["key"])(env[src[0]])
                elif kind == "Gemm":
                    env[out] = getattr(self, op["key"])(env[src[0]])
                elif kind == "LayerNormalization":
                    env[out] = getattr(self, op["key"])(env[src[0]])
                elif kind == "BatchNormalization":
                    v = env[src[0]]
                    env[out] = v * op["scale"] + op["shift"]
                elif kind == "MatMul":
                    env[out] = torch.matmul(env[src[0]], env[src[1]])
                elif kind == "Add":
                    env[out] = env[src[0]] + env[src[1]]
                elif kind == "Sub":
                    env[out] = env[src[0]] - env[src[1]]
                elif kind == "Mul":
                    env[out] = env[src[0]] * env[src[1]]
                elif kind == "Div":
                    env[out] = env[src[0]] / env[src[1]]
                elif kind == "Relu":
                    env[out] = F.relu(env[src[0]])
                elif kind == "LeakyRelu":
                    env[out] = F.leaky_relu(env[src[0]], op["alpha"])
                elif kind == "Sigmoid":
                    env[out] = torch.sigmoid(env[src[0]])
                elif kind == "Tanh":
                    env[out] = torch.tanh(env[src[0]])
                elif kind == "Softmax":
                    env[out] = F.softmax(env[src[0]], dim=op["axis"])
                elif kind == "ReduceMean":
                    env[out] = torch.mean(env[src[0]], dim=op["axes"], keepdim=op["keepdims"])
                elif kind == "MaxPool":
                    env[out] = F.max_pool2d(
                        env[src[0]], op["kernel"], stride=op["stride"], padding=op["pad"]
                    )
                elif kind == "AveragePool":
                    env[out] = F.avg_pool2d(
                        env[src[0]], op["kernel"], stride=op["stride"], padding=op["pad"]
                    )
                elif kind == "GlobalAveragePool":
                    env[out] = torch.mean(env[src[0]], dim=(2, 3), keepdim=True)
                elif kind == "Flatten":
                    env[out] = torch.flatten(env[src[0]], op["axis"])
                elif kind == "Reshape":
                    env[out] = torch.reshape(env[src[0]], op["shape"])
                elif kind == "Transpose":
                    v = env[src[0]]
                    perm = op["perm"] if op["perm"] is not None else tuple(range(v.ndim))[::-1]
                    env[out] = torch.permute(v, perm)
                elif kind == "Squeeze":
                    v = env[src[0]]
                    env[out] = torch.squeeze(v, dim=op["axes"][0]) if op["axes"] else torch.squeeze(v)
                elif kind == "Unsqueeze":
                    env[out] = torch.unsqueeze(env[src[0]], dim=op["axes"][0])
                elif kind == "Concat":
                    env[out] = torch.cat([env[s] for s in src], dim=op["axis"])
                elif kind == "Slice":
                    v = env[src[0]]
                    indexer = [slice(None)] * v.ndim
                    for start, end, axis in zip(op["starts"], op["ends"], op["axes"]):
                        indexer[axis] = slice(int(start), int(end))
                    env[out] = v[tuple(indexer)]
                elif kind in ("Constant", "Identity", "Dropout"):
                    env[out] = op.get("value", env[src[0]] if src else torch.empty(0))
                else:  # pragma: no cover - guarded during import
                    raise ValueError(f"Unsupported ONNX op during execution: {kind}")
            return env[graph_output_names[0]]

    module = _OnnxModule()
    graph_input_names = [inp.name for inp in graph.input if inp.name not in initializers]
    graph_output_names = [out.name for out in graph.output]
    if len(graph_input_names) != 1:
        raise ValueError(
            "BitLens expects single-input ONNX graphs; "
            f"found {len(graph_input_names)} graph inputs."
        )

    unsupported: Dict[str, int] = {}
    const_values: Dict[str, torch.Tensor] = {}


    for node in graph.node:
        kind = node.op_type
        src = [i for i in node.input if i != ""]
        out = node.output[0] if node.output else ""
        try:
            if kind == "Conv":
                w = initializers[src[1]]
                b = initializers[src[2]] if len(src) > 2 and src[2] in initializers else None
                pads = _attr_ints(node, "pads", [0, 0, 0, 0])
                strides = _attr_ints(node, "strides", [1, 1])
                dilations = _attr_ints(node, "dilations", [1, 1])
                groups = _attr_int(node, "group", 1)
                conv = nn.Conv2d(
                    int(w.shape[1]), int(w.shape[0]), (int(w.shape[2]), int(w.shape[3])),
                    stride=(strides[0], strides[1]),
                    padding=(pads[0], pads[1]),
                    dilation=(dilations[0], dilations[1]),
                    groups=groups,
                    bias=b is not None,
                )
                conv.weight.data.copy_(torch.from_numpy(w))
                if b is not None:
                    conv.bias.data.copy_(torch.from_numpy(b))
                key = module._add_submodule("conv", conv)
                module.program.append({"kind": "Conv", "key": key, "inputs": src, "output": out})
            elif kind == "Gemm":
                w = initializers[src[1]]
                b = initializers[src[2]] if len(src) > 2 and src[2] in initializers else None
                if _attr_int(node, "transA", 0) != 0:
                    raise ValueError("Gemm with transA=1 is not supported")
                if _attr_int(node, "transB", 0) == 0:
                    w = w.T.copy()
                linear = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=b is not None)
                linear.weight.data.copy_(torch.from_numpy(np.ascontiguousarray(w)))
                if b is not None:
                    linear.bias.data.copy_(torch.from_numpy(b))
                key = module._add_submodule("gemm", linear)
                module.program.append({"kind": "Gemm", "key": key, "inputs": src, "output": out})
            elif kind == "LayerNormalization":
                w = initializers.get(src[1]) if len(src) > 1 else None
                b = initializers.get(src[2]) if len(src) > 2 else None
                axis = _attr_int(node, "axis", -1)
                normalized = int(w.size) if w is not None else 0
                ln = nn.LayerNorm(normalized, elementwise_affine=w is not None)
                if w is not None:
                    ln.weight.data.copy_(torch.from_numpy(w))
                if b is not None:
                    ln.bias.data.copy_(torch.from_numpy(b))
                key = module._add_submodule("layernorm", ln)
                module.program.append(
                    {"kind": "LayerNormalization", "key": key, "inputs": src, "output": out, "axis": axis}
                )
            elif kind == "BatchNormalization":
                gamma, beta = initializers[src[1]], initializers[src[2]]
                mean, var = initializers[src[3]], initializers[src[4]]
                scale = torch.from_numpy((gamma / np.sqrt(var + 1e-5)).astype(np.float32))
                shift = torch.from_numpy((beta - mean * (gamma / np.sqrt(var + 1e-5))).astype(np.float32))
                module.program.append(
                    {"kind": "BatchNormalization", "inputs": src, "output": out,
                     "scale": scale, "shift": shift}
                )
            elif kind == "MatMul":
                module.program.append({"kind": kind, "inputs": src, "output": out})
            elif kind in ("Add", "Sub", "Mul", "Div"):
                module.program.append({"kind": kind, "inputs": src, "output": out})
            elif kind in ("Relu", "Sigmoid", "Tanh"):
                module.program.append({"kind": kind, "inputs": src, "output": out})
            elif kind == "LeakyRelu":
                alpha = 0.01
                for attr in node.attribute:
                    if attr.name == "alpha":
                        alpha = float(attr.f)
                module.program.append({"kind": kind, "inputs": src, "output": out, "alpha": alpha})
            elif kind == "Softmax":
                module.program.append(
                    {"kind": kind, "inputs": src, "output": out, "axis": _attr_int(node, "axis", -1)}
                )
            elif kind == "ReduceMean":
                module.program.append(
                    {"kind": kind, "inputs": src, "output": out,
                     "axes": tuple(_axes_source(node, src, initializers)),
                     "keepdims": bool(_attr_int(node, "keepdims", 1))}
                )
            elif kind in ("MaxPool", "AveragePool"):
                kernel = _attr_ints(node, "kernel_shape", [2, 2])
                strides = _attr_ints(node, "strides", kernel)
                pads = _attr_ints(node, "pads", [0, 0, 0, 0])
                module.program.append(
                    {"kind": kind, "inputs": src, "output": out,
                     "kernel": tuple(kernel[:2]), "stride": tuple(strides[:2]),
                     "pad": (pads[0], pads[1])}
                )
            elif kind in ("GlobalAveragePool", "Identity", "Dropout"):
                module.program.append({"kind": kind, "inputs": src, "output": out})
            elif kind == "Flatten":
                module.program.append(
                    {"kind": kind, "inputs": src, "output": out, "axis": _attr_int(node, "axis", 1)}
                )
            elif kind == "Reshape":
                shape = initializers[src[1]] if len(src) > 1 and src[1] in initializers else np.array([-1], dtype=np.int64)
                module.program.append(
                    {"kind": kind, "inputs": src, "output": out,
                     "shape": tuple(int(v) for v in shape.tolist())}
                )
            elif kind == "Transpose":
                perm = _attr_ints(node, "perm", [])
                module.program.append(
                    {"kind": kind, "inputs": src, "output": out,
                     "perm": tuple(perm) if perm else None}
                )
            elif kind in ("Squeeze", "Unsqueeze"):
                axes = _axes_source(node, src, initializers)
                module.program.append({"kind": kind, "inputs": src, "output": out, "axes": axes})
            elif kind == "Concat":
                module.program.append(
                    {"kind": kind, "inputs": src, "output": out, "axis": _attr_int(node, "axis", 0)}
                )
            elif kind == "Slice":
                starts = initializers[src[1]] if len(src) > 1 else np.array([0], dtype=np.int64)
                ends = initializers[src[2]] if len(src) > 2 else np.array([np.iinfo(np.int64).max], dtype=np.int64)
                axes = initializers[src[3]] if len(src) > 3 and src[3] in initializers else np.arange(starts.size, dtype=np.int64)
                module.program.append(
                    {"kind": kind, "inputs": src, "output": out,
                     "starts": [int(v) for v in starts.tolist()],
                     "ends": [int(v) for v in ends.tolist()],
                     "axes": [int(v) for v in axes.tolist()]}
                )
            elif kind == "Constant":
                arr_val = None
                for attr in node.attribute:
                    if attr.name == "value" and attr.type == 4:
                        arr_val = onnx.numpy_helper.to_array(attr.t)
                    elif attr.name == "value_float":
                        arr_val = np.array(attr.f, dtype=np.float32)
                    elif attr.name == "value_int":
                        arr_val = np.array(attr.i, dtype=np.int64)
                    elif attr.name == "value_floats":
                        arr_val = np.array(list(attr.floats), dtype=np.float32)
                    elif attr.name == "value_ints":
                        arr_val = np.array(list(attr.ints), dtype=np.int64)
                if arr_val is None:
                    arr_val = np.zeros(1, dtype=np.float32)
                if arr_val.dtype.kind in "iu":
                    arr_i64 = np.array(arr_val, dtype=np.int64, copy=True)
                    initializers[out] = arr_i64
                    const_values[out] = torch.from_numpy(arr_i64)
                else:
                    const_values[out] = torch.from_numpy(np.ascontiguousarray(arr_val, dtype=np.float32))
                tensor_init[out] = const_values[out]
                module.program.append({"kind": "Constant", "inputs": [], "output": out, "value": const_values[out]})
            else:
                unsupported[kind] = unsupported.get(kind, 0) + 1
        except (IndexError, KeyError):
            unsupported[kind] = unsupported.get(kind, 0) + 1

    if unsupported:
        detail = ", ".join(f"{name} x{count}" for name, count in sorted(unsupported.items()))
        raise ValueError(
            "This ONNX graph uses ops BitLens cannot convert to torch yet: "
            f"{detail}. Supported: Conv, Gemm, LayerNormalization, "
            "BatchNormalization, MatMul, Add, Sub, Mul, Div, Relu, LeakyRelu, "
            "Sigmoid, Tanh, Softmax, ReduceMean, pooling, Flatten, Reshape, "
            "Transpose, Squeeze, Unsqueeze, Concat, Slice, Constant, Dropout, "
            "Identity."
        )
    return module
