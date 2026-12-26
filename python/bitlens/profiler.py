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

from pathlib import Path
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
    *,
    channel_axis: int = 0,
) -> PrecisionMetrics:
    """Compute :class:`PrecisionMetrics` for one mode.

    Multi-dimensional weights use symmetric per-channel quantization along
    the output-channel axis (axis 0 for Conv/Linear, axis 1 for ConvTranspose);
    1D normalization weights quantize per-tensor. Activations use asymmetric
    per-tensor quantization at the mode's activation bit-width (8 bits for
    W8A8 and W4A8; 4 bits for W4A4).
    """
    w_bits = qm.PRECISION_WEIGHT_BITS[mode]
    a_bits = qm.PRECISION_ACTIVATION_BITS[mode]
    if mode == "FP32":
        weight_recon = weight
        activation_recon = activation
    elif mode == "FP16":
        weight_recon = qm.quantize_fp16(weight)
        activation_recon = qm.quantize_fp16(activation)
    else:
        if weight.ndim <= 1:
            weight_recon, _ = qm.quantize_symmetric_per_tensor(weight, w_bits)
        else:
            weight_recon, _ = qm.quantize_symmetric_per_channel(
                weight, w_bits, axis=channel_axis
            )
        activation_recon, _, _ = qm.quantize_asymmetric_per_tensor(activation, a_bits)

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

    is_conv_transpose = module_type.startswith("ConvTranspose")
    channel_axis = 1 if (is_conv_transpose and weight.ndim >= 2) else 0
    param_count = int(weight.size)
    out_channels = int(weight.shape[channel_axis]) if weight.ndim >= 1 else 0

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
            channel_axis=channel_axis,
        )
        for mode in PRECISION_MODES
    }

    act_int8_sqnr = metrics["W8A8"].activation_sqnr_db
    weight_int4_sqnr = metrics["W4A8"].weight_sqnr_db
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


def _conv_transpose_flops(
    weight_shape: Sequence[int], in_shape: Sequence[int], out_shape: Sequence[int], has_bias: bool
) -> int:
    """FLOPs for ConvTranspose* with weight shape ``(C_in, C_out // groups, *K)``.

    Every input element fans out across ``(C_out // groups) * prod(K)``
    filter weights, so ``MACs = in_numel * W.shape[1] * prod(K)``.
    """
    kernel = int(np.prod(weight_shape[2:])) if len(weight_shape) > 2 else 1
    cout_per_group = int(weight_shape[1]) * kernel
    in_numel = int(np.prod(in_shape)) if len(in_shape) else 0
    out_numel = int(np.prod(out_shape)) if len(out_shape) else 0
    macs = in_numel * cout_per_group
    adds = out_numel if has_bias else 0
    return int(2 * macs + adds)


def _linear_flops(weight_shape: Sequence[int], in_elements: int, has_bias: bool) -> int:
    """FLOPs for a Linear layer: ``2 * batch * in_features * out_features``."""
    out_features, in_features = int(weight_shape[0]), int(weight_shape[1])
    batch = max(1, int(in_elements) // max(1, in_features))
    adds = batch * out_features if has_bias else 0
    return int(2 * batch * in_features * out_features + adds)


def _norm_flops(in_elements: int) -> int:
    """FLOPs for LayerNorm / GroupNorm / BatchNorm: mean, var, normalize, affine (~5 ops/elem)."""
    return int(5 * in_elements)


def _layernorm_flops(in_elements: int) -> int:
    """Backward-compatible alias for normalization FLOPs."""
    return _norm_flops(in_elements)


# ---------------------------------------------------------------------------
# Live torch profiling engine
# ---------------------------------------------------------------------------

_PROFILED_TYPE_NAMES = (
    "Conv1d", "Conv2d", "Conv3d",
    "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d",
    "Linear", "LayerNorm", "GroupNorm",
)
_BATCHNORM_TYPE_NAMES = ("BatchNorm1d", "BatchNorm2d", "BatchNorm3d")


def _is_profiled(module: Any, *, include_batchnorm: bool = False) -> bool:
    name = type(module).__name__
    if name in _PROFILED_TYPE_NAMES:
        return True
    return include_batchnorm and name in _BATCHNORM_TYPE_NAMES


class _LayerRecord:
    """Raw capture buffers for one hooked module."""

    __slots__ = (
        "name", "module", "order", "weight", "in_flat",
        "in_shape", "out_shape", "calls", "total_flops",
    )

    def __init__(self, name: str, module: Any, order: int) -> None:
        self.name = name
        self.module = module
        self.order = order
        self.weight: Optional[np.ndarray] = None
        self.in_flat: Optional[np.ndarray] = None
        self.in_shape: Tuple[int, ...] = ()
        self.out_shape: Tuple[int, ...] = ()
        self.calls = 0
        self.total_flops = 0


def profile(
    model: Any,
    sample_input: Any,
    export: Optional[str] = None,
    html: Optional[str] = None,
    target: str = DEFAULT_TARGET_ID,
    device: str = "cpu",
    model_name: Optional[str] = None,
    *,
    include_batchnorm: bool = False,
) -> BitLensProfile:
    """Profile ``model`` with a single calibration forward pass.

    Parameters
    ----------
    model:
        Any ``torch.nn.Module``. The pass runs under ``torch.no_grad()`` on
        ``device``, preserves original ``training`` mode on exit, and never
        mutates weights or gradients.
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

    was_training = bool(getattr(model, "training", False))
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
            call_in_shape: Tuple[int, ...] = ()
            call_out_shape: Tuple[int, ...] = ()
            if first_tensor is not None:
                flat = first_tensor.detach().to("cpu", torch.float32).numpy().ravel()
                record.in_flat = (
                    flat if record.in_flat is None else np.concatenate([record.in_flat, flat])
                )
                call_in_shape = tuple(int(s) for s in first_tensor.shape)
                if not record.in_shape or int(np.prod(call_in_shape)) > int(np.prod(record.in_shape)):
                    record.in_shape = call_in_shape
            if hasattr(output, "detach") and hasattr(output, "shape"):
                call_out_shape = tuple(int(s) for s in output.shape)
                if not record.out_shape or int(np.prod(call_out_shape)) > int(np.prod(record.out_shape)):
                    record.out_shape = call_out_shape
            weight = getattr(module, "weight", None)
            w_shape: Tuple[int, ...] = ()
            if weight is not None and hasattr(weight, "detach"):
                w_shape = tuple(int(s) for s in weight.shape)
                if record.weight is None:
                    record.weight = weight.detach().to("cpu", torch.float32).numpy().copy()

            mtype = type(module).__name__
            if w_shape:
                has_bias = getattr(module, "bias", None) is not None
                if mtype.startswith("ConvTranspose"):
                    call_flops = _conv_transpose_flops(w_shape, call_in_shape, call_out_shape, bool(has_bias))
                elif mtype.startswith("Conv"):
                    call_flops = _conv_flops(w_shape, call_out_shape, bool(has_bias))
                elif mtype == "Linear":
                    in_elems = int(np.prod(call_in_shape)) if call_in_shape else 0
                    call_flops = _linear_flops(w_shape, in_elems, bool(has_bias))
                else:
                    in_elems = int(np.prod(call_in_shape)) if call_in_shape else 0
                    call_flops = _norm_flops(in_elems)
                record.total_flops += call_flops

        return hook

    for name, module in model.named_modules():
        if _is_profiled(module, include_batchnorm=include_batchnorm):
            record = _LayerRecord(name, module, order_counter)
            records[name] = record
            hooks.append(module.register_forward_hook(_make_hook(record)))

    try:
        with torch.no_grad():
            model(*sample_args)
    finally:
        for handle in hooks:
            handle.remove()
        model.train(was_training)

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

        flops = max(1, int(record.total_flops) // calibration_batch)  # single-inference FLOPs across all calls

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


def _validate_external_data_tensor(
    tensor: Any,
    model_dir: Path,
    external_flag: int,
    *,
    context: str = "model",
) -> Optional[Tuple[str, Path]]:
    """Verify an ONNX TensorProto's external-data reference stays strictly inside ``model_dir``.

    Returns ``(posix_location, resolved_path)`` when external data is used, or
    ``None`` for inline tensors.
    """
    import ntpath
    import os
    import stat
    from pathlib import PurePosixPath

    if getattr(tensor, "data_location", 0) != external_flag:
        return None

    tensor_name = getattr(tensor, "name", "") or "<unnamed>"
    ref_label = f"{context} / tensor {tensor_name!r}"

    ext_map: Dict[str, str] = {}
    for entry in getattr(tensor, "external_data", ()):
        ext_map[entry.key] = entry.value

    loc = ext_map.get("location", "")
    if not loc or not loc.strip():
        raise ValueError(f"ONNX external tensor ({ref_label}) has empty external_data location.")
    if "\x00" in loc or "\\" in loc or ntpath.splitdrive(loc)[0] or os.path.isabs(loc) or ntpath.isabs(loc):
        raise ValueError(
            f"Unsafe ONNX external data path {loc!r} in {ref_label}: "
            "absolute paths, drive letters, backslashes, or NUL bytes are not allowed."
        )
    posix_loc = PurePosixPath(loc)
    if posix_loc.is_absolute() or ".." in posix_loc.parts:
        raise ValueError(
            f"Unsafe ONNX external data path {loc!r} in {ref_label}: "
            "parent directory traversal outside model directory is rejected."
        )

    # Walk each path segment from model_dir so intermediate symlinks/reparse
    # escapes are rejected before final resolution.
    cursor = model_dir
    for part in posix_loc.parts:
        if part in ("", "."):
            continue
        cursor = cursor / part
        if cursor.is_symlink():
            target = cursor.resolve(strict=False)
            try:
                target.relative_to(model_dir)
            except ValueError as exc:
                raise ValueError(
                    f"Unsafe ONNX external data symlink {loc!r} in {ref_label} "
                    f"escapes model directory {model_dir}"
                ) from exc

    resolved = (model_dir / Path(*posix_loc.parts)).resolve(strict=False)
    try:
        resolved.relative_to(model_dir)
    except ValueError as exc:
        raise ValueError(
            f"Unsafe ONNX external data path {loc!r} in {ref_label} "
            f"resolves outside model directory {model_dir}"
        ) from exc

    if resolved.is_symlink():
        target = resolved.resolve(strict=False)
        try:
            target.relative_to(model_dir)
        except ValueError as exc:
            raise ValueError(
                f"Unsafe ONNX external data symlink {loc!r} in {ref_label} "
                f"escapes model directory {model_dir}"
            ) from exc

    if not resolved.is_file():
        raise ValueError(
            f"Missing or non-file ONNX external data reference {loc!r} in {ref_label} (resolved {resolved})."
        )
    st = resolved.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(
            f"Non-regular file ONNX external data reference {loc!r} in {ref_label}."
        )

    for int_key in ("offset", "length"):
        if int_key in ext_map:
            try:
                val = int(ext_map[int_key])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid ONNX external_data {int_key}={ext_map[int_key]!r} in {ref_label}"
                ) from exc
            if val < 0:
                raise ValueError(
                    f"Negative ONNX external_data {int_key}={val} in {ref_label}"
                )

    return posix_loc.as_posix(), resolved


def _read_regular_file_bytes(path: Path) -> bytes:
    """Open a resolved regular file safely (``O_NOFOLLOW`` where supported) and read bytes."""
    import os
    import stat

    pre_stat = path.stat()
    if not stat.S_ISREG(pre_stat.st_mode):
        raise ValueError(f"ONNX path is not a regular file: {path}")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        fd_stat = os.fstat(fd)
        if not stat.S_ISREG(fd_stat.st_mode):
            raise ValueError(f"ONNX path ceased to be a regular file during read: {path}")
        if pre_stat.st_ino and fd_stat.st_ino and (
            pre_stat.st_dev != fd_stat.st_dev or pre_stat.st_ino != fd_stat.st_ino
        ):
            raise ValueError(f"ONNX file identity changed concurrently during read: {path}")
        chunks: List[bytes] = []
        while True:
            buf = os.read(fd, 1024 * 1024)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _collect_external_data_refs(
    onnx_model: Any,
    model_dir: Path,
    external_flag: int,
) -> Dict[str, Path]:
    """Recursively validate all external-data tensors across graphs, subgraphs, and functions."""
    refs: Dict[str, Path] = {}
    visited_graphs: set[int] = set()
    graph_stack: List[Tuple[Any, str]] = []

    def _record_sparse(sparse: Any, ctx: str) -> None:
        if sparse is None:
            return
        for field_name in ("values", "indices"):
            sub_tensor = getattr(sparse, field_name, None)
            if sub_tensor is not None:
                res = _validate_external_data_tensor(
                    sub_tensor, model_dir, external_flag, context=f"{ctx} ({field_name})"
                )
                if res is not None:
                    refs[res[0]] = res[1]

    def _inspect_attributes(attrs: Any, ctx: str) -> None:
        for attr in attrs or ():
            attr_name = getattr(attr, "name", "") or "<attr>"
            attr_ctx = f"{ctx} / attr {attr_name!r}"
            if getattr(attr, "HasField", lambda _k: False)("t"):
                res = _validate_external_data_tensor(attr.t, model_dir, external_flag, context=attr_ctx)
                if res is not None:
                    refs[res[0]] = res[1]
            for t in getattr(attr, "tensors", ()):
                res = _validate_external_data_tensor(t, model_dir, external_flag, context=attr_ctx)
                if res is not None:
                    refs[res[0]] = res[1]
            if getattr(attr, "HasField", lambda _k: False)("sparse_tensor"):
                _record_sparse(attr.sparse_tensor, attr_ctx)
            for sp in getattr(attr, "sparse_tensors", ()):
                _record_sparse(sp, attr_ctx)
            if getattr(attr, "HasField", lambda _k: False)("g"):
                graph_stack.append((attr.g, f"{attr_ctx} / subgraph"))
            for idx, sub_g in enumerate(getattr(attr, "graphs", ())):
                graph_stack.append((sub_g, f"{attr_ctx} / subgraph[{idx}]"))

    if getattr(onnx_model, "HasField", lambda _k: False)("graph"):
        top_name = getattr(onnx_model.graph, "name", "") or "main"
        graph_stack.append((onnx_model.graph, f"graph {top_name!r}"))

    for f_idx, func in enumerate(getattr(onnx_model, "functions", ())):
        domain = getattr(func, "domain", "") or "<default>"
        fname = getattr(func, "name", "") or f"fn_{f_idx}"
        f_ctx = f"function {domain}::{fname}"
        _inspect_attributes(getattr(func, "attribute_proto", ()), f_ctx)
        for n_idx, node in enumerate(getattr(func, "node", ())):
            op = getattr(node, "op_type", "") or getattr(node, "name", "") or f"node_{n_idx}"
            _inspect_attributes(getattr(node, "attribute", ()), f"{f_ctx} / node {op!r}")

    while graph_stack:
        g, g_ctx = graph_stack.pop()
        g_id = id(g)
        if g_id in visited_graphs:
            continue
        visited_graphs.add(g_id)
        for init in getattr(g, "initializer", ()):
            res = _validate_external_data_tensor(init, model_dir, external_flag, context=g_ctx)
            if res is not None:
                refs[res[0]] = res[1]
        for sparse in getattr(g, "sparse_initializer", ()):
            _record_sparse(sparse, g_ctx)
        for n_idx, node in enumerate(getattr(g, "node", ())):
            op = getattr(node, "op_type", "") or getattr(node, "name", "") or f"node_{n_idx}"
            _inspect_attributes(getattr(node, "attribute", ()), f"{g_ctx} / node {op!r}")

    return refs


def _load_onnx_model_safely(path: str) -> Any:
    """Two-phase ONNX loader rejecting unsafe external-data references across graphs and functions.

    Reads the model protobuf once via an identity-checked descriptor, validates
    every external-data reference across the main graph, nested subgraph
    attributes, sparse tensors, and ``FunctionProto`` definitions, and copies
    validated external weight blobs into a private temporary directory before
    invoking ``onnx.load_external_data_for_model``.

    Residual threat-model limitation: on Windows, Python's ``os.open`` does not
    enforce ``O_NOFOLLOW`` against mid-open reparse points, leaving a brief
    TOCTOU window if an attacker has concurrent write access to the model
    directory. Untrusted ONNX models should reside in user-owned, non-shared
    directories.
    """
    import onnx
    import tempfile
    from pathlib import PurePosixPath

    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {path}")
    resolved_model = model_path.resolve(strict=True)
    if not resolved_model.is_file():
        raise ValueError(f"ONNX path is not a regular file: {path}")
    model_dir = resolved_model.parent

    raw_bytes = _read_regular_file_bytes(resolved_model)
    onnx_model = onnx.load_from_string(raw_bytes)
    external_flag = int(onnx.TensorProto.EXTERNAL)

    external_refs = _collect_external_data_refs(onnx_model, model_dir, external_flag)
    if external_refs:
        with tempfile.TemporaryDirectory(prefix="bitlens_onnx_stage_") as tmp_dir:
            staging_root = Path(tmp_dir).resolve(strict=True)
            for posix_loc, resolved_src in external_refs.items():
                rel_parts = PurePosixPath(posix_loc).parts
                dest = (staging_root / Path(*rel_parts)).resolve(strict=False)
                dest.relative_to(staging_root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                blob = _read_regular_file_bytes(resolved_src)
                with open(dest, "wb") as out_f:
                    out_f.write(blob)
            onnx.load_external_data_for_model(onnx_model, str(staging_root))
    return onnx_model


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

    onnx_model = _load_onnx_model_safely(path)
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

    def _attr_float(node: Any, attr_name: str, default: float) -> float:
        for attr in getattr(node, "attribute", ()):
            if attr.name == attr_name:
                return float(attr.f)
        return float(default)

    def _norm_pads(pads: List[int], spatial_dims: int) -> Tuple[Tuple[int, ...], Optional[Tuple[int, ...]]]:
        """Split ONNX pads=[s0..sk, e0..ek] into symmetric tuple or F.pad tail-first tuple."""
        if len(pads) < 2 * spatial_dims:
            pads = list(pads) + [0] * (2 * spatial_dims - len(pads))
        starts = pads[:spatial_dims]
        ends = pads[spatial_dims : 2 * spatial_dims]
        if starts == ends:
            return tuple(int(p) for p in starts), None
        # torch.nn.functional.pad expects (last_left, last_right, ..., first_left, first_right)
        fpad: List[int] = []
        for s, e in reversed(list(zip(starts, ends))):
            fpad.extend([int(s), int(e)])
        return (0,) * spatial_dims, tuple(fpad)

    class _OnnxModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.program: List[Dict[str, Any]] = []
            self.submodule_counter = 0
            self.buffer_counter = 0
            self.init_buffer_keys: Dict[str, str] = {}

        def _add_submodule(self, prefix: str, module: nn.Module) -> str:
            key = f"{prefix}_{self.submodule_counter}"
            self.submodule_counter += 1
            setattr(self, key, module)
            return key

        def _add_buffer(self, prefix: str, tensor: torch.Tensor) -> str:
            key = f"{prefix}_{self.buffer_counter}"
            self.buffer_counter += 1
            self.register_buffer(key, tensor)
            return key

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            env: Dict[str, torch.Tensor] = {
                orig_name: getattr(self, buf_key)
                for orig_name, buf_key in self.init_buffer_keys.items()
            }
            env[graph_input_names[0]] = x
            for op in self.program:
                kind = op["kind"]
                src = op["inputs"]
                out = op["output"]
                if kind == "Conv":
                    inp = env[src[0]]
                    if op.get("fpad"):
                        inp = F.pad(inp, op["fpad"])
                    env[out] = getattr(self, op["key"])(inp)
                elif kind == "Gemm":
                    env[out] = getattr(self, op["key"])(env[src[0]])
                elif kind == "LayerNormalization":
                    env[out] = getattr(self, op["key"])(env[src[0]])
                elif kind == "BatchNormalization":
                    v = env[src[0]]
                    scale = getattr(self, op["scale_key"])
                    shift = getattr(self, op["shift_key"])
                    c = int(scale.numel())
                    if v.ndim == 1:
                        if int(v.shape[0]) != c:
                            raise ValueError(
                                f"BatchNormalization channel mismatch: got {v.shape}, expected {c} channels"
                            )
                        view_shape = (c,)
                    elif v.ndim >= 2:
                        if int(v.shape[1]) != c:
                            raise ValueError(
                                f"BatchNormalization channel mismatch: got {v.shape}, expected C={c} at axis 1"
                            )
                        view_shape = (1, c) + (1,) * (v.ndim - 2)
                    else:
                        raise ValueError(f"BatchNormalization requires >=1D input, got {v.ndim}D")
                    env[out] = v * scale.reshape(view_shape) + shift.reshape(view_shape)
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
                    inp = env[src[0]]
                    if op.get("fpad"):
                        inp = F.pad(inp, op["fpad"], value=float("-inf"))
                    pool_fn = {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}[op["dims"]]
                    env[out] = pool_fn(inp, op["kernel"], stride=op["stride"], padding=op["pad"])
                elif kind == "AveragePool":
                    inp = env[src[0]]
                    if op.get("fpad"):
                        inp = F.pad(inp, op["fpad"])
                    pool_fn = {1: F.avg_pool1d, 2: F.avg_pool2d, 3: F.avg_pool3d}[op["dims"]]
                    env[out] = pool_fn(inp, op["kernel"], stride=op["stride"], padding=op["pad"])
                elif kind == "GlobalAveragePool":
                    v = env[src[0]]
                    spatial_dims = tuple(range(2, v.ndim))
                    env[out] = torch.mean(v, dim=spatial_dims, keepdim=True) if spatial_dims else v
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
                elif kind == "Constant":
                    env[out] = getattr(self, op["buf_key"])
                elif kind in ("Identity", "Dropout"):
                    env[out] = env[src[0]] if src else torch.empty(0, device=x.device)
                else:  # pragma: no cover - guarded during import
                    raise ValueError(f"Unsupported ONNX op during execution: {kind}")
            return env[graph_output_names[0]]

    module = _OnnxModule()
    for init_name, init_tensor in tensor_init.items():
        buf_key = module._add_buffer("init", init_tensor)
        module.init_buffer_keys[init_name] = buf_key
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
                if w.ndim not in (3, 4, 5):
                    raise ValueError(f"Unsupported ONNX Conv weight rank {w.ndim} (expected 3, 4, or 5)")
                spatial = w.ndim - 2
                conv_cls = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}[spatial]
                b = initializers[src[2]] if len(src) > 2 and src[2] in initializers else None
                pads_raw = _attr_ints(node, "pads", [0] * (2 * spatial))
                sym_pad, fpad = _norm_pads(pads_raw, spatial)
                strides = _attr_ints(node, "strides", [1] * spatial)
                dilations = _attr_ints(node, "dilations", [1] * spatial)
                groups = max(1, _attr_int(node, "group", 1))
                conv = conv_cls(
                    int(w.shape[1]) * groups,
                    int(w.shape[0]),
                    tuple(int(d) for d in w.shape[2:]),
                    stride=tuple(int(s) for s in strides[:spatial]),
                    padding=sym_pad,
                    dilation=tuple(int(d) for d in dilations[:spatial]),
                    groups=groups,
                    bias=b is not None,
                )
                conv.weight.data.copy_(torch.from_numpy(w))
                if b is not None:
                    conv.bias.data.copy_(torch.from_numpy(b))
                key = module._add_submodule("conv", conv)
                module.program.append({"kind": "Conv", "key": key, "inputs": src, "output": out, "fpad": fpad})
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
                gamma = initializers[src[1]].reshape(-1)
                beta = initializers[src[2]].reshape(-1)
                mean = initializers[src[3]].reshape(-1)
                var = initializers[src[4]].reshape(-1)
                if not (gamma.shape == beta.shape == mean.shape == var.shape) or gamma.size == 0:
                    raise ValueError(
                        f"BatchNormalization parameter shape mismatch: "
                        f"gamma={gamma.shape}, beta={beta.shape}, mean={mean.shape}, var={var.shape}"
                    )
                eps = _attr_float(node, "epsilon", 1e-5)
                inv_std = gamma / np.sqrt(np.maximum(var, 0.0) + eps)
                scale = torch.from_numpy(inv_std.astype(np.float32))
                shift = torch.from_numpy((beta - mean * inv_std).astype(np.float32))
                scale_key = module._add_buffer("bn_scale", scale)
                shift_key = module._add_buffer("bn_shift", shift)
                module.program.append(
                    {"kind": "BatchNormalization", "inputs": src, "output": out,
                     "scale_key": scale_key, "shift_key": shift_key}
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
                spatial = len(kernel)
                if spatial not in (1, 2, 3):
                    raise ValueError(f"Unsupported pooling rank {spatial} for {kind}")
                strides = _attr_ints(node, "strides", kernel)
                pads_raw = _attr_ints(node, "pads", [0] * (2 * spatial))
                sym_pad, fpad = _norm_pads(pads_raw, spatial)
                module.program.append(
                    {"kind": kind, "inputs": src, "output": out,
                     "dims": spatial,
                     "kernel": tuple(int(k) for k in kernel[:spatial]),
                     "stride": tuple(int(s) for s in strides[:spatial]),
                     "pad": sym_pad,
                     "fpad": fpad}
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
                buf_key = module._add_buffer("const", const_values[out])
                module.init_buffer_keys[out] = buf_key
                module.program.append({"kind": "Constant", "inputs": [], "output": out, "buf_key": buf_key})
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
