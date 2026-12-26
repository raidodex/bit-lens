"""Flash weight calculator and Peak Activation SRAM liveness waterfall solver.

During sequential inference on an MCU runtime (TFLite Micro, CMSIS-NN,
Edge Impulse) executing layer ``i`` requires both its input activation buffer
and its output activation buffer to be resident in SRAM simultaneously. The
planner below walks the execution graph, computes the per-layer working set and
finds the peak (the "liveness waterfall" the studio renders as a skyline).

Formulas (BitLens memory specification):

* ``Flash_i(b_W) = ceil(P_i * b_W / 8) + ScaleOverhead_i(b_W)`` where the
  scale overhead is ``4 * C_out`` bytes of FP32 per-channel scales when
  ``b_W`` is 8 or 4 for multi-dimensional weights, and a single ``4`` byte
  FP32 scale for 1D normalization weights (LayerNorm / BatchNorm / GroupNorm
  gamma vectors quantize per-tensor), so a 32-element LayerNorm never spends
  more Flash at INT8 (36 B) than at FP32 (128 B).
* ``SRAM_i(b_A) = ceil((E_in_i + E_out_i) * b_A / 8)``.
* ``PeakSRAM = max_i SRAM_i``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from .quant_math import PRECISION_BITS

CANONICAL_PRECISIONS = ("FP32", "FP16", "W8A8", "W4A8", "W4A4")
_LEGACY_PRECISION_ALIASES: Dict[str, str] = {
    "FP32": "FP32",
    "FP16": "FP16",
    "W8A8": "W8A8",
    "INT8": "W8A8",
    "W4A8": "W4A8",
    "W4A4": "W4A4",
    "INT4": "W4A4",
}
PRECISION_WEIGHT_BITS: Dict[str, int] = {
    "FP32": 32,
    "FP16": 16,
    "W8A8": 8,
    "W4A8": 4,
    "W4A4": 4,
}
PRECISION_ACTIVATION_BITS: Dict[str, int] = {
    "FP32": 32,
    "FP16": 16,
    "W8A8": 8,
    "W4A8": 8,
    "W4A4": 4,
}


def normalize_precision(precision: str) -> str:
    """Validate and normalize a precision mode (accepting legacy INT8/INT4 aliases)."""
    if not isinstance(precision, str):
        raise ValueError(f"Unsupported precision mode {precision!r}; expected one of {CANONICAL_PRECISIONS}")
    canonical = _LEGACY_PRECISION_ALIASES.get(precision)
    if canonical is None:
        raise ValueError(
            f"Unsupported precision mode {precision!r}; expected one of {CANONICAL_PRECISIONS} (or legacy INT8/INT4)"
        )
    return canonical


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def weight_flash_bytes(
    param_count: int, precision: str, out_channels: int, weight_ndim: int = 2
) -> int:
    """Flash bytes for one layer's weights at ``precision``.

    Includes the FP32 scale overhead for integer precisions: ``4`` bytes per
    output channel for per-channel quantization (multi-dimensional weights),
    or one ``4`` byte scale for per-tensor quantization (``weight_ndim <= 1``,
    the 1D normalization gammas). FP32 and FP16 need no separate scale
    factors.
    """
    canonical = normalize_precision(precision)
    bits = PRECISION_WEIGHT_BITS[canonical]
    base = _ceil_div(int(param_count) * bits, 8)
    if bits in (8, 4):
        overhead = 4 if weight_ndim <= 1 else 4 * int(out_channels)
    else:
        overhead = 0
    return base + overhead


def working_sram_bytes(in_elements: int, out_elements: int, precision: str) -> int:
    """Working set SRAM bytes for one layer at an activation bit-width.

    The input and output activation buffers are simultaneously alive while the
    layer executes, so both are charged at the mode's activation bit-width
    (e.g., 8 bits for ``W8A8`` and ``W4A8``; 4 bits for ``W4A4``).
    """
    canonical = normalize_precision(precision)
    bits = PRECISION_ACTIVATION_BITS[canonical]
    total_elements = int(in_elements) + int(out_elements)
    return _ceil_div(total_elements * bits, 8)


@dataclass
class LayerMemoryEntry:
    """One row of the liveness waterfall timeline."""

    index: int
    name: str
    in_elements: int
    out_elements: int
    precision: str
    flash_bytes: int
    working_sram_bytes: int


@dataclass
class MemoryPlan:
    """Result of the liveness waterfall solve across a full network."""

    entries: List[LayerMemoryEntry]
    total_flash_bytes: int
    peak_sram_bytes: int
    peak_layer_index: int
    peak_layer_name: str

    def to_json(self) -> Dict[str, object]:
        return {
            "totalFlashBytes": self.total_flash_bytes,
            "peakSramBytes": self.peak_sram_bytes,
            "peakLayerIndex": self.peak_layer_index,
            "peakLayerName": self.peak_layer_name,
        }


def plan_memory(
    layers: Sequence[Dict[str, object]],
) -> MemoryPlan:
    """Solve the liveness waterfall for a mixed-precision layer plan.

    Each entry of ``layers`` is a dict with keys ``name``, ``param_count``,
    ``out_channels``, ``in_elements``, ``out_elements`` and ``precision``
    (one of ``FP32`` / ``FP16`` / ``INT8`` / ``INT4``), plus the optional
    ``weight_ndim`` (defaults to 2; pass ``1`` for 1D normalization weights
    quantized per-tensor). Layers are visited in execution order; the peak
    SRAM is the largest simultaneous input+output working set encountered
    anywhere in the waterfall.
    """
    entries: List[LayerMemoryEntry] = []
    total_flash = 0
    peak_sram = -1
    peak_index = -1
    peak_name = ""
    for i, layer in enumerate(layers):
        name = str(layer.get("name", f"layer_{i}"))
        param_count = int(layer.get("param_count", 0))  # type: ignore[arg-type]
        out_channels = int(layer.get("out_channels", 0))  # type: ignore[arg-type]
        in_elements = int(layer.get("in_elements", 0))  # type: ignore[arg-type]
        out_elements = int(layer.get("out_elements", 0))  # type: ignore[arg-type]
        precision = str(layer.get("precision", "FP32"))
        weight_ndim = int(layer.get("weight_ndim", 2))  # type: ignore[arg-type]
        flash = weight_flash_bytes(param_count, precision, out_channels, weight_ndim)
        sram = working_sram_bytes(in_elements, out_elements, precision)
        entries.append(
            LayerMemoryEntry(
                index=i,
                name=name,
                in_elements=in_elements,
                out_elements=out_elements,
                precision=precision,
                flash_bytes=flash,
                working_sram_bytes=sram,
            )
        )
        total_flash += flash
        if sram > peak_sram:
            peak_sram = sram
            peak_index = i
            peak_name = name
    if peak_index < 0:
        peak_sram = 0
    return MemoryPlan(
        entries=entries,
        total_flash_bytes=total_flash,
        peak_sram_bytes=peak_sram,
        peak_layer_index=peak_index,
        peak_layer_name=peak_name,
    )
