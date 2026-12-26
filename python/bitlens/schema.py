"""Typed dataclasses and JSON serializer for the BitLens profile schema (v1.0.0).

The JSON produced by this module matches the TypeScript interfaces declared in
``src/types/bitlens-schema.ts`` field-for-field and key-for-key. Field names
are snake_case in Python and serialized to camelCase on the wire.

A ``.bitlens.json`` document is a single :class:`BitLensProfile` serialized with
:data:`SCHEMA_VERSION` ``"1.0.0"``. The web studio consumes the exact same
document, so any change here must be mirrored in the TypeScript schema.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

SCHEMA_VERSION = "1.1.0"
SUPPORTED_SCHEMA_VERSIONS = ("1.0.0", "1.1.0")

#: The canonical precision modes understood by both Python and the studio.
PRECISION_MODES: Sequence[str] = ("FP32", "FP16", "W8A8", "W4A8", "W4A4")

#: Accepted precision inputs including legacy v1.0.0 aliases.
VALID_PRECISION_INPUTS: Sequence[str] = ("FP32", "FP16", "W8A8", "W4A8", "W4A4", "INT8", "INT4")

#: Number of histogram bins emitted for every tensor distribution.
HISTOGRAM_BIN_COUNT = 128


def _sig(value: float, digits: int = 6) -> float:
    """Round a float to ``digits`` significant digits for compact JSON payloads.

    Using significant digits (instead of fixed decimal places) keeps very small
    values (e.g. ``1.23e-7`` standard deviations) readable instead of collapsing
    them to zero.
    """
    if value == 0.0 or value != value:  # zero or NaN pass through untouched
        return value
    return float(f"%.{digits}g" % value)


@dataclass
class PrecisionMetrics:
    """Simulated quantization cost/quality for one layer at one precision mode.

    ``flash_bytes`` is the layer weight footprint in Flash and
    ``working_sram_bytes`` is the input+output activation working set in SRAM
    when both weights and activations run at this mode's bit-width.
    """

    weight_sqnr_db: float
    activation_sqnr_db: float
    combined_sqnr_db: float
    flash_bytes: int
    working_sram_bytes: int

    def to_json(self) -> Dict[str, Any]:
        return {
            "weightSqnrDb": _sig(self.weight_sqnr_db),
            "activationSqnrDb": _sig(self.activation_sqnr_db),
            "combinedSqnrDb": _sig(self.combined_sqnr_db),
            "flashBytes": int(self.flash_bytes),
            "workingSramBytes": int(self.working_sram_bytes),
        }


@dataclass
class TensorDistribution:
    """Distribution summary of one tensor (weight or activation).

    ``histogram_bins`` holds ``HISTOGRAM_BIN_COUNT + 1`` linearly spaced edges
    spanning ``[min, max]`` and ``histogram_counts`` holds the matching
    ``HISTOGRAM_BIN_COUNT`` frequencies so the studio can render the exact
    histogram without shipping the raw tensor. ``p99_9`` is the 99.9th
    percentile of ``|X|`` (robust absmax bound) while ``p00_1`` is the 0.1st
    percentile of the signed values, which together bound the two-sided
    percentile clip zone; ``p00_1`` defaults to ``0.0`` when absent so
    profiles written before the field existed keep rendering correctly.
    """

    shape: List[int]
    num_elements: int
    min: float
    max: float
    abs_max: float
    mean: float
    std: float
    median_abs: float
    p99_9: float
    kurtosis: float
    outlier_ratio: float
    p00_1: float = 0.0
    histogram_bins: List[float] = field(default_factory=list)
    histogram_counts: List[int] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {
            "shape": [int(s) for s in self.shape],
            "numElements": int(self.num_elements),
            "min": _sig(self.min),
            "max": _sig(self.max),
            "absMax": _sig(self.abs_max),
            "mean": _sig(self.mean),
            "std": _sig(self.std),
            "medianAbs": _sig(self.median_abs),
            "p99_9": _sig(self.p99_9),
            "kurtosis": _sig(self.kurtosis),
            "outlierRatio": _sig(self.outlier_ratio),
            "p00_1": _sig(self.p00_1),
            "histogramBins": [_sig(b, 5) for b in self.histogram_bins],
            "histogramCounts": [int(c) for c in self.histogram_counts],
        }


@dataclass
class LayerProfile:
    """Everything the studio knows about one profiled layer."""

    index: int
    name: str
    module_type: str
    param_count: int
    flops: int
    weight_dist: TensorDistribution
    activation_dist: TensorDistribution
    metrics_by_precision: Dict[str, PrecisionMetrics]
    is_outlier_sensitive: bool
    recommended_precision: str
    recommendation_note: str

    def to_json(self) -> Dict[str, Any]:
        return {
            "index": int(self.index),
            "name": self.name,
            "moduleType": self.module_type,
            "paramCount": int(self.param_count),
            "flops": int(self.flops),
            "weightDist": self.weight_dist.to_json(),
            "activationDist": self.activation_dist.to_json(),
            "metricsByPrecision": {
                mode: self.metrics_by_precision[mode].to_json()
                for mode in PRECISION_MODES
                if mode in self.metrics_by_precision
            },
            "isOutlierSensitive": bool(self.is_outlier_sensitive),
            "recommendedPrecision": self.recommended_precision,
            "recommendationNote": self.recommendation_note,
        }


@dataclass
class HardwareTargetSpec:
    """A hardware budget the planner solves against."""

    id: str
    name: str
    max_flash_bytes: int
    max_sram_bytes: int
    supported_precisions: List[str]

    def to_json(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "maxFlashBytes": int(self.max_flash_bytes),
            "maxSramBytes": int(self.max_sram_bytes),
            "supportedPrecisions": list(self.supported_precisions),
        }


@dataclass
class BitLensProfile:
    """Root document of a ``.bitlens.json`` file."""

    model_name: str
    timestamp: str
    input_shape: List[int]
    total_params: int
    total_flops: int
    default_hardware_target: str
    layers: List[LayerProfile]
    schema_version: str = SCHEMA_VERSION

    def to_json(self) -> Dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "modelName": self.model_name,
            "timestamp": self.timestamp,
            "inputShape": [int(s) for s in self.input_shape],
            "totalParams": int(self.total_params),
            "totalFlops": int(self.total_flops),
            "defaultHardwareTarget": self.default_hardware_target,
            "layers": [layer.to_json() for layer in self.layers],
        }


def now_iso_utc() -> str:
    """UTC timestamp in ISO-8601 with an explicit ``Z`` offset marker."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def profile_to_json_string(profile: BitLensProfile, indent: int = 2) -> str:
    """Serialize a profile to the canonical ``.bitlens.json`` text."""
    return json.dumps(profile.to_json(), indent=indent, allow_nan=False)


def profile_to_json_file(profile: BitLensProfile, path: str | Path) -> Path:
    """Write a profile to ``path`` and return the resolved path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(profile_to_json_string(profile), encoding="utf-8")
    return out
