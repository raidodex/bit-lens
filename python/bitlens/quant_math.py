"""Simulated quantization, SQNR, kurtosis and outlier math for BitLens.

All functions are pure NumPy and never mutate their inputs. Every formula in
this module follows the BitLens mathematical specification exactly:

* Excess kurtosis ``K = m4 / (var^2 + eps) - 3``
* Outlier ratio ``Omega = max(|X|) / (median(|X|) + eps)``, where the median
  is taken over the non-zero support for zero-inflated tensors (post-ReLU)
* Symmetric per-channel quantization (weights, axis 0) and symmetric
  per-tensor quantization (1D normalization weights)
* Asymmetric per-tensor quantization (activations)
* ``SQNR = 10 log10( sum((T - mu)^2) / (sum((T - T_hat)^2) + 1e-12) )``,
  clamped to a maximum of 80 dB
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

#: Stabilizer used in denominators across the spec (1e-8).
EPS = 1e-8
#: Stabilizer added to the SQNR noise energy (1e-12).
SQNR_EPS = 1e-12
#: Maximum reported SQNR in dB (near-lossless tensors clamp here).
SQNR_CEILING_DB = 80.0
#: Layers above this outlier ratio are flagged as outlier sensitive.
OUTLIER_RATIO_THRESHOLD = 20.0
#: Layers above this excess kurtosis are flagged as outlier sensitive.
KURTOSIS_THRESHOLD = 15.0
#: Relative threshold below which an element counts as zero (|x| <= t * absMax).
NEAR_ZERO_REL = 1e-6
#: Fraction of near-zero elements above which medianAbs uses the non-zero support.
ZERO_INFLATION_FRACTION = 0.20
#: Number of histogram bins per tensor distribution.
HISTOGRAM_BINS = 128

#: Bit-width of weights and activations for each canonical or legacy mode.
PRECISION_WEIGHT_BITS: Dict[str, int] = {
    "FP32": 32,
    "FP16": 16,
    "W8A8": 8,
    "W4A8": 4,
    "W4A4": 4,
    "INT8": 8,
    "INT4": 4,
}
PRECISION_ACTIVATION_BITS: Dict[str, int] = {
    "FP32": 32,
    "FP16": 16,
    "W8A8": 8,
    "W4A8": 8,
    "W4A4": 4,
    "INT8": 8,
    "INT4": 4,
}
PRECISION_BITS: Dict[str, int] = dict(PRECISION_WEIGHT_BITS)


def _ensure_finite(arr: np.ndarray) -> np.ndarray:
    """Validate that all array elements are finite (reject NaN and Inf)."""
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Tensor contains non-finite (NaN or Inf) values")
    return arr


# ---------------------------------------------------------------------------
# Basic distribution statistics
# ---------------------------------------------------------------------------

def excess_kurtosis(x: np.ndarray) -> float:
    """Scale-invariant population excess kurtosis of a flattened tensor.

    Standardizes by ``sigma`` prior to the 4th power so very small-magnitude
    tensors keep their exact tail kurtosis without denominator distortion.
    """
    xf = _ensure_finite(np.asarray(x, dtype=np.float64).ravel())
    if xf.size == 0:
        return 0.0
    mu = float(xf.mean())
    std = float(xf.std())
    if std <= 1e-12:
        return 0.0
    z = (xf - mu) / std
    return float(np.mean(np.power(z, 4)) - 3.0)


def robust_median_abs(abs_x: np.ndarray) -> Tuple[float, float]:
    """Median of ``|X|`` with a post-ReLU zero-inflation guard.

    Rectified activations keep a large fraction of their mass at exactly
    zero, which drives the plain median of ``|X|`` to zero and inflates
    ``Omega`` by orders of magnitude (a toy post-ReLU tensor reaches
    ``Omega > 3000`` purely from its zero spike). When more than
    :data:`ZERO_INFLATION_FRACTION` (20%) of the elements satisfy
    ``|x| <= 1e-6 * absMax``, the median is computed strictly over the
    non-zero support ``|x| > 1e-6 * absMax``.

    Returns ``(median_abs, near_zero_fraction)``.
    """
    if abs_x.size == 0:
        return 0.0, 1.0
    abs_max = float(abs_x.max())
    if abs_max <= 0.0:
        return 0.0, 1.0
    near_zero = abs_x <= NEAR_ZERO_REL * abs_max
    zero_fraction = float(np.count_nonzero(near_zero)) / float(abs_x.size)
    if zero_fraction > ZERO_INFLATION_FRACTION:
        support = abs_x[~near_zero]
        if support.size:
            return float(np.median(support)), zero_fraction
    return float(np.median(abs_x)), zero_fraction


def outlier_ratio(x: np.ndarray) -> float:
    """Outlier ratio ``Omega = max(|X|) / (medianAbs + eps)``.

    ``Omega = 1`` for a uniform-magnitude tensor; ``Omega > 20`` means a few
    extreme values dominate the bulk of the distribution. ``medianAbs`` comes
    from :func:`robust_median_abs`, so zero-inflated post-ReLU tensors are
    measured over their non-zero support instead of spiking on the zero mass.
    """
    xf = _ensure_finite(np.asarray(x, dtype=np.float64).ravel())
    if xf.size == 0:
        return 0.0
    abs_x = np.abs(xf)
    abs_max = float(abs_x.max())
    median_abs, _ = robust_median_abs(abs_x)
    return abs_max / (median_abs + EPS)


def basic_stats(x: np.ndarray) -> Dict[str, float]:
    """Min / max / absMax / mean / std / medianAbs / p00_1 / p99_9 / K / Omega.

    ``p99_9`` and ``p99_99`` are percentiles of ``|X|`` (robust absmax
    bounds); ``p00_1`` is the 0.1st percentile of the signed values and
    captures the true lower tail for skewed tensors, so clip-zone rendering
    never shades a zone the data does not actually occupy. ``medianAbs`` uses
    the zero-inflation guard from :func:`robust_median_abs`, which keeps it
    consistent with the reported ``outlierRatio``. Std uses the population
    normalization (``ddof=0``). The returned dictionary keys mirror the
    ``TensorDistribution`` fields of :mod:`bitlens.schema`.
    """
    xf = _ensure_finite(np.asarray(x, dtype=np.float64).ravel())
    if xf.size == 0:
        return {
            "min": 0.0, "max": 0.0, "abs_max": 0.0, "mean": 0.0, "std": 0.0,
            "median_abs": 0.0, "p00_1": 0.0, "p99_9": 0.0, "p99_99": 0.0,
            "kurtosis": 0.0, "outlier_ratio": 0.0,
        }
    abs_x = np.abs(xf)
    median_abs, _ = robust_median_abs(abs_x)
    return {
        "min": float(xf.min()),
        "max": float(xf.max()),
        "abs_max": float(abs_x.max()),
        "mean": float(xf.mean()),
        "std": float(xf.std()),
        "median_abs": median_abs,
        "p00_1": float(np.percentile(xf, 0.1)),
        "p99_9": float(np.percentile(abs_x, 99.9)),
        "p99_99": float(np.percentile(abs_x, 99.99)),
        "kurtosis": excess_kurtosis(xf),
        "outlier_ratio": outlier_ratio(xf),
    }


def histogram_128(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """128-bin linear histogram spanning ``[min(X), max(X)]``.

    Returns ``(bin_edges, bin_counts)`` where ``bin_edges`` has 129 entries and
    ``bin_counts`` has 128 entries whose sum equals ``len(X)``. Degenerate
    constant tensors are widened to ``[c - 0.5, c + 0.5]`` so the edges stay
    strictly increasing.
    """
    xf = _ensure_finite(np.asarray(x, dtype=np.float64).ravel())
    lo = float(xf.min()) if xf.size else 0.0
    hi = float(xf.max()) if xf.size else 0.0
    if hi <= lo:
        center = (lo + hi) / 2.0
        lo, hi = center - 0.5, center + 0.5
    counts, edges = np.histogram(xf, bins=HISTOGRAM_BINS, range=(lo, hi))
    return edges, counts.astype(np.int64)


def is_outlier_sensitive(activation_outlier_ratio: float, activation_kurtosis: float) -> bool:
    """True when ``Omega > 20`` or excess kurtosis ``> 15`` on activations."""
    return bool(
        activation_outlier_ratio > OUTLIER_RATIO_THRESHOLD
        or activation_kurtosis > KURTOSIS_THRESHOLD
    )


# ---------------------------------------------------------------------------
# Simulated quantizers
# ---------------------------------------------------------------------------

def quantize_fp16(t: np.ndarray) -> np.ndarray:
    """Simulate IEEE-754 binary16 storage by a round-trip through float16."""
    return _ensure_finite(np.asarray(t, dtype=np.float32)).astype(np.float16).astype(np.float32)


def quantize_symmetric_per_channel(
    t: np.ndarray, bits: int, axis: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric integer quantization, per-channel along ``axis``.

    Implements ``s_c = max(|T_c|) / (q_max + eps)`` with
    ``q_max = 2^(bits-1) - 1`` and
    ``T_hat_c = s_c * clamp(round(T_c / s_c), -q_max, q_max)``.

    Returns ``(dequantized_tensor, per_channel_scales)``. All-zero channels get
    a unit scale so they round-trip to exactly zero instead of dividing by 0.
    """
    xf = _ensure_finite(np.asarray(t, dtype=np.float32))
    q_max = 2 ** (bits - 1) - 1
    if xf.ndim == 0:
        xf = xf.reshape(1)
    # Group channel ``axis`` with the leading dimension so one vectorized pass
    # handles Conv2d (C_out, C_in, kH, kW), Linear (C_out, C_in) and
    # LayerNorm (C,) weights identically.
    if axis != 0:
        xf = np.moveaxis(xf, axis, 0)
    orig_shape = xf.shape
    channels = xf.reshape(xf.shape[0], -1).astype(np.float64)
    abs_max = np.abs(channels).max(axis=1, keepdims=True)
    scales = abs_max / (q_max + EPS)
    scales = np.where(scales <= 0.0, 1.0, scales)
    codes = np.clip(np.round(channels / scales), -q_max, q_max)
    dequant = (codes * scales).astype(np.float32).reshape(orig_shape)
    if dequant.shape != np.asarray(t).shape:
        dequant = np.moveaxis(dequant, 0, axis)
    return dequant, scales.ravel().astype(np.float32)


def quantize_symmetric_per_tensor(
    t: np.ndarray, bits: int
) -> Tuple[np.ndarray, float]:
    """Symmetric integer quantization with a single scale for the whole tensor.

    1D normalization weights (``nn.LayerNorm`` / ``nn.BatchNorm`` /
    ``nn.GroupNorm`` gamma vectors) are quantized per-tensor: per-channel
    quantization along axis 0 would hand every element its own scale and
    trivially round-trip at 80 dB, hiding the real degradation a deployment
    sees. Returns ``(dequantized_tensor, scale)``.
    """
    xf = np.asarray(t, dtype=np.float32)
    if xf.ndim == 0:
        xf = xf.reshape(1)
    orig_shape = xf.shape
    dequant, scales = quantize_symmetric_per_channel(xf.reshape(1, -1), bits, axis=0)
    return dequant.reshape(orig_shape), float(scales[0])


def quantize_asymmetric_per_tensor(
    t: np.ndarray, bits: int
) -> Tuple[np.ndarray, float, int]:
    """Asymmetric (zero-point) per-tensor quantization with guaranteed zero.

    Extends ``[lo, hi]`` to ``[min(lo, 0.0), max(hi, 0.0)]`` so floating-point
    ``0.0`` always lands cleanly inside ``0 .. 2^bits - 1``. Rejects NaN/Inf.
    """
    xf = _ensure_finite(np.asarray(t, dtype=np.float64))
    if xf.size == 0:
        return np.asarray(t, dtype=np.float32).copy(), 1.0, 0
    if bits not in (4, 8):
        raise ValueError(f"Unsupported integer bit-width: {bits}")
    q_min = 0
    q_max = 2 ** bits - 1
    lo = min(float(xf.min()), 0.0)
    hi = max(float(xf.max()), 0.0)
    span = hi - lo
    if span <= 1e-12:
        return np.zeros_like(xf, dtype=np.float32), 1.0, q_min
    scale = span / float(q_max)
    zero_point = int(np.clip(np.round(-lo / scale), q_min, q_max))
    codes = np.clip(np.round(xf / scale) + zero_point, q_min, q_max)
    dequant = (codes - zero_point) * scale
    return dequant.astype(np.float32), float(scale), zero_point


def symmetric_grid(scale: float, bits: int) -> np.ndarray:
    """Dequantized level values ``k * s`` for codes ``-q_max .. q_max``."""
    q_max = 2 ** (bits - 1) - 1
    codes = np.arange(-q_max, q_max + 1, dtype=np.float64)
    return codes * scale


def asymmetric_grid(scale: float, zero_point: int, bits: int) -> np.ndarray:
    """Dequantized level values ``s * (k - z)`` for codes ``0 .. 2^bits - 1``."""
    q_max = 2 ** bits - 1
    codes = np.arange(0, q_max + 1, dtype=np.float64)
    return (codes - zero_point) * scale


# ---------------------------------------------------------------------------
# Signal-to-quantization-noise ratio
# ---------------------------------------------------------------------------

def sqnr_db(signal: np.ndarray, recon: np.ndarray) -> float:
    """SQNR in dB between a reference tensor and its quantized reconstruction.

    ``SQNR = 10 log10( sum((T - mu_T)^2) / (sum((T - T_hat)^2) + 1e-12) )``.

    The numerator removes the DC component so zero-centered noise is measured
    against AC signal energy. The result is clamped to 80 dB. A constant
    signal that reconstructs exactly returns 80 dB; a constant signal with any
    residual error returns 0 dB (there is no AC energy to mask the noise).
    """
    s = np.asarray(signal, dtype=np.float64).ravel()
    r = np.asarray(recon, dtype=np.float64).ravel()
    if s.size != r.size:
        raise ValueError("sqnr_db expects tensors of identical size")
    if s.size == 0:
        return SQNR_CEILING_DB
    signal_ac = float(np.sum(np.power(s - s.mean(), 2)))
    noise = float(np.sum(np.power(s - r, 2))) + SQNR_EPS
    if signal_ac <= SQNR_EPS:
        return SQNR_CEILING_DB if noise <= SQNR_EPS else 0.0
    value = 10.0 * np.log10(signal_ac / noise)
    return float(min(value, SQNR_CEILING_DB))


def combined_sqnr_db(
    weight: np.ndarray,
    weight_recon: np.ndarray,
    activation: np.ndarray,
    activation_recon: np.ndarray,
) -> float:
    """Energy-weighted SQNR across both the weight and activation tensors.

    ``10 log10( (E_ac(W) + E_ac(X)) / (E_err(W) + E_err(X) + 1e-12) )`` where
    ``E_ac`` is DC-removed signal energy and ``E_err`` is quantization error
    energy. The layer-level noise budget adds, which is how quantization error
    actually accumulates through a linear layer. Clamped to 80 dB.
    """
    w = np.asarray(weight, dtype=np.float64).ravel()
    wr = np.asarray(weight_recon, dtype=np.float64).ravel()
    a = np.asarray(activation, dtype=np.float64).ravel()
    ar = np.asarray(activation_recon, dtype=np.float64).ravel()
    signal = float(np.sum(np.power(w - w.mean(), 2))) + float(
        np.sum(np.power(a - a.mean(), 2))
    )
    noise = (
        float(np.sum(np.power(w - wr, 2)))
        + float(np.sum(np.power(a - ar, 2)))
        + SQNR_EPS
    )
    if signal <= SQNR_EPS:
        return SQNR_CEILING_DB if noise <= SQNR_EPS else 0.0
    value = 10.0 * np.log10(signal / noise)
    return float(min(value, SQNR_CEILING_DB))


# ---------------------------------------------------------------------------
# Recommendation engine
# ---------------------------------------------------------------------------

REC_SMOOTHQUANT = "SmoothQuant (alpha=0.5) or Dynamic Per-Token Activation Quantization"
REC_KEEP_INT8 = "Keep Layer in INT8/FP16 (High INT4 Weight Degradation)"
REC_W4A8 = "Safe for INT4 Weights + INT8 Activations (W4A8)"
REC_W8A8 = "Standard W8A8 Per-Channel Quantization"
REC_OUTLIER_INT8 = "Outlier-Sensitive Activations: Keep INT8 (W8A8) Until Outliers Are Mitigated"


def recommend_precision(
    weight_sqnr_int4_db: float,
    activation_sqnr_int8_db: float,
    activation_outlier_ratio: float,
    activation_kurtosis: float = 0.0,
) -> Tuple[str, str]:
    """Actionable per-layer recommendation following the BitLens decision tree.

    1. Outlier-sensitive activations (``Omega > 20`` or excess kurtosis
       ``> 15``):

       a. Activation INT8 SQNR ``< 22 dB``: SmoothQuant or dynamic per-token
          activation quantization (keep FP16).
       b. Otherwise the layer still carries a documented outlier warning and
          stays at INT8: an outlier-sensitive layer is never sent to INT4, so
          ``isOutlierSensitive`` and ``recommendationNote`` can never
          contradict each other.
    2. Weight INT4 SQNR ``< 14 dB``: keep the layer in INT8/FP16.
    3. Weight INT4 SQNR ``>= 20 dB`` and activation INT8 SQNR ``>= 28 dB``:
       W4A8 is safe.
    4. Otherwise: standard W8A8 per-channel quantization.

    Returns ``(precision_mode, note)``.
    """
    sensitive = is_outlier_sensitive(activation_outlier_ratio, activation_kurtosis)
    if sensitive:
        if activation_sqnr_int8_db < 22.0:
            return "FP16", REC_SMOOTHQUANT
        return "W8A8", REC_OUTLIER_INT8
    if weight_sqnr_int4_db < 14.0:
        return "W8A8", REC_KEEP_INT8
    if weight_sqnr_int4_db >= 20.0 and activation_sqnr_int8_db >= 28.0:
        return "W4A8", REC_W4A8
    return "W8A8", REC_W8A8
