"""Unit tests for the BitLens quantization math.

Covers SQNR values, symmetric and asymmetric quantization grids, outlier
flagging, kurtosis, histogram shape and the recommendation engine. These
tests are numpy-only and run without torch installed.
"""

from __future__ import annotations

import numpy as np
import pytest

from bitlens import quant_math as qm


# ---------------------------------------------------------------------------
# Basic statistics
# ---------------------------------------------------------------------------

class TestBasicStats:
    def test_gaussian_kurtosis_near_zero(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.standard_normal(200_000)
        assert abs(qm.excess_kurtosis(x)) < 0.1

    def test_kurtosis_detects_heavy_tails(self) -> None:
        rng = np.random.default_rng(12)
        x = rng.standard_normal(100_000) * 0.05
        x[::50_000] = 25.0  # four extreme spikes
        assert qm.excess_kurtosis(x) > 15.0

    def test_outlier_ratio_uniform_tensor_is_one(self) -> None:
        x = np.full(1024, 0.5, dtype=np.float32)
        assert qm.outlier_ratio(x) == pytest.approx(1.0, rel=1e-4)

    def test_outlier_ratio_spike(self) -> None:
        rng = np.random.default_rng(13)
        x = rng.standard_normal(100_000) * 0.1
        x[123] = 42.0
        # median(|x|) ~= 0.067 for sigma=0.1 -> Omega ~= 42 / 0.067 >> 20
        assert qm.outlier_ratio(x) > 20.0

    def test_robust_median_abs_support_fraction(self) -> None:
        rng = np.random.default_rng(26)
        # Post-ReLU-like tensor: ~50% exact zeros.
        x = np.maximum(rng.standard_normal(20_000), 0.0)
        median, zero_fraction = qm.robust_median_abs(np.abs(x))
        assert 0.4 < zero_fraction < 0.6
        # Median of the half-normal support, not the zero spike.
        support = np.abs(x)[np.abs(x) > 1e-6 * float(np.abs(x).max())]
        assert median == pytest.approx(float(np.median(support)), rel=1e-9)
        assert median > 0.0

    def test_post_relu_zero_inflation_no_longer_flags(self) -> None:
        rng = np.random.default_rng(27)
        # Post-ReLU activations of a gaussian stream: the plain median(|X|)
        # is 0, which used to inflate Omega past 3000. The support-based
        # median keeps Omega at the physical absmax/median ratio (< 20).
        x = np.maximum(rng.standard_normal(64_000) * 0.85, 0.0)
        omega = qm.outlier_ratio(x)
        assert 1.0 < omega < 20.0
        stats = qm.basic_stats(x)
        assert stats["outlier_ratio"] == pytest.approx(omega)
        assert stats["median_abs"] > 0.0

    def test_zero_inflated_tensor_with_real_spike_still_flags(self) -> None:
        rng = np.random.default_rng(28)
        x = (rng.standard_normal(50_000) * 0.1) * (rng.random(50_000) > 0.4)
        x[777] = 42.0  # 40% zeros plus a genuine extreme outlier
        assert qm.outlier_ratio(x) > 20.0

    def test_below_threshold_zero_fraction_uses_plain_median(self) -> None:
        rng = np.random.default_rng(29)
        x = rng.standard_normal(10_000)  # ~0% zeros
        median, zero_fraction = qm.robust_median_abs(np.abs(x))
        assert zero_fraction <= 0.20
        assert median == pytest.approx(float(np.median(np.abs(x))), rel=1e-9)

    def test_basic_stats_fields(self) -> None:
        x = np.array([[-1.0, 0.0], [0.5, 2.5]], dtype=np.float32)
        stats = qm.basic_stats(x)
        assert stats["min"] == -1.0
        assert stats["max"] == 2.5
        assert stats["abs_max"] == 2.5
        assert stats["mean"] == pytest.approx(0.5)
        assert stats["std"] == pytest.approx(np.std(x), rel=1e-5)
        # 50% of this tensor is zero, so medianAbs is computed over the
        # non-zero support {0.5, 1.0, 2.5} -> 1.0 (not the plain 0.75).
        assert stats["median_abs"] == pytest.approx(1.0)
        assert 2.0 < stats["p99_9"] <= 2.5
        assert 2.0 < stats["p99_99"] <= 2.5
        # p00_1 is the 0.1st percentile of the signed values.
        assert stats["p00_1"] == pytest.approx(float(np.percentile(x, 0.1)), rel=1e-6)

    def test_basic_stats_p00_1_left_skew(self) -> None:
        rng = np.random.default_rng(30)
        x = rng.standard_normal(100_000)
        x[:100] -= 8.0  # heavy left tail
        stats = qm.basic_stats(x)
        assert stats["p00_1"] < -4.0  # captures the real left tail
        assert stats["p00_1"] >= stats["min"]
        assert stats["p99_9"] > 0.0

    def test_histogram_shape_and_counts(self) -> None:
        rng = np.random.default_rng(14)
        x = rng.standard_normal(50_000)
        edges, counts = qm.histogram_128(x)
        assert len(edges) == 129
        assert len(counts) == 128
        assert int(counts.sum()) == 50_000
        assert edges[0] == pytest.approx(float(x.min()))
        assert edges[-1] == pytest.approx(float(x.max()))
        assert np.all(np.diff(edges) > 0)

    def test_histogram_constant_tensor_widens(self) -> None:
        edges, counts = qm.histogram_128(np.full(64, 3.0))
        assert len(edges) == 129
        assert edges[0] < 3.0 < edges[-1]
        assert int(counts.sum()) == 64


# ---------------------------------------------------------------------------
# Symmetric per-channel quantization (weights)
# ---------------------------------------------------------------------------

class TestSymmetricQuant:
    def test_int8_step_size_matches_absmax_over_127(self) -> None:
        w = np.zeros((2, 3), dtype=np.float32)
        w[0, :] = np.linspace(-0.5, 0.5, 3)
        w[1, :] = np.linspace(-1.0, 1.0, 3)
        dequant, scales = qm.quantize_symmetric_per_channel(w, 8)
        assert scales[0] == pytest.approx(0.5 / 127, rel=1e-5)
        assert scales[1] == pytest.approx(1.0 / 127, rel=1e-5)
        assert dequant.shape == w.shape

    def test_int4_codes_land_on_grid(self) -> None:
        rng = np.random.default_rng(15)
        w = rng.standard_normal((4, 16)).astype(np.float32) * 0.3
        dequant, scales = qm.quantize_symmetric_per_channel(w, 4)
        q_max = 7
        for c in range(w.shape[0]):
            s = scales[c]
            codes = np.round(dequant[c] / s)
            assert np.all(np.abs(codes) <= q_max + 1e-3)
            assert np.allclose(dequant[c], codes * s, atol=1e-6)

    def test_zero_channel_round_trips_exactly(self) -> None:
        w = np.zeros((3, 5), dtype=np.float32)
        w[1] = 0.25
        dequant, _ = qm.quantize_symmetric_per_channel(w, 8)
        assert np.all(dequant[0] == 0.0)
        assert np.all(dequant[2] == 0.0)

    def test_per_channel_beats_per_tensor_on_skewed_channels(self) -> None:
        rng = np.random.default_rng(16)
        w = np.zeros((2, 4096), dtype=np.float32)
        w[0] = rng.standard_normal(4096) * 0.01  # tiny channel
        w[1] = rng.standard_normal(4096) * 1.0  # large channel
        per_channel, _ = qm.quantize_symmetric_per_channel(w, 8)
        scale_shared = float(np.abs(w).max()) / 127
        per_tensor = np.clip(np.round(w / scale_shared), -127, 127) * scale_shared
        assert qm.sqnr_db(w, per_channel) > qm.sqnr_db(w, per_tensor)

    def test_4d_conv_weight_axis0_channels(self) -> None:
        rng = np.random.default_rng(17)
        w = (rng.standard_normal((8, 3, 3, 3)) * 0.1).astype(np.float32)
        dequant, scales = qm.quantize_symmetric_per_channel(w, 8)
        assert scales.shape == (8,)
        assert dequant.shape == w.shape
        assert np.isfinite(dequant).all()


# ---------------------------------------------------------------------------
# Asymmetric per-tensor quantization (activations)
# ---------------------------------------------------------------------------

class TestAsymmetricQuant:
    def test_scale_and_zero_point(self) -> None:
        x = np.linspace(-2.0, 6.0, 1000).astype(np.float32)
        dequant, scale, zp = qm.quantize_asymmetric_per_tensor(x, 8)
        assert scale == pytest.approx(8.0 / 255, rel=1e-4)
        assert zp == pytest.approx(round(2.0 / (8.0 / 255)))
        assert dequant.shape == x.shape

    def test_relu_activations_zero_point_zero(self) -> None:
        rng = np.random.default_rng(18)
        x = np.abs(rng.standard_normal(4096)).astype(np.float32)
        _, scale, zp = qm.quantize_asymmetric_per_tensor(x, 8)
        assert zp == 0
        assert scale == pytest.approx(float(x.max()) / 255, rel=1e-4)

    def test_int4_uses_16_levels(self) -> None:
        rng = np.random.default_rng(19)
        x = rng.standard_normal(2048).astype(np.float32)
        dequant, _, _ = qm.quantize_asymmetric_per_tensor(x, 4)
        unique = np.unique(np.round(dequant / 1e-6))
        assert len(unique) <= 16 * 2048  # sanity bound
        grid = qm.asymmetric_grid(1.0, 3, 4)
        assert len(grid) == 16  # 2^4 storage codes

    def test_constant_tensor_round_trips(self) -> None:
        x = np.full(256, 0.37, dtype=np.float32)
        dequant, _, _ = qm.quantize_asymmetric_per_tensor(x, 8)
        assert np.allclose(dequant, x, atol=1e-7)

    def test_symmetric_grid_size(self) -> None:
        assert len(qm.symmetric_grid(0.01, 4)) == 15  # codes -7..+7
        assert len(qm.symmetric_grid(0.01, 8)) == 255  # codes -127..+127


class TestPerTensorSymmetricQuant:
    def test_layernorm_gamma_int8_degrades_gracefully(self) -> None:
        rng = np.random.default_rng(31)
        gamma = (1.0 + 0.08 * rng.standard_normal(32)).astype(np.float32)
        dequant, scale = qm.quantize_symmetric_per_tensor(gamma, 8)
        assert dequant.shape == gamma.shape
        assert scale == pytest.approx(float(np.abs(gamma).max()) / 127, rel=1e-5)
        # Per-tensor symmetric around 0 wastes range on a gamma centered at
        # 1.0: INT8 lands in the high-20s, well below the 80 dB a fake
        # per-element scale would report.
        value = qm.sqnr_db(gamma, dequant)
        assert 20.0 < value < 45.0

    def test_layernorm_gamma_int4_is_rough(self) -> None:
        rng = np.random.default_rng(32)
        gamma = (1.0 + 0.08 * rng.standard_normal(64)).astype(np.float32)
        dequant, _ = qm.quantize_symmetric_per_tensor(gamma, 4)
        assert qm.sqnr_db(gamma, dequant) < 20.0

    def test_codes_land_on_single_scale(self) -> None:
        rng = np.random.default_rng(33)
        w = (1.0 + 0.08 * rng.standard_normal(128)).astype(np.float32)
        dequant, scale = qm.quantize_symmetric_per_tensor(w, 8)
        codes = np.round(dequant / scale)
        assert np.all(np.abs(codes) <= 127 + 1e-3)
        assert np.allclose(dequant, codes * scale, atol=1e-6)

    def test_zero_vector_round_trips(self) -> None:
        dequant, scale = qm.quantize_symmetric_per_tensor(np.zeros(16), 8)
        assert np.all(dequant == 0.0)
        assert scale == 1.0


# ---------------------------------------------------------------------------
# SQNR
# ---------------------------------------------------------------------------

class TestSqnr:
    def test_perfect_reconstruction_hits_ceiling(self) -> None:
        x = np.random.default_rng(20).standard_normal(1024)
        assert qm.sqnr_db(x, x) == qm.SQNR_CEILING_DB

    def test_clamped_at_80_db(self) -> None:
        x = np.random.default_rng(21).standard_normal(1024)
        tiny = x + 1e-7 * np.sign(x)
        assert qm.sqnr_db(x, tiny) == qm.SQNR_CEILING_DB

    def test_int8_gaussian_and_uniform_sqnr(self) -> None:
        rng = np.random.default_rng(22)
        gaussian = rng.standard_normal(100_000).astype(np.float32)
        deq_g, _ = qm.quantize_symmetric_per_channel(gaussian.reshape(1, -1), 8)
        # Gaussian absmax (~4.2 sigma) inflates the symmetric range, so the
        # realized SQNR lands near 39-40 dB, below the uniform-signal bound.
        assert 36.0 < qm.sqnr_db(gaussian, deq_g.ravel()) < 44.0

        uniform = rng.uniform(-1.0, 1.0, 100_000).astype(np.float32)
        deq_u, _ = qm.quantize_symmetric_per_channel(uniform.reshape(1, -1), 8)
        # Theory for symmetric INT8 on uniform input: 10 log10(4 * 127^2) = 48.1 dB.
        value = qm.sqnr_db(uniform, deq_u.ravel())
        assert 47.0 < value < 49.5
        assert value == pytest.approx(48.1, abs=0.5)

    def test_int4_degrades_below_int8(self) -> None:
        rng = np.random.default_rng(23)
        x = rng.standard_normal(50_000).astype(np.float32).reshape(1, -1)
        q8, _ = qm.quantize_symmetric_per_channel(x, 8)
        q4, _ = qm.quantize_symmetric_per_channel(x, 4)
        assert qm.sqnr_db(x, q4.ravel()) < qm.sqnr_db(x, q8.ravel())

    def test_outliers_crash_int8_sqnr(self) -> None:
        rng = np.random.default_rng(24)
        clean = np.abs(rng.standard_normal(100_000)) * 0.1
        spiky = clean.copy()
        spiky[77] = 40.0  # one outlier inflates the range for everyone
        _, s_clean, _ = qm.quantize_asymmetric_per_tensor(clean, 8)
        _, s_spiky, _ = qm.quantize_asymmetric_per_tensor(spiky, 8)
        assert s_spiky > s_clean * 10  # step size inflated by the outlier
        q_clean, _, _ = qm.quantize_asymmetric_per_tensor(clean, 8)
        q_spiky, _, _ = qm.quantize_asymmetric_per_tensor(spiky, 8)
        # Bulk fidelity collapses when a single outlier stretches the range.
        assert qm.sqnr_db(clean, q_clean) - qm.sqnr_db(clean, q_spiky) > 10.0

    def test_fp16_round_trip_noise(self) -> None:
        x = np.random.default_rng(25).standard_normal(200_000).astype(np.float32)
        value = qm.sqnr_db(x, qm.quantize_fp16(x))
        assert 60.0 < value <= 80.0  # ~66-70 dB expected for fp16 mantissa


# ---------------------------------------------------------------------------
# Outlier sensitivity flag and recommendation engine
# ---------------------------------------------------------------------------

class TestRecommendations:
    def test_flag_outlier_ratio(self) -> None:
        assert qm.is_outlier_sensitive(20.1, 0.0) is True
        assert qm.is_outlier_sensitive(19.9, 0.0) is False

    def test_flag_kurtosis(self) -> None:
        assert qm.is_outlier_sensitive(1.0, 15.1) is True
        assert qm.is_outlier_sensitive(1.0, 14.9) is False

    def test_smoothquant_branch(self) -> None:
        mode, note = qm.recommend_precision(
            weight_sqnr_int4_db=30.0,
            activation_sqnr_int8_db=18.0,
            activation_outlier_ratio=38.4,
        )
        assert mode == "FP16"
        assert "SmoothQuant" in note

    def test_keep_int8_branch(self) -> None:
        mode, note = qm.recommend_precision(
            weight_sqnr_int4_db=10.0,
            activation_sqnr_int8_db=35.0,
            activation_outlier_ratio=5.0,
        )
        assert mode == "W8A8"
        assert "High INT4 Weight Degradation" in note

    def test_w4a8_branch(self) -> None:
        mode, note = qm.recommend_precision(
            weight_sqnr_int4_db=22.0,
            activation_sqnr_int8_db=29.0,
            activation_outlier_ratio=5.0,
        )
        assert mode == "W4A8"
        assert "W4A8" in note

    def test_default_w8a8_branch(self) -> None:
        mode, note = qm.recommend_precision(
            weight_sqnr_int4_db=16.0,
            activation_sqnr_int8_db=25.0,
            activation_outlier_ratio=5.0,
        )
        assert mode == "W8A8"
        assert "W8A8" in note

    def test_smoothquant_takes_priority(self) -> None:
        # Both the smoothquant and keep-int8 conditions hold; smoothquant wins.
        mode, _ = qm.recommend_precision(
            weight_sqnr_int4_db=5.0,
            activation_sqnr_int8_db=18.0,
            activation_outlier_ratio=30.0,
        )
        assert mode == "FP16"

    def test_outlier_sensitive_high_sqnr_keeps_int8(self) -> None:
        # Omega > 20 but the activation INT8 SQNR is healthy: surface the
        # outlier warning and stay at W8A8 instead of silently promoting
        # the layer to W4A8.
        mode, note = qm.recommend_precision(
            weight_sqnr_int4_db=25.0,
            activation_sqnr_int8_db=31.0,
            activation_outlier_ratio=24.0,
        )
        assert mode == "W8A8"
        assert "Outlier-Sensitive" in note

    def test_kurtosis_sensitive_low_sqnr_routes_to_smoothquant(self) -> None:
        # Kurtosis-only sensitivity (Omega below threshold) with crashing
        # INT8 SQNR still lands in the SmoothQuant branch.
        mode, note = qm.recommend_precision(
            weight_sqnr_int4_db=25.0,
            activation_sqnr_int8_db=18.0,
            activation_outlier_ratio=5.0,
            activation_kurtosis=60.0,
        )
        assert mode == "FP16"
        assert "SmoothQuant" in note

    def test_kurtosis_sensitive_high_sqnr_keeps_int8(self) -> None:
        mode, note = qm.recommend_precision(
            weight_sqnr_int4_db=25.0,
            activation_sqnr_int8_db=31.0,
            activation_outlier_ratio=5.0,
            activation_kurtosis=40.0,
        )
        assert mode == "W8A8"
        assert "Outlier-Sensitive" in note

    def test_outlier_sensitive_never_recommends_int4(self) -> None:
        # Invariant: isOutlierSensitive=True can never pair with W4A8/W4A4 /
        # "Safe for INT4" notes, whatever the SQNR landscape looks like.
        for omega in (20.1, 30.0, 45.0, 120.0):
            for kurt in (0.0, 15.1, 80.0):
                for w4 in (5.0, 16.0, 25.0):
                    for a8 in (5.0, 18.0, 29.0, 40.0):
                        mode, note = qm.recommend_precision(w4, a8, omega, kurt)
                        assert mode in ("FP16", "W8A8"), (mode, omega, kurt, w4, a8)
                        assert note != qm.REC_W4A8


# ---------------------------------------------------------------------------
# Memory planner
# ---------------------------------------------------------------------------

class TestMemoryPlanner:
    def test_flash_bytes_formula(self) -> None:
        from bitlens.memory_planner import weight_flash_bytes

        assert weight_flash_bytes(1000, "FP32", 32) == 4000
        assert weight_flash_bytes(1000, "FP16", 32) == 2000
        # INT8: 1000 bytes of packed weights + 4 * 32 scale bytes
        assert weight_flash_bytes(1000, "INT8", 32) == 1000 + 128
        # INT4: ceil(1000 * 4 / 8) + scales
        assert weight_flash_bytes(1000, "INT4", 32) == 500 + 128

    def test_flash_ceil_for_odd_param_counts(self) -> None:
        from bitlens.memory_planner import weight_flash_bytes

        # 3 params at 4 bits -> ceil(12/8) = 2 bytes
        assert weight_flash_bytes(3, "INT4", 0) == 2

    def test_flash_per_tensor_1d_weights(self) -> None:
        from bitlens.memory_planner import weight_flash_bytes

        # A 32-element LayerNorm gamma quantizes per-tensor: one 4-byte FP32
        # scale instead of 4 * 32 bytes, so INT8 (36 B) stays below FP32
        # (128 B) and the footprint ordering stays monotone.
        assert weight_flash_bytes(32, "INT8", 32, weight_ndim=1) == 36
        assert weight_flash_bytes(32, "INT4", 32, weight_ndim=1) == 20
        assert weight_flash_bytes(32, "FP16", 32, weight_ndim=1) == 64
        assert weight_flash_bytes(32, "FP32", 32, weight_ndim=1) == 128
        for lo, hi in (("INT4", "INT8"), ("INT8", "FP16"), ("FP16", "FP32")):
            assert (
                weight_flash_bytes(32, lo, 32, weight_ndim=1)
                <= weight_flash_bytes(32, hi, 32, weight_ndim=1)
            )

    def test_plan_memory_per_tensor_overhead(self) -> None:
        from bitlens.memory_planner import plan_memory

        plan = plan_memory(
            [
                {"name": "norm", "param_count": 32, "out_channels": 32,
                 "weight_ndim": 1, "in_elements": 32, "out_elements": 32,
                 "precision": "INT8"},
                {"name": "conv", "param_count": 32, "out_channels": 8,
                 "in_elements": 32, "out_elements": 64, "precision": "INT8"},
            ]
        )
        assert plan.entries[0].flash_bytes == 36  # 32 + one per-tensor scale
        assert plan.entries[1].flash_bytes == 32 + 4 * 8
        assert plan.total_flash_bytes == 36 + 32 + 32

    def test_working_sram_formula(self) -> None:
        from bitlens.memory_planner import working_sram_bytes

        assert working_sram_bytes(1000, 2000, "INT8") == 3000
        assert working_sram_bytes(1000, 2000, "FP32") == 12000
        assert working_sram_bytes(1000, 2001, "INT4") == 1501  # ceil(3001/2)

    def test_peak_sram_waterfall(self) -> None:
        from bitlens.memory_planner import plan_memory

        plan = plan_memory(
            [
                {"name": "a", "param_count": 10, "out_channels": 2,
                 "in_elements": 100, "out_elements": 200, "precision": "INT8"},
                {"name": "b", "param_count": 10, "out_channels": 2,
                 "in_elements": 200, "out_elements": 50, "precision": "INT8"},
                {"name": "c", "param_count": 10, "out_channels": 2,
                 "in_elements": 50, "out_elements": 60, "precision": "INT8"},
            ]
        )
        assert plan.peak_sram_bytes == 300  # layer a: 100 in + 200 out
        assert plan.peak_layer_name == "a"
        assert plan.total_flash_bytes == 3 * (10 + 8)


# ---------------------------------------------------------------------------
# Schema serialization round-trip
# ---------------------------------------------------------------------------

class TestSchema:
    def test_profile_json_camel_case_keys(self) -> None:
        from bitlens.schema import (
            BitLensProfile,
            LayerProfile,
            PrecisionMetrics,
            TensorDistribution,
        )

        dist = TensorDistribution(
            shape=[8, 3], num_elements=24, min=-0.1, max=0.1, abs_max=0.1,
            mean=0.0, std=0.02, median_abs=0.01, p99_9=0.08, kurtosis=1.2,
            outlier_ratio=9.5, p00_1=-0.08,
            histogram_bins=[0.0] * 129, histogram_counts=[1] * 128,
        )
        layer = LayerProfile(
            index=0, name="conv1", module_type="Conv2d", param_count=24, flops=480,
            weight_dist=dist, activation_dist=dist,
            metrics_by_precision={
                m: PrecisionMetrics(80.0, 80.0, 80.0, 96, 576) for m in ("FP32", "FP16", "W8A8", "W4A8", "W4A4")
            },
            is_outlier_sensitive=False, recommended_precision="W8A8",
            recommendation_note="Standard W8A8 Per-Channel Quantization",
        )
        doc = BitLensProfile(
            model_name="toy", timestamp="2026-01-01T00:00:00Z", input_shape=[1, 3, 8, 8],
            total_params=24, total_flops=480, default_hardware_target="stm32h7-1mb",
            layers=[layer],
        )
        data = doc.to_json()
        assert data["schemaVersion"] == "1.1.0"
        assert data["modelName"] == "toy"
        assert data["layers"][0]["moduleType"] == "Conv2d"
        assert data["layers"][0]["metricsByPrecision"]["W8A8"]["flashBytes"] == 96
        assert set(data["layers"][0]["metricsByPrecision"].keys()) == {"FP32", "FP16", "W8A8", "W4A8", "W4A4"}
        assert len(data["layers"][0]["weightDist"]["histogramBins"]) == 129
        assert len(data["layers"][0]["weightDist"]["histogramCounts"]) == 128
        assert data["layers"][0]["weightDist"]["p00_1"] == pytest.approx(-0.08)

    def test_tensor_distribution_p00_1_defaults_to_zero(self) -> None:
        # Profiles written before p00_1 existed deserialize with 0.0, which
        # renders as the legacy symmetric clip bound.
        from bitlens.schema import TensorDistribution

        dist = TensorDistribution(
            shape=[2], num_elements=2, min=-1.0, max=1.0, abs_max=1.0,
            mean=0.0, std=0.5, median_abs=0.5, p99_9=0.9, kurtosis=0.0,
            outlier_ratio=2.0,
        )
        assert dist.p00_1 == 0.0
        assert dist.to_json()["p00_1"] == 0.0

    def test_hardware_target_json(self) -> None:
        from bitlens.hardware_targets import get_target

        spec = get_target("stm32h7-1mb")
        data = spec.to_json()
        assert data["id"] == "stm32h7-1mb"
        assert data["maxFlashBytes"] == 2 * 1024 * 1024
        assert data["maxSramBytes"] == 1 * 1024 * 1024
        assert "W8A8" in data["supportedPrecisions"]

    def test_lazy_profile_import_without_torch(self) -> None:
        # bitlens imports fine in a torch-free process; the attribute resolves
        # to the real function object (importing torch happens on call).
        import bitlens

        assert callable(bitlens.export_config)
        assert bitlens.SCHEMA_VERSION == "1.1.0"
