"""End-to-end profiler tests on a toy ConvNet + Linear + LayerNorm model.

The torch-dependent tests are skipped automatically when torch is not
installed (the numpy math tests in ``test_quant_math.py`` still run). When
torch is present the full pipeline is exercised: hooks, execution order,
distributions, per-precision metrics, JSON round-trip, the standalone HTML
report, config export and the exported torchao plan running verbatim.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed in this environment")

from bitlens import profile as bitlens_profile  # noqa: E402
from bitlens.config_export import export_config, recommended_plan  # noqa: E402
from bitlens.memory_planner import (  # noqa: E402
    weight_flash_bytes,
    working_sram_bytes,
)
from bitlens.profiler import load_onnx_as_module  # noqa: E402
from bitlens.schema import profile_to_json_string  # noqa: E402


class ToyConvNet(torch.nn.Module):
    """Conv + BN + ReLU + depthwise + LayerNorm + Linear toy network."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            torch.nn.BatchNorm2d(16),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(inplace=True),
        )
        self.norm = torch.nn.LayerNorm(32)
        self.head = torch.nn.Linear(32, 10)
        # Realistic post-training gamma (same init as ``bitlens demo``) so the
        # weight histogram is not a delta spike at 1.0.
        torch.nn.init.normal_(self.norm.weight, mean=1.0, std=0.08)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
        x = self.norm(x)
        return self.head(x)


@pytest.fixture(scope="module")
def toy_profile() -> object:
    torch.manual_seed(7)
    model = ToyConvNet()
    sample = torch.randn(1, 3, 64, 64)
    return bitlens_profile(model, sample, target="stm32h7-1mb")


class TestProfilerEndToEnd:
    def test_profiled_layer_set(self, toy_profile) -> None:
        names = [layer.name for layer in toy_profile.layers]
        assert "stem.0" in names  # first conv
        assert "stem.3" in names  # second conv
        assert "norm" in names  # layer norm
        assert "head" in names  # linear
        assert len(toy_profile.layers) == 4
        types = {layer.module_type for layer in toy_profile.layers}
        assert types == {"Conv2d", "LayerNorm", "Linear"}

    def test_execution_order_indices(self, toy_profile) -> None:
        for i, layer in enumerate(toy_profile.layers):
            assert layer.index == i
        assert toy_profile.layers[0].name == "stem.0"
        assert toy_profile.layers[-1].name == "head"

    def test_distributions_populated(self, toy_profile) -> None:
        for layer in toy_profile.layers:
            wd, ad = layer.weight_dist, layer.activation_dist
            assert wd.num_elements == layer.param_count
            assert len(wd.histogram_bins) == 129
            assert len(wd.histogram_counts) == 128
            assert sum(wd.histogram_counts) == wd.num_elements
            assert sum(ad.histogram_counts) == ad.num_elements
            assert wd.abs_max >= wd.p99_9
            assert ad.outlier_ratio > 0.0
            # p00_1 stays inside the data range on every distribution.
            assert wd.min <= wd.p00_1 <= wd.max
            assert ad.min <= ad.p00_1 <= ad.max

    def test_activation_dist_is_layer_input(self, toy_profile) -> None:
        # The LayerNorm input is the GAP output: 32 elements per sample, and
        # the recorded shape is the per-sample shape (batch stripped).
        norm_layer = next(l for l in toy_profile.layers if l.name == "norm")
        assert norm_layer.activation_dist.num_elements == 32
        assert norm_layer.activation_dist.shape == [32]

    def test_all_precisions_present(self, toy_profile) -> None:
        for layer in toy_profile.layers:
            metrics = layer.metrics_by_precision
            assert set(metrics.keys()) == {"FP32", "FP16", "W8A8", "W4A8", "W4A4"}
            assert metrics["FP32"].weight_sqnr_db == 80.0
            assert metrics["FP16"].weight_sqnr_db > 40.0
            # Monotone degradation on stochastic weights.
            assert metrics["W8A8"].weight_sqnr_db >= metrics["W4A8"].weight_sqnr_db
            assert metrics["W4A8"].weight_sqnr_db == pytest.approx(metrics["W4A4"].weight_sqnr_db)
            assert metrics["W4A8"].activation_sqnr_db == pytest.approx(metrics["W8A8"].activation_sqnr_db)
        conv = next(l for l in toy_profile.layers if l.module_type == "Conv2d")
        assert (
            conv.metrics_by_precision["W8A8"].weight_sqnr_db
            > conv.metrics_by_precision["W4A8"].weight_sqnr_db
        )

    def test_layernorm_gamma_quantizes_per_tensor(self, toy_profile) -> None:
        norm_layer = next(l for l in toy_profile.layers if l.name == "norm")
        assert 0.04 < norm_layer.weight_dist.std < 0.2
        assert norm_layer.weight_dist.min < 1.0 < norm_layer.weight_dist.max
        assert norm_layer.metrics_by_precision["W4A4"].weight_sqnr_db < 20.0
        assert norm_layer.metrics_by_precision["W8A8"].weight_sqnr_db > 20.0

    def test_layernorm_flash_monotone(self, toy_profile) -> None:
        norm_layer = next(l for l in toy_profile.layers if l.name == "norm")
        metrics = norm_layer.metrics_by_precision
        assert metrics["W8A8"].flash_bytes == 36
        assert metrics["W4A8"].flash_bytes == 20
        assert metrics["W4A4"].flash_bytes == 20
        assert metrics["W8A8"].flash_bytes < metrics["FP16"].flash_bytes
        assert metrics["FP16"].flash_bytes < metrics["FP32"].flash_bytes

    def test_flash_formula_matches_schema(self, toy_profile) -> None:
        for layer in toy_profile.layers:
            c_out = layer.weight_dist.shape[0]
            ndim = len(layer.weight_dist.shape)
            for mode in ("FP32", "FP16", "W8A8", "W4A8", "W4A4"):
                expected = weight_flash_bytes(layer.param_count, mode, c_out, weight_ndim=ndim)
                assert layer.metrics_by_precision[mode].flash_bytes == expected

    def test_sram_formula_matches_schema(self, toy_profile) -> None:
        for layer in toy_profile.layers:
            total_elements = layer.metrics_by_precision["W8A8"].working_sram_bytes
            for mode in ("FP32", "FP16", "W8A8", "W4A8", "W4A4"):
                expected = working_sram_bytes(0, total_elements, mode)
                assert layer.metrics_by_precision[mode].working_sram_bytes == expected

    def test_totals(self, toy_profile) -> None:
        assert toy_profile.total_params == sum(
            p.numel() for p in ToyConvNet().parameters()
        )
        assert toy_profile.total_flops == sum(l.flops for l in toy_profile.layers)
        assert toy_profile.input_shape == [1, 3, 64, 64]
        assert toy_profile.default_hardware_target == "stm32h7-1mb"
        assert toy_profile.schema_version == "1.1.0"

    def test_outlier_flag_propagates(self, toy_profile) -> None:
        assert all(isinstance(l.is_outlier_sensitive, bool) for l in toy_profile.layers)
        assert all(l.recommendation_note for l in toy_profile.layers)

    def test_json_round_trip(self, toy_profile, tmp_path: Path) -> None:
        text = profile_to_json_string(toy_profile)
        data = json.loads(text)
        assert data["schemaVersion"] == "1.1.0"
        assert len(data["layers"]) == 4
        layer = data["layers"][0]
        assert layer["name"] == "stem.0"
        assert set(layer["metricsByPrecision"].keys()) == {"FP32", "FP16", "W8A8", "W4A8", "W4A4"}
        assert "p00_1" in layer["weightDist"]
        assert "p00_1" in layer["activationDist"]

        out = tmp_path / "toy.bitlens.json"
        bitlens_profile(ToyConvNet(), torch.randn(1, 3, 64, 64), export=str(out))
        reloaded = json.loads(out.read_text())
        assert reloaded["modelName"] == "ToyConvNet"
        assert reloaded["schemaVersion"] == "1.1.0"

    def test_gradients_untouched(self) -> None:
        model = ToyConvNet()
        before = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
        }
        bitlens_profile(model, torch.randn(1, 3, 64, 64))
        for name, p in model.named_parameters():
            assert torch.equal(before[name], p.detach()), f"{name} was mutated"

    def test_post_relu_activation_omega_is_sane(self, toy_profile) -> None:
        # stem.3 consumes post-ReLU activations. The support-based median
        # keeps Omega at the physical ratio instead of the 3000+ spike the
        # zero mass used to produce, so the layer is no longer flagged.
        stem3 = next(l for l in toy_profile.layers if l.name == "stem.3")
        assert 1.0 < stem3.activation_dist.outlier_ratio < 20.0
        assert stem3.activation_dist.median_abs > 0.0
        assert stem3.is_outlier_sensitive is False
        # With the flag cleared the verdict may not contradict itself.
        assert not (stem3.is_outlier_sensitive and stem3.recommended_precision == "INT4")

    def test_recommendation_never_contradicts_outlier_flag(self, toy_profile) -> None:
        for layer in toy_profile.layers:
            if layer.is_outlier_sensitive:
                assert layer.recommended_precision in ("W8A8", "FP16")
                assert layer.recommendation_note != (
                    "Safe for INT4 Weights + INT8 Activations (W4A8)"
                )


@pytest.fixture(scope="class")
def batch_profile() -> object:
    torch.manual_seed(11)
    model = ToyConvNet()
    sample = torch.randn(16, 3, 64, 64)
    return bitlens_profile(model, sample, target="stm32h7-1mb")


class TestCalibrationBatchDecoupling:
    """B = 16 calibration samples, single-inference deployment numbers."""

    def test_trailing_layers_see_all_batch_samples(self, batch_profile) -> None:
        norm_layer = next(l for l in batch_profile.layers if l.name == "norm")
        head_layer = next(l for l in batch_profile.layers if l.name == "head")
        # 16 samples x 32 features = 512 activation values for smooth
        # 128-bin histograms (not identical 32-sample spiky ones).
        assert norm_layer.activation_dist.num_elements == 16 * 32
        assert head_layer.activation_dist.num_elements == 16 * 32
        assert norm_layer.activation_dist.shape == [32]
        assert sum(norm_layer.activation_dist.histogram_counts) == 512
        filled = sum(1 for c in norm_layer.activation_dist.histogram_counts if c > 0)
        assert filled > 40  # smooth, not a handful of spikes

    def test_working_sram_is_single_inference(self, batch_profile, toy_profile) -> None:
        # SRAM must be normalized by 1 / B: identical to the B = 1 profile.
        for b16, b1 in zip(batch_profile.layers, toy_profile.layers):
            assert (
                b16.metrics_by_precision["W8A8"].working_sram_bytes
                == b1.metrics_by_precision["W8A8"].working_sram_bytes
            )
        stem0 = batch_profile.layers[0]
        assert stem0.metrics_by_precision["W8A8"].working_sram_bytes == 3 * 64 * 64 + 16 * 32 * 32

    def test_flops_and_input_shape_are_single_inference(self, batch_profile, toy_profile) -> None:
        assert batch_profile.total_flops == toy_profile.total_flops
        assert batch_profile.input_shape == [1, 3, 64, 64]
        for b16, b1 in zip(batch_profile.layers, toy_profile.layers):
            assert b16.flops == b1.flops

    def test_distributions_differ_from_single_sample(self, batch_profile, toy_profile) -> None:
        b16_norm = next(l for l in batch_profile.layers if l.name == "norm")
        b1_norm = next(l for l in toy_profile.layers if l.name == "norm")
        assert b16_norm.activation_dist.histogram_counts != b1_norm.activation_dist.histogram_counts


class TestHtmlBundler:
    def test_standalone_html_contains_payload(self, toy_profile, tmp_path: Path) -> None:
        from bitlens.html_bundler import write_standalone_html

        out = tmp_path / "report.html"
        write_standalone_html(toy_profile, out, target_id="stm32h7-1mb")
        html = out.read_text()
        assert "__BITLENS_PROFILE__" not in html
        assert "BITLENS REPORT" in html
        assert toy_profile.model_name in html
        assert "histogramBins" in html
        assert html.count("<script") == 2

    def test_report_has_precision_pills_and_strided_grid(self, toy_profile, tmp_path: Path) -> None:
        from bitlens.html_bundler import write_standalone_html

        out = tmp_path / "report.html"
        write_standalone_html(toy_profile, out, target_id="stm32h7-1mb")
        html = out.read_text()
        # Segmented FP32 | FP16 | W8A8 | W4A8 | W4A4 pill bar in the inspector.
        assert 'id="mode-pills"' in html
        for mode in ("FP32", "FP16", "W8A8", "W4A8", "W4A4"):
            assert f'data-mode="{mode}"' in html
        # INT8 grids stride every 4th of 256 codes; INT4 keeps all 16.
        assert "1:4 stride shown" in html
        assert "bits === 8 ? 4 : 1" in html
        # Auto-select the first outlier-sensitive layer (or layer 0) on load.
        assert "autoSelectRow" in html
        # Clip bounds come from p00_1 / p99_9 with a dist.min clamp.
        assert "p00_1" in html
        assert "clipBounds" in html

    def test_script_terminator_neutralized(self, tmp_path: Path) -> None:
        from bitlens.html_bundler import bundle_standalone_html
        from bitlens.schema import BitLensProfile, LayerProfile, PrecisionMetrics, TensorDistribution

        dist = TensorDistribution(
            shape=[1], num_elements=1, min=0.0, max=1.0, abs_max=1.0, mean=0.5,
            std=0.1, median_abs=0.5, p99_9=0.9, kurtosis=0.0, outlier_ratio=2.0,
            histogram_bins=[0.0] * 129, histogram_counts=[1] * 128,
        )
        layer = LayerProfile(
            index=0, name="</script>x", module_type="Linear", param_count=1, flops=1,
            weight_dist=dist, activation_dist=dist,
            metrics_by_precision={m: PrecisionMetrics(1, 1, 1, 1, 1) for m in ("FP32", "FP16", "INT8", "INT4")},
            is_outlier_sensitive=False, recommended_precision="INT8", recommendation_note="n",
        )
        doc = BitLensProfile(
            model_name="evil", timestamp="t", input_shape=[1], total_params=1,
            total_flops=1, default_hardware_target="x", layers=[layer],
        )
        html = bundle_standalone_html(doc)
        assert "</script>x" not in html
        assert "\\u003c/script\\u003ex" in html


class TestConfigExport:
    def test_torchao_config_structure(self, toy_profile) -> None:
        text = export_config(toy_profile, runtime="torchao")
        assert "from torchao.quantization import" in text
        assert "INT8_LAYERS" in text
        assert "quantize_" in text
        assert "stem.0" in text

    def test_onnxruntime_config_structure(self, toy_profile) -> None:
        text = export_config(toy_profile, runtime="onnxruntime")
        assert "quantize_static" in text
        assert "QuantFormat.QDQ" in text
        assert "per_channel=True" in text

    def test_tflitemicro_config_structure(self, toy_profile, tmp_path: Path) -> None:
        from bitlens.config_export import generate_tflitemicro_header

        out_py = tmp_path / "tflm_export.py"
        text = export_config(toy_profile, runtime="tflitemicro", output=out_py)
        assert "BITLENS_TENSOR_ARENA_BYTES" in text
        assert "representative_dataset" in text
        assert "tf.lite.TFLiteConverter" in text
        header = generate_tflitemicro_header(toy_profile)
        assert "BITLENS_TENSOR_ARENA_SIZE" in header
        assert (tmp_path / "tflm_export_arena.h").read_text(encoding="utf-8") == header

    def test_plan_overrides(self, toy_profile) -> None:
        plan = recommended_plan(toy_profile)
        text = export_config(toy_profile, runtime="torchao", plan=plan)
        assert "stem.0" in text
        mixed = export_config(
            toy_profile, runtime="torchao", plan={"stem.0": "FP16"}, default_precision="INT4"
        )
        assert "FP16_LAYERS" in mixed

    def test_unknown_runtime_raises(self, toy_profile) -> None:
        with pytest.raises(ValueError):
            export_config(toy_profile, runtime="tensorrt")

    def test_cli_profile_loader_round_trip(self, toy_profile, tmp_path: Path) -> None:
        # ``bitlens export-config`` rebuilds the profile from a JSON file via
        # ``cli._load_profile`` before generating configs; this covers the
        # full deserialize path including the p00_1 field.
        from bitlens.cli import _load_profile

        path = tmp_path / "toy.bitlens.json"
        path.write_text(profile_to_json_string(toy_profile), encoding="utf-8")
        reloaded = _load_profile(path)
        assert reloaded.model_name == toy_profile.model_name
        assert len(reloaded.layers) == len(toy_profile.layers)
        norm = next(l for l in reloaded.layers if l.name == "norm")
        assert norm.weight_dist.p00_1 == pytest.approx(
            next(l for l in toy_profile.layers if l.name == "norm").weight_dist.p00_1
        )
        assert norm.metrics_by_precision["W8A8"].flash_bytes == 36
        text = export_config(reloaded, runtime="torchao")
        assert "stem.0" in text


class TestTorchaoPlanEndToEnd:
    """The exported torchao script must compile and run verbatim.

    Regression tests for the LayerNorm / Conv ``KeyError``: ``targets``
    covers every profiled module type, and ``quantize_`` only ever fires on
    ``nn.Linear`` (the single module type the torchao configs support).
    These tests use the real installed torchao and skip when it is absent,
    mirroring the optional ``torch`` import at the top of this file.
    """

    def _compile_plan(self, text: str):
        namespace = {"__name__": "bitlens_torchao_config"}
        exec(compile(text, "<bitlens-torchao-config>", "exec"), namespace)
        return namespace["apply_bitlens_plan"]

    @staticmethod
    def _assert_module_dispatch(text: str) -> None:
        # targets covers every profiled module type, and quantize_ is gated
        # on isinstance(..., nn.Linear) so Conv / LayerNorm layers pinned to
        # INT8 / INT4 keep their FP32 weights instead of raising KeyError.
        for module_type in (
            "Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d",
            "ConvTranspose2d", "ConvTranspose3d", "Linear", "LayerNorm",
        ):
            assert module_type in text
        assert "isinstance(targets[name], nn.Linear)" in text
        assert "IntxWeightOnlyConfig" in text

    def test_recommended_plan_runs_and_only_quantizes_linears(
        self, toy_profile, monkeypatch
    ) -> None:
        torchao = pytest.importorskip("torchao", reason="torchao not installed")
        plan = recommended_plan(toy_profile)
        assert plan["head"] in ("W8A8", "W4A8", "W4A4"), (
            "the classifier must land in a quantize_-eligible bucket for "
            "this end-to-end run to exercise the torchao path"
        )
        text = export_config(toy_profile, runtime="torchao", plan=plan)
        assert "INCLUDE_BATCHNORM = False" in text
        self._assert_module_dispatch(text)

        calls = []
        real_quantize_ = torchao.quantization.quantize_

        def spying_quantize_(module, config):
            calls.append((type(module).__name__, type(config).__name__))
            return real_quantize_(module, config)

        monkeypatch.setattr(torchao.quantization, "quantize_", spying_quantize_)
        apply_plan = self._compile_plan(text)

        torch.manual_seed(5)
        model = ToyConvNet().eval()
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            before = model(x).clone()
        assert apply_plan(model) is model

        # Every module handed to torchao is the one nn.Linear (head); the
        # Conv2d, unprofiled BatchNorm2d, and LayerNorm layers stay FP32.
        assert [t for t, _ in calls] == ["Linear"]
        assert all(
            cfg in ("Int8DynamicActivationInt8WeightConfig", "IntxWeightOnlyConfig")
            for _, cfg in calls
        )
        assert model.stem[0].weight.dtype == torch.float32
        assert model.stem[1].weight.dtype == torch.float32
        assert model.norm.weight.dtype == torch.float32

        with torch.no_grad():
            after = model(x)
        assert after.shape == before.shape
        assert bool(torch.isfinite(after).all())
        # W4 on the classifier costs real accuracy but keeps the model sane.
        tolerance = 0.25 if plan["head"] in ("W4A8", "W4A4") else 0.05
        rel_err = ((after - before).norm() / before.norm()).item()
        assert rel_err < tolerance, f"relative logit error {rel_err:.4f}"

    def test_default_int8_plan_never_raises_keyerror(self, toy_profile) -> None:
        # No plan: every profiled layer (the LayerNorm included) lands in W8A8_LAYERS;
        # unprofiled BatchNorm layers are intentionally excluded.
        pytest.importorskip("torchao", reason="torchao not installed")
        text = export_config(toy_profile, runtime="torchao")
        assert "INCLUDE_BATCHNORM = False" in text
        self._assert_module_dispatch(text)
        apply_plan = self._compile_plan(text)

        torch.manual_seed(5)
        model = ToyConvNet().eval()
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            before = model(x).clone()
        assert apply_plan(model) is model
        assert model.norm.weight.dtype == torch.float32
        assert model.stem[1].weight.dtype == torch.float32
        assert model.stem[3].weight.dtype == torch.float32
        with torch.no_grad():
            after = model(x)
        rel_err = ((after - before).norm() / before.norm()).item()
        assert 0.0 < rel_err < 0.05, f"relative logit error {rel_err:.4f}"

    def test_fp16_branch_converts_conv_and_layernorm(self, toy_profile) -> None:
        pytest.importorskip("torchao", reason="torchao not installed")
        plan = {"stem.0": "FP16", "stem.3": "FP16", "norm": "FP16", "head": "FP32"}
        text = export_config(toy_profile, runtime="torchao", plan=plan)
        apply_plan = self._compile_plan(text)

        model = ToyConvNet()
        apply_plan(model)
        assert model.stem[0].weight.dtype == torch.float16
        assert model.stem[1].weight.dtype == torch.float32
        assert model.stem[3].weight.dtype == torch.float16
        assert model.norm.weight.dtype == torch.float16
        assert model.head.weight.dtype == torch.float32
        with torch.no_grad():
            out = model(torch.randn(2, 3, 64, 64))
        assert out.dtype == torch.float32 and bool(torch.isfinite(out).all())

    def test_explicit_batchnorm_inclusion_and_strict_missing_detection(self) -> None:
        pytest.importorskip("torchao", reason="torchao not installed")
        torch.manual_seed(9)
        model = ToyConvNet().eval()
        sample = torch.randn(4, 3, 64, 64)
        prof_with_bn = bitlens_profile(model, sample, include_batchnorm=True)
        text = export_config(prof_with_bn, runtime="torchao")
        assert "INCLUDE_BATCHNORM = True" in text
        apply_plan = self._compile_plan(text)

        fresh = ToyConvNet().eval()
        assert apply_plan(fresh) is fresh
        assert fresh.stem[1].weight.dtype == torch.float32
        with torch.no_grad():
            out = fresh(sample)
        assert bool(torch.isfinite(out).all())

        # Genuine missing entry when BatchNorm is explicitly profiled must fail loudly.
        broken_script = text.replace("'stem.1',", "").replace("'stem.1'", "")
        broken_apply = self._compile_plan(broken_script)
        with pytest.raises(RuntimeError, match="Plan did not cover layers: .*stem\\.1"):
            broken_apply(ToyConvNet().eval())

    def test_no_batchnorm_and_unsupported_modules_and_missing_core_detection(self) -> None:
        pytest.importorskip("torchao", reason="torchao not installed")

        class MixedNoBnNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)
                self.act = torch.nn.ReLU()  # unsupported/unprofiled layer
                self.pool = torch.nn.AdaptiveAvgPool2d(1)
                self.drop = torch.nn.Dropout(0.1)
                self.fc = torch.nn.Linear(8, 4)

            def forward(self, x):
                x = self.act(self.conv(x))
                x = self.pool(x).flatten(1)
                return self.fc(self.drop(x))

        torch.manual_seed(4)
        m = MixedNoBnNet().eval()
        x = torch.randn(2, 3, 16, 16)
        prof = bitlens_profile(m, x)
        plan = {"conv": "FP16", "fc": "W4A8"}
        text = export_config(prof, runtime="torchao", plan=plan)
        assert "INCLUDE_BATCHNORM = False" in text
        apply_plan = self._compile_plan(text)
        applied = apply_plan(MixedNoBnNet().eval())
        assert applied.conv.weight.dtype == torch.float16
        with torch.no_grad():
            out = applied(x)
        assert out.shape == (2, 4) and bool(torch.isfinite(out).all())

        # Genuine missing core module entry must still raise RuntimeError.
        prof_incomplete = bitlens_profile(MixedNoBnNet().eval(), x)
        prof_incomplete.layers = [l for l in prof_incomplete.layers if l.name != "conv"]
        incomplete_text = export_config(prof_incomplete, runtime="torchao")
        incomplete_apply = self._compile_plan(incomplete_text)
        with pytest.raises(RuntimeError, match="Plan did not cover layers: \\['conv'\\]"):
            incomplete_apply(MixedNoBnNet().eval())


class TestDemoOutlierShowcase:
    """``bitlens demo`` ships a genuine systematic activation outlier.

    The demo ConvNet carries a fixed high-gain channel feeding ``head`` so
    the generated report demonstrates a real outlier-sensitive layer
    (Omega > 25x, kurtosis > 18) alongside the other two verdict families,
    and the report auto-selects that layer on load.
    """

    def test_demo_profile_carries_all_three_verdict_families(self, tmp_path: Path) -> None:
        from bitlens.cli import demo

        out = tmp_path / "demo.bitlens.json"
        demo(export=out, html=None, target="stm32h7-1mb")
        doc = json.loads(out.read_text())

        flagged = [l for l in doc["layers"] if l["isOutlierSensitive"]]
        assert len(flagged) == 1
        head = flagged[0]
        assert head["name"] == "head"
        # Genuine systematic outlier channel, not a zero-inflation artifact.
        assert head["activationDist"]["outlierRatio"] > 25.0
        assert head["activationDist"]["kurtosis"] > 18.0
        # Outlier-sensitive layers are never sent to W4A8/W4A4.
        assert head["recommendedPrecision"] == "W8A8"
        assert head["recommendationNote"].startswith("Outlier-Sensitive Activations")

        notes = {l["recommendationNote"] for l in doc["layers"]}
        assert any(n.startswith("Safe for INT4 Weights") for n in notes)
        assert any(n.startswith("Keep Layer in INT8/FP16") for n in notes)
        assert any(n.startswith("Outlier-Sensitive Activations") for n in notes)


class TestOnnxImporter:
    def test_toy_onnx_round_trip(self, tmp_path: Path) -> None:
        pytest.importorskip("onnx")
        torch.manual_seed(3)
        model = ToyConvNet().eval()
        sample = torch.randn(1, 3, 64, 64)
        expected = model(sample)

        path = tmp_path / "toy.onnx"
        import inspect
        export_kwargs = {
            "opset_version": 18,
            "input_names": ["input"],
            "output_names": ["output"],
            "dynamic_axes": None,
        }
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
        torch.onnx.export(model, sample, str(path), **export_kwargs)
        converted = load_onnx_as_module(str(path))
        with torch.no_grad():
            actual = converted(sample.clone())
        assert torch.allclose(actual, expected, atol=1e-4), (
            "ONNX conversion diverged from the torch reference"
        )

        doc = bitlens_profile(converted, sample.clone(), target="stm32h7-1mb")
        conv_layers = [l for l in doc.layers if l.module_type == "Conv2d"]
        gemm_layers = [l for l in doc.layers if l.module_type == "Linear"]
        assert len(conv_layers) == 2
        assert len(gemm_layers) == 1
        # Imported conv weights keep their shape and stay finite (the exporter
        # folds batch-norm into the conv, so raw values are pre-folded).
        ref_w = model.stem[0].weight.detach()
        assert converted.conv_0.weight.shape == ref_w.shape
        assert torch.isfinite(converted.conv_0.weight).all()

    def test_unsupported_op_raises(self, tmp_path: Path) -> None:
        onnx = pytest.importorskip("onnx")
        import onnx.helper as oh

        node = oh.make_node(
            "Gelu", ["x"], ["y"], name="gelu_0"
        )
        graph = oh.make_graph(
            [node], "g",
            [oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4])],
            [oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 4])],
        )
        model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])
        path = tmp_path / "gelu.onnx"
        onnx.save(model, str(path))
        with pytest.raises(ValueError, match="Gelu"):
            load_onnx_as_module(str(path))


class TestCliSecurityGuard:
    def test_pickle_module_blocked_unless_trusted(self, tmp_path: Path) -> None:
        import re
        from typer.testing import CliRunner
        from bitlens.cli import app

        pt_path = tmp_path / "toy_full.pt"
        torch.save(ToyConvNet(), pt_path)

        runner = CliRunner()
        res_blocked = runner.invoke(
            app,
            ["profile", str(pt_path), "--input-shape", "1,3,64,64"],
            env={"NO_COLOR": "1", "COLUMNS": "240"},
        )
        assert res_blocked.exit_code != 0
        plain_out = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", res_blocked.output)
        plain_out = re.sub(r"[│\r\n]+", " ", plain_out)
        assert "--trust-pickle" in plain_out

        out_json = tmp_path / "out.bitlens.json"
        res_ok = runner.invoke(
            app,
            ["profile", str(pt_path), "--input-shape", "1,3,64,64", "--trust-pickle", "--export", str(out_json)],
        )
        assert res_ok.exit_code == 0, res_ok.output
        assert out_json.exists()
