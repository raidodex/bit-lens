"""Phase 1/2/3/4 regression tests for Order 12 BitLens remediation."""

from __future__ import annotations

import ast
import html
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

from bitlens import quant_math as qm
from bitlens.config_export import export_config
from bitlens.html_bundler import bundle_standalone_html
from bitlens.profiler import _conv_flops, load_onnx_as_module, profile as bitlens_profile
from bitlens.schema import (
    BitLensProfile,
    LayerProfile,
    PrecisionMetrics,
    TensorDistribution,
)


class _HtmlSecurityParser(HTMLParser):
    """Collect tags, attributes, and script bodies from a bundled report."""

    def __init__(self) -> None:
        super().__init__()
        self.tags: List[Tuple[str, List[Tuple[str, str | None]]]] = []
        self.in_script = False
        self.scripts: List[str] = []
        self._buf: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, str | None]]) -> None:
        self.tags.append((tag.lower(), attrs))
        if tag.lower() == "script":
            self.in_script = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self.in_script:
            self.scripts.append("".join(self._buf))
            self.in_script = False

    def handle_data(self, data: str) -> None:
        if self.in_script:
            self._buf.append(data)


def _dummy_dist(lo: float = -1.0, hi: float = 1.0, shape: List[int] | None = None) -> TensorDistribution:
    return TensorDistribution(
        shape=shape or [8, 4],
        num_elements=32,
        min=lo,
        max=hi,
        abs_max=max(abs(lo), abs(hi)),
        mean=0.0,
        std=0.4,
        median_abs=0.3,
        p99_9=hi * 0.9,
        kurtosis=0.1,
        outlier_ratio=2.0,
        p00_1=lo * 0.9,
        histogram_bins=[lo + (hi - lo) * i / 128.0 for i in range(129)],
        histogram_counts=[1 if i == 0 else 0 for i in range(128)],
    )


def _dummy_profile(model_name: str = "Toy", layers: List[LayerProfile] | None = None) -> BitLensProfile:
    dist = _dummy_dist()
    default_metrics: Dict[str, PrecisionMetrics] = {
        "FP32": PrecisionMetrics(80.0, 80.0, 80.0, 128, 4096),
        "FP16": PrecisionMetrics(70.0, 70.0, 70.0, 64, 2048),
        "W8A8": PrecisionMetrics(48.0, 46.0, 46.0, 36, 1024),
        "W4A8": PrecisionMetrics(24.0, 46.0, 24.0, 20, 1024),
        "W4A4": PrecisionMetrics(24.0, 20.0, 20.0, 20, 512),
    }
    if layers is None:
        layers = [
            LayerProfile(
                index=0,
                name="layer0",
                module_type="Conv2d",
                param_count=32,
                flops=1024,
                weight_dist=dist,
                activation_dist=dist,
                metrics_by_precision=default_metrics,
                is_outlier_sensitive=False,
                recommended_precision="W8A8",
                recommendation_note="Standard W8A8 Per-Channel Quantization",
            )
        ]
    return BitLensProfile(
        model_name=model_name,
        timestamp="2026-12-27T00:00:00Z",
        input_shape=[1, 3, 8, 8],
        total_params=sum(l.param_count for l in layers),
        total_flops=sum(l.flops for l in layers),
        default_hardware_target="stm32h7-1mb",
        layers=layers,
    )


def test_p0_tflitemicro_python_export_compiles_without_c_syntax_error(tmp_path: Path) -> None:
    from bitlens.config_export import generate_tflitemicro_header

    prof = _dummy_profile()
    out_py = tmp_path / "export_tflm.py"
    code = export_config(prof, runtime="tflitemicro", plan={"layer0": "W4A8"}, output=out_py)
    ast.parse(code)
    compile(code, "<tflm>", "exec")
    assert "static unsigned char bitlens_tensor_arena" not in code
    header_path = tmp_path / "export_tflm_arena.h"
    assert header_path.is_file()
    header = generate_tflitemicro_header(prof, plan={"layer0": "W4A8"})
    assert header_path.read_text(encoding="utf-8") == header
    assert "static unsigned char bitlens_tensor_arena[BITLENS_TENSOR_ARENA_SIZE];" in header


def test_p0_tflitemicro_mixed_precision_sram_respects_plan() -> None:
    prof = _dummy_profile()
    fp32_code = export_config(prof, runtime="tflitemicro", plan={"layer0": "FP32"})
    w4a4_code = export_config(prof, runtime="tflitemicro", plan={"layer0": "W4A4"})
    assert fp32_code != w4a4_code
    assert "5120" in fp32_code  # ceil(4096 * 1.25 / 1024) * 1024 == 5120
    assert "4096" in w4a4_code  # min floor 4096 bytes for W4A4 (512 SRAM)


def test_p0_tflitemicro_rejects_unsupported_precision() -> None:
    prof = _dummy_profile()
    with pytest.raises(ValueError, match="precision"):
        export_config(prof, runtime="tflitemicro", plan={"layer0": "INT2"})


def test_order12_6_tflm_companion_header_matches_output_stem_and_portable_alignment(tmp_path: Path) -> None:
    from bitlens.config_export import generate_tflitemicro_header

    prof = _dummy_profile(model_name="DifferentModelName")
    nested_dir = tmp_path / "nested dir"
    for fname, expected_hdr in (
        ("custom.py", "custom_arena.h"),
        ("my model.v1.py", "my model.v1_arena.h"),
    ):
        out_py = nested_dir / fname
        code = export_config(prof, runtime="tflitemicro", plan={"layer0": "W8A8"}, output=out_py)
        tree = ast.parse(code)
        compile(tree, "<tflm-custom>", "exec")
        companion_vals = [
            node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "COMPANION_HEADER"
            and isinstance(node.value, ast.Constant)
        ]
        assert companion_vals == [expected_hdr]
        assert (nested_dir / expected_hdr).is_file()
        assert expected_hdr in code

    header = generate_tflitemicro_header(prof, plan={"layer0": "W8A8"})
    for expected_token in (
        "#ifndef BITLENS_ALIGN16",
        "__STDC_VERSION__ >= 201112L",
        "_Alignas(16)",
        "__cplusplus >= 201103L",
        "alignas(16)",
        "defined(__GNUC__) || defined(__clang__)",
        "__attribute__((aligned(16)))",
        "defined(_MSC_VER)",
        "__declspec(align(16))",
        "error \"Unsupported compiler",
        "BITLENS_ALIGN16",
        "static unsigned char bitlens_tensor_arena[BITLENS_TENSOR_ARENA_SIZE];",
    ):
        assert expected_token in header


def test_p0_html_bundler_neutralizes_dom_xss_and_attr_injection() -> None:
    payloads = [
        "<script>alert(1)</script>",
        '"><img src=x onerror=alert(1)>',
        "</script><script>alert(1)</script>",
        "<svg onload=alert(1)>",
    ]
    dist = _dummy_dist()
    layers = [
        LayerProfile(
            index=i,
            name=p,
            module_type="Linear",
            param_count=32,
            flops=64,
            weight_dist=dist,
            activation_dist=dist,
            metrics_by_precision={
                m: PrecisionMetrics(40.0, 40.0, 40.0, 32, 64)
                for m in ("FP32", "FP16", "W8A8", "W4A8", "W4A4")
            },
            is_outlier_sensitive=False,
            recommended_precision="W8A8",
            recommendation_note=p,
        )
        for i, p in enumerate(payloads)
    ]
    prof = _dummy_profile(model_name='evil"</title><script>alert(9)</script>', layers=layers)
    doc_html = bundle_standalone_html(prof, target_id='stm32h7-1mb" onmouseover="alert(1)')

    parser = _HtmlSecurityParser()
    parser.feed(doc_html)
    tag_names = [t for t, _ in parser.tags]
    assert "img" not in tag_names
    assert "svg" not in tag_names
    assert tag_names.count("script") == 2
    for _, attrs in parser.tags:
        for k, _ in attrs:
            assert not k.lower().startswith("on")
    # Static JS template must construct layer rows via safe DOM APIs, never innerHTML.
    assert "tr.innerHTML" not in doc_html
    assert ".innerHTML" not in doc_html
    assert "createElement" in doc_html and "textContent" in doc_html
    # Embedded JSON payload must escape </script> sequences and decode back cleanly.
    import json

    assert len(parser.scripts) == 2
    decoded = json.loads(parser.scripts[0])
    assert decoded["modelName"] == prof.model_name
    assert "\\u003c/script\\u003e" in doc_html
    # Untrusted target_id is sanitized through get_target allowlist (fallback stm32h7-1mb).
    assert 'id="m-target"' in doc_html
    assert "onmouseover" not in doc_html


def test_order12_6_html_target_resolution_and_canonical_headings() -> None:
    # 1. Explicit valid target overrides defaultHardwareTarget and attaches budget tooltip.
    prof = _dummy_profile()
    prof.default_hardware_target = "esp32s3-8mb"
    html_valid = bundle_standalone_html(prof, target_id="stm32f4-512k")
    parser = _HtmlSecurityParser()
    parser.feed(html_valid)
    target_tags = [dict(attrs) for tag, attrs in parser.tags if dict(attrs).get("id") == "m-target"]
    assert len(target_tags) == 1
    assert "STM32F4" in (target_tags[0].get("title") or "")
    assert '>stm32f4-512k</b>' in html_valid

    # 2. Stale column headings removed; W8A8, W4A8, W4A4 headings present.
    assert "SQNR W8A8" in html_valid
    assert "SQNR W4A8" in html_valid
    assert "SQNR W4A4" in html_valid
    assert "flash W8A8" in html_valid
    for stale in ("SQNR i8", "SQNR i4", "flash i8"):
        assert stale not in html_valid

    # 3. Missing target_id falls back safely through get_target(profile.default_hardware_target).
    html_from_prof = bundle_standalone_html(prof, target_id=None)
    assert '>esp32s3-8mb</b>' in html_from_prof

    # 4. Invalid / missing / malicious target identifiers fall back to stm32h7-1mb.
    for bad in ("unknown-board", "", 'evil" onclick="alert(1)'):
        prof_bad = _dummy_profile()
        prof_bad.default_hardware_target = bad
        html_bad_explicit = bundle_standalone_html(prof_bad, target_id=bad)
        html_bad_default = bundle_standalone_html(prof_bad, target_id=None)
        assert '>stm32h7-1mb</b>' in html_bad_explicit
        assert '>stm32h7-1mb</b>' in html_bad_default
        assert 'onclick=' not in html_bad_explicit.split("<script")[0]
        assert "STM32H7" in html_bad_explicit


def test_p0_onnx_rejects_external_data_path_traversal(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    import onnx.helper as oh
    from onnx import TensorProto

    secret = tmp_path / "secret.bin"
    secret.write_bytes(np.arange(16, dtype=np.float32).tobytes())
    model_dir = tmp_path / "sub"
    model_dir.mkdir()

    tensor = onnx.TensorProto()
    tensor.name = "w"
    tensor.data_type = TensorProto.FLOAT
    tensor.dims.extend([4, 4])
    tensor.data_location = TensorProto.EXTERNAL
    entry = tensor.external_data.add()
    entry.key = "location"
    entry.value = "../secret.bin"

    node = oh.make_node("MatMul", ["x", "w"], ["y"])
    graph = oh.make_graph(
        [node],
        "g",
        [oh.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [oh.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=[tensor],
    )
    model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])
    model_path = model_dir / "escape.onnx"
    onnx.save(model, str(model_path))

    with pytest.raises(ValueError, match="external"):
        load_onnx_as_module(str(model_path))


def _make_external_tensor(name: str, location: str, dims: List[int] | None = None, offset: str | None = None):
    import onnx
    from onnx import TensorProto

    tensor = onnx.TensorProto()
    tensor.name = name
    tensor.data_type = TensorProto.FLOAT
    tensor.dims.extend(dims or [2, 2])
    tensor.data_location = TensorProto.EXTERNAL
    e = tensor.external_data.add()
    e.key = "location"
    e.value = location
    if offset is not None:
        o = tensor.external_data.add()
        o.key = "offset"
        o.value = offset
    return tensor


def test_order12_6_onnx_function_proto_and_all_traversal_vectors(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    onnx = pytest.importorskip("onnx")
    import onnx.helper as oh
    from onnx import TensorProto

    secret = tmp_path / "secret.bin"
    secret.write_bytes(np.arange(16, dtype=np.float32).tobytes())
    model_dir = tmp_path / "models"
    (model_dir / "nested").mkdir(parents=True)
    good_blob = model_dir / "nested" / "weights.bin"
    good_blob.write_bytes(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32).tobytes())

    # 1. Valid nested external data inside permitted directory loads via staging cleanly.
    t_ok = _make_external_tensor("ok_w", "nested/weights.bin", [2, 2])
    ok_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Add", ["x", "ok_w"], ["y"])],
            "ok_graph",
            [oh.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
            [oh.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
            initializer=[t_ok],
        ),
        opset_imports=[oh.make_opsetid("", 17)],
    )
    ok_path = model_dir / "valid_nested.onnx"
    onnx.save(ok_model, str(ok_path))
    loaded_ok = load_onnx_as_module(str(ok_path))
    import torch
    with torch.no_grad():
        res_ok = loaded_ok(torch.ones((2, 2), dtype=torch.float32))
    assert float(res_ok[0, 0]) == pytest.approx(2.0)

    # 2. Adversarial locations on main graph (including absolute, drive, UNC, backslash, missing, negative offset).
    bad_locations = [
        ("../secret.bin", None),
        ("nested/../../secret.bin", None),
        ("..\\secret.bin", None),
        (str(secret), None),
        ("C:secret.bin", None),
        ("/etc/passwd", None),
        (r"\\127.0.0.1\c$\secret.bin", None),
        ("//127.0.0.1/c$/secret.bin", None),
        ("", None),
        ("missing.bin", None),
        ("nested/weights.bin", "-4"),
        ("nested/weights.bin", "abc"),
    ]
    for idx, (loc, off) in enumerate(bad_locations):
        t_bad = _make_external_tensor(f"bad_{idx}", loc, [2, 2], offset=off)
        bm = oh.make_model(
            oh.make_graph(
                [oh.make_node("Identity", ["x"], ["y"])],
                "g",
                [oh.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
                [oh.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
                initializer=[t_bad],
            ),
            opset_imports=[oh.make_opsetid("", 17)],
        )
        p = model_dir / f"bad_{idx}.onnx"
        onnx.save(bm, str(p))
        with pytest.raises(ValueError):
            load_onnx_as_module(str(p))

    # 3. Multiple initializers where one valid + one escaping must fail atomically.
    multi_m = oh.make_model(
        oh.make_graph(
            [oh.make_node("Identity", ["x"], ["y"])],
            "g",
            [oh.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
            [oh.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
            initializer=[_make_external_tensor("good", "nested/weights.bin"), _make_external_tensor("evil", "../secret.bin")],
        ),
        opset_imports=[oh.make_opsetid("", 17)],
    )
    onnx.save(multi_m, str(model_dir / "multi.onnx"))
    with pytest.raises(ValueError, match="traversal"):
        load_onnx_as_module(str(model_dir / "multi.onnx"))

    # 4. FunctionProto external-data bypass (direct Constant node in function).
    fn_bad = oh.make_function(
        "adv.domain",
        "BadFn",
        ["x"],
        ["y"],
        [oh.make_node("Constant", [], ["w"], value=_make_external_tensor("fn_w", "../secret.bin")), oh.make_node("Identity", ["x"], ["y"])],
        opset_imports=[oh.make_opsetid("", 17), oh.make_opsetid("adv.domain", 1)],
    )
    fn_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Identity", ["x"], ["y"])],
            "g",
            [oh.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
            [oh.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
        ),
        opset_imports=[oh.make_opsetid("", 17), oh.make_opsetid("adv.domain", 1)],
        functions=[fn_bad],
    )
    onnx.save(fn_model, str(model_dir / "fn_escape.onnx"))
    with pytest.raises(ValueError, match="function adv.domain::BadFn"):
        load_onnx_as_module(str(model_dir / "fn_escape.onnx"))

    # 5. Multiple functions where the second function hides a nested GraphProto escaping reference.
    fn_clean = oh.make_function(
        "adv.domain", "CleanFn", ["x"], ["y"], [oh.make_node("Identity", ["x"], ["y"])],
        opset_imports=[oh.make_opsetid("", 17)],
    )
    sub_then = oh.make_graph(
        [oh.make_node("Constant", [], ["z"], value=_make_external_tensor("sub_w", "../secret.bin"))],
        "then_g", [], [oh.make_tensor_value_info("z", TensorProto.FLOAT, [2, 2])],
    )
    sub_else = oh.make_graph(
        [oh.make_node("Constant", [], ["z"], value=oh.make_tensor("ok_c", TensorProto.FLOAT, [2, 2], [0.0, 0.0, 0.0, 0.0]))],
        "else_g", [], [oh.make_tensor_value_info("z", TensorProto.FLOAT, [2, 2])],
    )
    fn_nested = oh.make_function(
        "adv.domain", "NestedFn", ["cond"], ["y"],
        [oh.make_node("If", ["cond"], ["y"], then_branch=sub_then, else_branch=sub_else)],
        opset_imports=[oh.make_opsetid("", 17)],
    )
    fn_nested_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Identity", ["x"], ["y"])],
            "g",
            [oh.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
            [oh.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
        ),
        opset_imports=[oh.make_opsetid("", 17)],
        functions=[fn_clean, fn_nested],
    )
    onnx.save(fn_nested_model, str(model_dir / "fn_nested_escape.onnx"))
    with pytest.raises(ValueError, match="function adv.domain::NestedFn"):
        load_onnx_as_module(str(model_dir / "fn_nested_escape.onnx"))

    # 6. Symlink / Windows junction escape checks.
    sym_path = model_dir / "sym_escape.bin"
    try:
        os.symlink(secret, sym_path)
    except OSError:
        pass
    else:
        sym_m = oh.make_model(
            oh.make_graph(
                [oh.make_node("Identity", ["x"], ["y"])], "g",
                [oh.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
                [oh.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
                initializer=[_make_external_tensor("sym_w", "sym_escape.bin")],
            ),
            opset_imports=[oh.make_opsetid("", 17)],
        )
        onnx.save(sym_m, str(model_dir / "sym.onnx"))
        with pytest.raises(ValueError, match="symlink|outside"):
            load_onnx_as_module(str(model_dir / "sym.onnx"))

    if sys.platform == "win32":
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        (outside_dir / "j.bin").write_bytes(np.arange(4, dtype=np.float32).tobytes())
        junc = model_dir / "junc"
        mk = subprocess.run(["cmd", "/c", "mklink", "/J", str(junc), str(outside_dir)], capture_output=True)
        if mk.returncode == 0:
            try:
                jm = oh.make_model(
                    oh.make_graph(
                        [oh.make_node("Identity", ["x"], ["y"])], "g",
                        [oh.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
                        [oh.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
                        initializer=[_make_external_tensor("jw", "junc/j.bin")],
                    ),
                    opset_imports=[oh.make_opsetid("", 17)],
                )
                onnx.save(jm, str(model_dir / "junc.onnx"))
                with pytest.raises(ValueError, match="outside|symlink"):
                    load_onnx_as_module(str(model_dir / "junc.onnx"))
            finally:
                subprocess.run(["cmd", "/c", "rmdir", str(junc)], capture_output=True)


def test_p1_ort_export_uses_calibration_data_reader() -> None:
    prof = _dummy_profile()
    code = export_config(prof, runtime="onnxruntime", plan={"layer0": "W8A8"})
    ast.parse(code)
    assert "calibration_data_reader=" in code
    assert "CalibrationDataReader" in code
    assert "calibration_data=[" not in code


def test_p1_w4a8_vs_w4a4_activation_metrics_and_sram_distinct() -> None:
    torch = pytest.importorskip("torch")
    from bitlens.memory_planner import working_sram_bytes

    assert working_sram_bytes(1024, 1024, "W4A8") == 2048  # 8-bit activations
    assert working_sram_bytes(1024, 1024, "W4A4") == 1024  # 4-bit activations

    model = torch.nn.Sequential(torch.nn.Linear(16, 8)).eval()
    doc = bitlens_profile(model, torch.randn(4, 16))
    m = doc.layers[0].metrics_by_precision
    assert {"FP32", "FP16", "W8A8", "W4A8", "W4A4"}.issubset(m.keys())
    assert m["W4A8"].working_sram_bytes == 2 * m["W4A4"].working_sram_bytes
    assert m["W4A8"].activation_sqnr_db == pytest.approx(m["W8A8"].activation_sqnr_db)


def test_p1_asymmetric_quantization_includes_zero_for_positive_range() -> None:
    x = np.linspace(1.0, 5.0, 256, dtype=np.float32)
    dequant, scale, zp = qm.quantize_asymmetric_per_tensor(x, 8)
    assert zp == 0
    assert scale == pytest.approx(5.0 / 255.0, rel=1e-5)
    # Zero must remain exactly representable on the quantized grid.
    assert (0 - zp) * scale == 0.0
    assert np.allclose(dequant, x, atol=scale)


def test_p1_asymmetric_quantization_rejects_nan_and_inf() -> None:
    with pytest.raises(ValueError, match="finite"):
        qm.quantize_asymmetric_per_tensor(np.array([0.0, float("nan")], dtype=np.float32), 8)
    with pytest.raises(ValueError, match="finite"):
        qm.quantize_asymmetric_per_tensor(np.array([0.0, float("inf")], dtype=np.float32), 8)


def test_p1_onnx_4d_batchnorm_and_buffers_execute_accurately(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    torch = pytest.importorskip("torch")
    import inspect

    class StandaloneBN(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.relu = torch.nn.ReLU()
            self.bn = torch.nn.BatchNorm2d(8)
            torch.nn.init.normal_(self.bn.weight, mean=1.1, std=0.2)
            torch.nn.init.normal_(self.bn.bias, mean=0.1, std=0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Put BN after ReLU so torch.onnx.export cannot fold it into Conv2d.
            return self.bn(self.relu(self.conv(x)))

    torch.manual_seed(0)
    m = StandaloneBN().eval()
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        ref = m(x)

    onnx_path = tmp_path / "bn4d.onnx"
    kwargs = {"opset_version": 18, "input_names": ["x"], "output_names": ["y"]}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(m, x, str(onnx_path), **kwargs)

    loaded = load_onnx_as_module(str(onnx_path))
    with torch.no_grad():
        actual = loaded(x)
    assert torch.allclose(actual, ref, atol=1e-4)
    # Buffers must be registered on the module (visible via named_buffers()).
    assert len(list(loaded.named_buffers())) >= 1


def test_sec10_excess_kurtosis_scale_invariant_and_model_name_safe() -> None:
    rng = np.random.default_rng(9)
    x = rng.standard_normal(50_000) * 0.05
    x[::10_000] = 25.0
    k_big = qm.excess_kurtosis(x)
    k_small = qm.excess_kurtosis(x * 1e-4)
    assert k_small == pytest.approx(k_big, rel=1e-3)

    prof = _dummy_profile(model_name='foo"""\nimport os; os.system("echo pwn")')
    for rt in ("torchao", "onnxruntime", "tflitemicro"):
        code = export_config(prof, runtime=rt)
        ast.parse(code)
        assert "os.system" not in code or '"""' not in code.split('"""')[1]


def test_p1_ort_exported_script_executes_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch = pytest.importorskip("torch")
    import inspect

    class TinyORTNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
            self.fc = torch.nn.Linear(4 * 8 * 8, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.relu(self.conv(x))
            return self.fc(y.flatten(1))

    m = TinyORTNet().eval()
    sample = torch.randn(4, 3, 8, 8)
    onnx_path = tmp_path / "tiny.onnx"
    kwargs = {"opset_version": 18, "input_names": ["x"], "output_names": ["y"]}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(m, sample[:1], str(onnx_path), **kwargs)

    prof = bitlens_profile(m, sample)
    code = export_config(prof, runtime="onnxruntime", plan={"fc": "FP16"}, default_precision="W8A8")
    ns: Dict[str, object] = {"__name__": "ort_test"}
    exec(compile(code, "<ort-export>", "exec"), ns)

    out_onnx = tmp_path / "tiny_q.onnx"
    calib = np.random.default_rng(1).standard_normal((4, 3, 8, 8)).astype(np.float32)
    # Verify mismatched exclusion fails loudly, while matched `fc` quantizes cleanly.
    with pytest.raises(ValueError, match="did not match"):
        ns["resolve_ort_nodes_to_exclude"](str(onnx_path), ["nonexistent_layer"], strict=True)  # type: ignore[operator]
    ns["quantize"](str(onnx_path), str(out_onnx), calib, strict_exclusions=True)  # type: ignore[operator]
    assert out_onnx.is_file() and out_onnx.stat().st_size > 0


def test_p1_onnx_conv1d_and_asymmetric_padding_match_reference(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    import onnx.helper as oh
    from onnx import TensorProto
    torch = pytest.importorskip("torch")
    import onnxruntime as ort

    w = np.random.default_rng(4).standard_normal((4, 2, 3)).astype(np.float32)
    x = np.random.default_rng(5).standard_normal((1, 2, 10)).astype(np.float32)
    node = oh.make_node("Conv", ["x", "w"], ["y"], pads=[1, 2], strides=[1], dilations=[1])
    w_init = onnx.numpy_helper.from_array(w, name="w")
    graph = oh.make_graph(
        [node],
        "conv1d_asym",
        [oh.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 10])],
        [oh.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 11])],
        initializer=[w_init],
    )
    model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])
    p = tmp_path / "conv1d_asym.onnx"
    onnx.save(model, str(p))

    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    expected = sess.run(None, {"x": x})[0]
    mod = load_onnx_as_module(str(p))
    with torch.no_grad():
        actual = mod(torch.from_numpy(x)).numpy()
    assert actual.shape == expected.shape
    assert np.allclose(actual, expected, atol=1e-5)


class _RichTestNet:
    @staticmethod
    def build():
        import torch

        class RichNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.up = torch.nn.ConvTranspose2d(4, 6, 3, stride=2, padding=1, groups=2, bias=False)
                self.gn = torch.nn.GroupNorm(2, 6)
                self.shared = torch.nn.Linear(6, 6)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = self.gn(self.up(x)).mean(dim=(2, 3))
                return self.shared(self.shared(y))

        RichNet.__module__ = __name__
        return RichNet


def test_sec10_convtranspose_multicall_groupnorm_training_and_calibration_cli(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from typer.testing import CliRunner
    from bitlens.cli import app

    net = _RichTestNet.build()().train()
    assert net.training is True
    doc = bitlens_profile(net, torch.randn(2, 4, 4, 4))
    # training mode must be restored in finally.
    assert net.training is True
    names = {l.name: l for l in doc.layers}
    assert set(names.keys()) == {"up", "gn", "shared"}
    # ConvTranspose per-channel axis is 1 (shape[1] = 3 -> 3 * 4 = 12 scale bytes, matching TS).
    up_layer = names["up"]
    assert up_layer.metrics_by_precision["W8A8"].flash_bytes == up_layer.param_count + 12
    # Multi-call shared linear FLOPs = 2 calls * 2 * 6 * 6 + 2 * 6 = 156 per sample.
    assert names["shared"].flops == 2 * (2 * 6 * 6 + 6)

    # CLI --calibration-data (.npy) with pickle disallowed: test ONNX path & .pt pickle guard.
    onnx_path = tmp_path / "rich.onnx"
    calib_path = tmp_path / "calib.npy"
    out_json = tmp_path / "rich.bitlens.json"
    sample = torch.randn(2, 4, 4, 4)
    import inspect
    kwargs = {"opset_version": 18, "input_names": ["x"], "output_names": ["y"]}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    # Export a clean single-call Conv2d ONNX model for CLI --calibration-data verification.
    tiny = torch.nn.Sequential(torch.nn.Conv2d(4, 4, 3, padding=1)).eval()
    torch.onnx.export(tiny, sample[:1], str(onnx_path), **kwargs)
    np.save(calib_path, np.random.default_rng(2).standard_normal((2, 4, 4, 4)).astype(np.float32))
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "profile",
            str(onnx_path),
            "--input-shape",
            "1,4,4,4",
            "--calibration-data",
            str(calib_path),
            "--export",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_json.is_file()

