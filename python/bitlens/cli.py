"""Typer + Rich terminal CLI for BitLens.

Commands:

* ``bitlens profile model.pt --target stm32h7-1mb --export model.bitlens.json``
  profiles a PyTorch ``.pt`` / ``.pth`` module or an ``.onnx`` graph in a
  single calibration pass and prints a hardware-budget-aware summary.
* ``bitlens targets`` lists the built-in MCU / edge hardware budgets.
* ``bitlens demo`` profiles the built-in toy ConvNet so the whole pipeline
  can be exercised without any checkpoint on disk.
* ``bitlens export-config report.bitlens.json --runtime torchao`` regenerates
  deployment configs from an existing profile.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table

from .config_export import SUPPORTED_RUNTIMES, recommended_plan
from .hardware_targets import DEFAULT_TARGET_ID, all_targets, get_target
from .schema import BitLensProfile, TensorDistribution

app = typer.Typer(
    name="bitlens",
    help="Chrome DevTools for neural network quantization.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
console = Console()


def _parse_shape(raw: str) -> List[int]:
    try:
        shape = [int(part) for part in raw.replace("x", ",").split(",") if part.strip()]
    except ValueError as exc:
        raise typer.BadParameter(
            f"Could not parse input shape {raw!r}; use comma separated ints like 1,3,224,224"
        ) from exc
    if not shape or any(dim <= 0 for dim in shape):
        raise typer.BadParameter("Input shape must contain positive integers")
    return shape


def _load_model(path: Path, *, trust_pickle: bool = False):
    """Load a torch module from ``.pt`` / ``.pth`` or convert an ``.onnx`` graph.

    Safe tensor-only deserialization (``weights_only=True``) is attempted first
    unless ``trust_pickle=True`` is explicitly requested, because arbitrary
    ``.pt``/``.pth`` pickle payloads execute code upon load.
    """
    import torch

    suffix = path.suffix.lower()
    if suffix == ".onnx":
        from .profiler import load_onnx_as_module

        return load_onnx_as_module(str(path))
    if suffix in (".pt", ".pth", ".ckpt"):
        if trust_pickle:
            obj = torch.load(str(path), map_location="cpu", weights_only=False)
        else:
            try:
                obj = torch.load(str(path), map_location="cpu", weights_only=True)
            except Exception as exc:
                raise typer.BadParameter(
                    f"{path} could not be loaded safely with weights_only=True "
                    "(full pickled nn.Module checkpoints can run arbitrary code on load). "
                    "Pass --trust-pickle ONLY if you trust this file's origin, "
                    "export to .onnx, or call bitlens.profile(model, sample) from Python."
                ) from exc
        if hasattr(obj, "eval") and hasattr(obj, "parameters"):
            return obj
        raise typer.BadParameter(
            f"{path} contains {type(obj).__name__}, not an nn.Module. "
            "Export the full module (torch.save(model)) and pass --trust-pickle "
            "for trusted files, export an .onnx graph, or use bitlens.profile(model, sample_input)."
        )
    raise typer.BadParameter(f"Unsupported model format {suffix!r}; use .pt, .pth or .onnx")


_DIST_FIELD_MAP = {
    "shape": "shape",
    "numElements": "num_elements",
    "min": "min",
    "max": "max",
    "absMax": "abs_max",
    "mean": "mean",
    "std": "std",
    "medianAbs": "median_abs",
    "p99_9": "p99_9",
    "p00_1": "p00_1",
    "kurtosis": "kurtosis",
    "outlierRatio": "outlier_ratio",
    "histogramBins": "histogram_bins",
    "histogramCounts": "histogram_counts",
}


def _dist_from_json(raw: dict, where: str) -> "TensorDistribution":
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: expected distribution object")
    shape = raw.get("shape")
    if not isinstance(shape, list) or not shape or not all(isinstance(s, int) and s >= 0 for s in shape):
        raise ValueError(f"{where}.shape: expected non-empty list of non-negative integers")
    bins = raw.get("histogramBins")
    counts = raw.get("histogramCounts")
    if not isinstance(bins, list) or len(bins) != 129:
        raise ValueError(f"{where}.histogramBins: expected 129 edges")
    if not isinstance(counts, list) or len(counts) != 128 or not all(isinstance(c, int) and c >= 0 for c in counts):
        raise ValueError(f"{where}.histogramCounts: expected 128 non-negative counts")
    if int(raw.get("numElements", -1)) < 0:
        raise ValueError(f"{where}.numElements: expected >= 0")
    return TensorDistribution(**{_DIST_FIELD_MAP[k]: v for k, v in raw.items() if k in _DIST_FIELD_MAP})


def _load_profile(path: Path) -> BitLensProfile:
    """Rebuild and validate a BitLensProfile from a ``.bitlens.json`` document."""
    import json
    from .memory_planner import normalize_precision
    from .schema import LayerProfile, PrecisionMetrics, SUPPORTED_SCHEMA_VERSIONS

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        console.print("[red]Profile root must be a JSON object[/red]")
        raise typer.Exit(code=2)
    version = data.get("schemaVersion")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        console.print(
            f"[red]schemaVersion {version!r} is not supported "
            f"(expected one of {SUPPORTED_SCHEMA_VERSIONS})[/red]"
        )
        raise typer.Exit(code=2)
    if not isinstance(data.get("modelName"), str) or not data["modelName"].strip():
        console.print("[red]modelName must be a non-empty string[/red]")
        raise typer.Exit(code=2)
    raw_layers = data.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        console.print("[red]Profile contains no layers[/red]")
        raise typer.Exit(code=2)

    layers = []
    seen_indices = set()
    try:
        for i, raw in enumerate(raw_layers):
            idx = int(raw["index"])
            if idx < 0 or idx in seen_indices:
                raise ValueError(f"layers[{i}].index={idx} invalid or duplicate")
            seen_indices.add(idx)
            param_count = int(raw["paramCount"])
            flops = int(raw["flops"])
            if param_count < 0 or flops < 0:
                raise ValueError(f"layers[{i}] negative paramCount or flops")
            rec_prec = normalize_precision(raw["recommendedPrecision"])
            raw_metrics = raw["metricsByPrecision"]
            parsed_metrics: dict[str, PrecisionMetrics] = {}
            for k, m in raw_metrics.items():
                norm_k = normalize_precision(k)
                flash_b = int(m["flashBytes"])
                sram_b = int(m["workingSramBytes"])
                if flash_b < 0 or sram_b < 0:
                    raise ValueError(f"layers[{i}].metricsByPrecision.{k} negative bytes")
                parsed_metrics[norm_k] = PrecisionMetrics(
                    weight_sqnr_db=float(m["weightSqnrDb"]),
                    activation_sqnr_db=float(m["activationSqnrDb"]),
                    combined_sqnr_db=float(m["combinedSqnrDb"]),
                    flash_bytes=flash_b,
                    working_sram_bytes=sram_b,
                )
            if "W4A8" not in parsed_metrics and "W4A4" in parsed_metrics and "W8A8" in parsed_metrics:
                m4 = parsed_metrics["W4A4"]
                m8 = parsed_metrics["W8A8"]
                parsed_metrics["W4A8"] = PrecisionMetrics(
                    weight_sqnr_db=m4.weight_sqnr_db,
                    activation_sqnr_db=m8.activation_sqnr_db,
                    combined_sqnr_db=min(m4.weight_sqnr_db, m8.activation_sqnr_db),
                    flash_bytes=m4.flash_bytes,
                    working_sram_bytes=m8.working_sram_bytes,
                )
            layers.append(
                LayerProfile(
                    index=idx,
                    name=str(raw["name"]),
                    module_type=str(raw["moduleType"]),
                    param_count=param_count,
                    flops=flops,
                    weight_dist=_dist_from_json(raw["weightDist"], f"layers[{i}].weightDist"),
                    activation_dist=_dist_from_json(raw["activationDist"], f"layers[{i}].activationDist"),
                    metrics_by_precision=parsed_metrics,
                    is_outlier_sensitive=bool(raw["isOutlierSensitive"]),
                    recommended_precision=rec_prec,
                    recommendation_note=str(raw["recommendationNote"]),
                )
            )
    except (KeyError, TypeError, ValueError) as exc:
        console.print(f"[red]Invalid profile: {exc}[/red]")
        raise typer.Exit(code=2)

    return BitLensProfile(
        model_name=data["modelName"],
        timestamp=data.get("timestamp", ""),
        input_shape=data.get("inputShape", []),
        total_params=int(data.get("totalParams", 0)),
        total_flops=int(data.get("totalFlops", 0)),
        default_hardware_target=data.get("defaultHardwareTarget", DEFAULT_TARGET_ID),
        layers=layers,
        schema_version=str(version),
    )


def _print_summary(profile: BitLensProfile, target_id: str) -> None:
    target = get_target(target_id)
    flash = sum(
        (l.metrics_by_precision.get("W8A8") or l.metrics_by_precision["INT8"]).flash_bytes
        for l in profile.layers
    )
    peak_sram = max(
        (
            (l.metrics_by_precision.get("W8A8") or l.metrics_by_precision["INT8"]).working_sram_bytes
            for l in profile.layers
        ),
        default=0,
    )
    outlier_layers = [l for l in profile.layers if l.is_outlier_sensitive]

    header = Table.grid(padding=(0, 2))
    header.add_row(
        "[bold cyan]BitLens profile[/bold cyan]",
        f"[bold]{profile.model_name}[/bold]",
    )
    header.add_row("params", f"{profile.total_params:,}")
    header.add_row("flops", f"{profile.total_flops / 1e6:.1f}M")
    header.add_row("layers", str(len(profile.layers)))
    header.add_row(
        "W8A8 flash",
        f"{flash / 1024:.1f} KB / {target.max_flash_bytes / 1024:.0f} KB "
        + ("[green]within budget[/green]" if flash <= target.max_flash_bytes else "[red]over budget[/red]"),
    )
    header.add_row(
        "W8A8 peak SRAM",
        f"{peak_sram / 1024:.1f} KB / {target.max_sram_bytes / 1024:.0f} KB "
        + ("[green]within budget[/green]" if peak_sram <= target.max_sram_bytes else "[red]over budget[/red]"),
    )
    console.print(header)

    if outlier_layers:
        radar = Table(
            title="Quantization-fragile layers (outlier radar)",
            title_style="bold rose",
        )
        radar.add_column("#", justify="right")
        radar.add_column("layer")
        radar.add_column("type")
        radar.add_column("Omega", justify="right")
        radar.add_column("kurtosis", justify="right")
        radar.add_column("W8A8 SQNR", justify="right")
        radar.add_column("verdict", overflow="fold")
        for layer in outlier_layers[:8]:
            m8 = layer.metrics_by_precision.get("W8A8") or layer.metrics_by_precision["INT8"]
            radar.add_row(
                str(layer.index),
                layer.name,
                layer.module_type,
                f"{layer.activation_dist.outlier_ratio:.1f}",
                f"{layer.activation_dist.kurtosis:.1f}",
                f"{m8.combined_sqnr_db:.1f} dB",
                layer.recommendation_note,
            )
        console.print(radar)


def _load_calibration_array(path: Path, expected_shape: Optional[List[int]], device: str):
    """Safely load a numeric calibration batch from `.npy` or `.npz` with pickle disabled."""
    import numpy as np
    import torch

    suffix = path.suffix.lower()
    if suffix not in (".npy", ".npz"):
        raise typer.BadParameter(f"Calibration data must be .npy or .npz (got {suffix!r})")
    loaded = np.load(str(path), allow_pickle=False)
    if suffix == ".npz":
        if not loaded.files:
            raise typer.BadParameter(f"{path} is an empty .npz archive")
        arr = np.asarray(loaded[loaded.files[0]], dtype=np.float32)
        loaded.close()
    else:
        arr = np.asarray(loaded, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise typer.BadParameter(f"{path} calibration array must be non-empty and finite")
    if expected_shape and len(arr.shape) != len(expected_shape):
        raise typer.BadParameter(
            f"Calibration rank mismatch: got {list(arr.shape)}, expected rank {len(expected_shape)} (like {expected_shape})"
        )
    if expected_shape and tuple(arr.shape[1:]) != tuple(expected_shape[1:]):
        raise typer.BadParameter(
            f"Calibration feature shape mismatch: got {list(arr.shape)}, expected (*, {', '.join(str(d) for d in expected_shape[1:])})"
        )
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device)


@app.command()
def profile(
    model: Path = typer.Argument(..., exists=True, readable=True, help="Path to a .pt/.pth nn.Module or .onnx graph"),
    input_shape: str = typer.Option("1,3,224,224", "--input-shape", help="Calibration tensor shape, comma separated"),
    target: str = typer.Option(DEFAULT_TARGET_ID, "--target", help="Hardware target id (see bitlens targets)"),
    export: Optional[Path] = typer.Option(None, "--export", "-o", help="Write the .bitlens.json profile here"),
    html: Optional[Path] = typer.Option(None, "--html", help="Write a standalone single-file HTML report here"),
    device: str = typer.Option("cpu", "--device", help="Torch device for the calibration pass"),
    calibration_data: Optional[Path] = typer.Option(
        None,
        "--calibration-data",
        exists=True,
        readable=True,
        help="Optional .npy or .npz calibration batch (loaded safely with allow_pickle=False)",
    ),
    include_batchnorm: bool = typer.Option(
        False,
        "--include-batchnorm",
        help="Also hook standalone BatchNorm1d/2d/3d modules alongside Conv/Linear/LayerNorm/GroupNorm",
    ),
    trust_pickle: bool = typer.Option(
        False,
        "--trust-pickle",
        help="Opt into unsafe pickle deserialization (weights_only=False) for trusted full nn.Module .pt/.pth checkpoints",
    ),
    calibration_batch: int = typer.Option(
        16,
        "--calibration-batch",
        min=1,
        help="Number of calibration samples collected in one forward pass. Distributions aggregate all samples; SRAM and FLOPs always report single-inference batch size 1",
    ),
) -> None:
    """Profile a model in a single calibration forward pass."""
    from .profiler import profile as run_profile

    shape = _parse_shape(input_shape)
    if calibration_batch < 1:
        raise typer.BadParameter("--calibration-batch must be >= 1")
    if len(shape) >= 2:
        shape[0] = calibration_batch
    loaded = _load_model(model, trust_pickle=trust_pickle)
    with console.status(f"[cyan]Calibrating {model.name} on {device}...[/cyan]"):
        import torch

        if calibration_data is not None:
            sample = _load_calibration_array(calibration_data, shape, device)
        else:
            sample = torch.randn(*shape, device=device)
        doc = run_profile(
            loaded,
            sample,
            export=str(export) if export else None,
            html=str(html) if html else None,
            target=target,
            device=device,
            model_name=model.stem,
            include_batchnorm=include_batchnorm,
        )
    _print_summary(doc, target)
    if export:
        console.print(f"\n[green]Profile written to[/green] {export}")
    if html:
        console.print(f"[green]HTML report written to[/green] {html}")


@app.command()
def targets() -> None:
    """List the built-in hardware targets."""
    table = Table(title="BitLens hardware targets")
    table.add_column("id", style="cyan")
    table.add_column("name", overflow="fold")
    table.add_column("max flash", justify="right")
    table.add_column("max SRAM", justify="right")
    table.add_column("precisions")
    for spec in all_targets():
        table.add_row(
            spec.id,
            spec.name,
            f"{spec.max_flash_bytes / 1024:.0f} KB",
            f"{spec.max_sram_bytes / 1024:.0f} KB",
            "/".join(spec.supported_precisions),
        )
    console.print(table)


#: Calibration samples used by ``bitlens demo``: enough for the trailing
#: LayerNorm / Linear layers to aggregate 16 * 32 = 512 activation values
#: into smooth 128-bin histograms, while SRAM stays single-inference.
DEMO_CALIBRATION_BATCH = 16

#: Systematic activation outlier feeding the demo classifier head: one
#: normalized feature channel enters ``head`` at a fixed high gain (the
#: per-channel scale heterogeneity a trained stem develops after BN
#: folding, kept out of the LayerNorm so the demo keeps all three verdict
#: families: W4A8 candidates, an INT4-hostile normalization layer and this
#: genuine outlier-sensitive head). 16x on an active channel lands the
#: head's input at Omega ~41x / kurtosis ~26, the documented regime that
#: breaks per-tensor activation INT8.
DEMO_OUTLIER_CHANNEL = 3
DEMO_OUTLIER_CHANNEL_GAIN = 16.0


@app.command()
def demo(
    export: Path = typer.Option(Path("demo.bitlens.json"), "--export", help="Output .bitlens.json path"),
    html: Optional[Path] = typer.Option(Path("demo-report.html"), "--html", help="Output HTML report path"),
    target: str = typer.Option(DEFAULT_TARGET_ID, "--target", help="Hardware target id"),
) -> None:
    """Profile the built-in toy ConvNet (Conv + BN + ReLU + Linear + LayerNorm)."""
    import torch
    from torch import nn

    from .profiler import profile as run_profile

    class ToyConvNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
            self.norm = nn.LayerNorm(32)
            self.head = nn.Linear(32, 10)
            # Realistic post-training LayerNorm gamma: 1.0 + 0.08 * randn
            # instead of the all-ones delta spike a fresh init produces, so
            # the weight histogram and per-tensor quantization SQNR reflect
            # a trained network.
            nn.init.normal_(self.norm.weight, mean=1.0, std=0.08)
            # Systematic activation outlier channel: one normalized feature
            # enters the classifier head at a fixed high gain (the
            # per-channel scale heterogeneity a trained stem develops after
            # BN folding), so the demo network carries a genuine
            # outlier-sensitive layer feeding ``head`` instead of an
            # unrealistically clean stream.
            head_gain = torch.ones(32)
            head_gain[DEMO_OUTLIER_CHANNEL] = DEMO_OUTLIER_CHANNEL_GAIN
            self.register_buffer("head_gain", head_gain)

        def forward(self, x):
            x = self.stem(x)
            x = x.mean(dim=(2, 3))
            x = self.norm(x)
            x = x * self.head_gain
            return self.head(x)

    torch.manual_seed(7)
    model = ToyConvNet()
    sample = torch.randn(DEMO_CALIBRATION_BATCH, 3, 64, 64)
    doc = run_profile(
        model, sample, export=str(export), html=str(html) if html else None, target=target
    )
    _print_summary(doc, target)
    console.print(f"\n[green]Demo profile written to[/green] {export}")
    if html:
        console.print(f"[green]HTML report written to[/green] {html}")


@app.command("export-config")
def export_config_cmd(
    report: Path = typer.Argument(..., exists=True, readable=True, help="Path to a .bitlens.json profile"),
    runtime: str = typer.Option("torchao", "--runtime", help=f"One of {SUPPORTED_RUNTIMES}"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Write the generated config to this path"),
    use_recommendations: bool = typer.Option(
        True, "--recommendations/--no-recommendations",
        help="Use the profile's per-layer recommended precision plan",
    ),
) -> None:
    """Generate a deployment quantization config from an existing profile."""
    from .config_export import export_config as run_export

    doc = _load_profile(report)
    plan = recommended_plan(doc) if use_recommendations else None
    text = run_export(doc, runtime=runtime, plan=plan, output=str(output) if output else None)
    if output:
        console.print(f"[green]{runtime} config written to[/green] {output}")
        if runtime == "tflitemicro":
            header_out = output.with_name(f"{output.stem}_arena.h")
            console.print(f"[green]TFLM C arena header written to[/green] {header_out}")
    else:
        from rich.syntax import Syntax

        lexer = "python"
        console.print(Syntax(text, lexer, line_numbers=False, word_wrap=True))


def main() -> None:
    """Console-script entry point (``bitlens`` on PATH after pip install)."""
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
