"""Tuning probe for the preloaded-profile emergence outliers.

Builds the ViT-Tiny and MobileNetV3-Small layer specs through the real
assembly path and prints the outlier statistics of every flagged layer plus
the specific attention-projection / MLP-fc2 targets, so the spike ratios can
be verified against the required bands (Omega 24-65x, kurtosis > 20) before
regenerating src/data/preloaded-profiles.ts.

Run:  python3 scripts/probe_outliers.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from generate_preloaded_profiles import (  # noqa: E402
    build_profile,
    mobilenet_v3_small_specs,
    vit_tiny_specs,
)


def report(model_name: str, specs, seed: int) -> None:
    profile = build_profile(model_name=model_name, input_shape=(1, 3, 224, 224), specs=specs, seed=seed)
    print(f"== {model_name}: {len(profile.layers)} layers, flagged={sum(1 for l in profile.layers if l.is_outlier_sensitive)}")
    for layer in profile.layers:
        if not layer.is_outlier_sensitive:
            continue
        a = layer.activation_dist
        m8 = layer.metrics_by_precision["INT8"]
        band = "IN-BAND" if 24.0 <= a.outlier_ratio <= 65.0 and a.kurtosis > 20.0 else ""
        print(
            f"  {layer.index:3d} {layer.name:26s} Omega={a.outlier_ratio:7.1f} "
            f"K={a.kurtosis:8.1f} a8={m8.activation_sqnr_db:5.1f} "
            f"rec={layer.recommended_precision:5s} {band}"
        )


if __name__ == "__main__":
    report("ViT-Tiny", vit_tiny_specs(), seed=303)
    report("MobileNetV3-Small", mobilenet_v3_small_specs(), seed=101)
