"""Generate the three preloaded BitLens Studio benchmark profiles.

The models are structurally faithful reconstructions of MobileNetV3-Small
(1.0, 224 input), ResNet-18 (ImageNet) and ViT-Tiny (patch 16, dim 192, depth
12). Weight and activation tensors are synthesized with realistic statistics
(kaiming-style scales, per-channel variance heterogeneity, documented outlier
channels on ViT residual streams, heavy-tailed depthwise weights), then every
displayed number is computed by the REAL bitlens math: distributions, SQNR for
FP16/INT8/INT4, flash, working SRAM and recommendations.

This script needs numpy only (no torch) because it drives
bitlens.profiler.assemble_layer, the exact assembly path used by the live
torch profiler.

Run:  python3 scripts/generate_preloaded_profiles.py
Out:  src/data/preloaded-profiles.ts
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from bitlens.profiler import assemble_layer  # noqa: E402
from bitlens.schema import BitLensProfile, LayerProfile  # noqa: E402


# ---------------------------------------------------------------------------
# Layer spec + tensor synthesis
# ---------------------------------------------------------------------------

class LayerSpec:
    """One layer of a synthetic-but-faithful architecture."""

    def __init__(
        self,
        name: str,
        module_type: str,
        weight_shape: Tuple[int, ...],
        in_shape: Tuple[int, ...],
        out_shape: Tuple[int, ...],
        weight_std: float,
        out_sigma: float,
        act_fn: str = "none",
        channel_axis: int = 1,
        spike_channels: int = 0,
        spike_ratio: float = 6.0,
        spike_mode: str = "burst",  # "burst" (rare extremes) | "sustained" (hot channels)
        spike_cover: float = 1.0,  # fraction of positions covered in sustained mode
        weight_tail: str = "gaussian",  # "gaussian" | "uniform" | "heavy"
        weight_spike_prob: float = 0.0,
        weight_spike_gain: float = 5.0,
        hetero: float = 0.30,
        flops: Optional[int] = None,
    ) -> None:
        self.name = name
        self.module_type = module_type
        self.weight_shape = weight_shape
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.weight_std = weight_std
        self.out_sigma = out_sigma
        self.act_fn = act_fn
        self.channel_axis = channel_axis
        self.spike_channels = spike_channels
        self.spike_ratio = spike_ratio
        self.spike_mode = spike_mode
        self.spike_cover = spike_cover
        self.weight_tail = weight_tail
        self.weight_spike_prob = weight_spike_prob
        self.weight_spike_gain = weight_spike_gain
        self.hetero = hetero
        self.flops = flops


def _apply_act(x: np.ndarray, fn: str) -> np.ndarray:
    if fn == "relu":
        return np.maximum(x, 0.0)
    if fn == "relu6":
        return np.clip(x, 0.0, 6.0)
    if fn == "hswish":
        return (x * np.clip(x + 3.0, 0.0, 6.0) / 6.0).astype(np.float32)
    if fn == "sigmoid":
        return (1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))).astype(np.float32)
    if fn == "gelu":
        # Standard GELU approximation (tanh form).
        inner = np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))
        return (0.5 * x * (1.0 + np.tanh(inner))).astype(np.float32)
    if fn == "layernorm":
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        return ((x - mu) / np.sqrt(var + 1e-5)).astype(np.float32)
    return x


def synth_weight(rng: np.random.Generator, spec: LayerSpec) -> np.ndarray:
    """Synthesize a weight tensor with realistic per-channel statistics.

    ``weight_tail`` controls the family:

    * ``gaussian``: kaiming-style, per-output-channel variance spread
      (a stand-in for batch-norm folding).
    * ``uniform``: light-tailed weights (platykurtic, kurtosis ~ -1.2) that
      quantize well to INT4, common in small trained kernels.
    * ``heavy``: gaussian plus sparse spikes, reproducing the heavy-tailed
      depthwise weights documented for MobileNet inverted residual blocks.
    * ``gamma``: post-training normalization gains centered at 1.0
      (``1.0 + std * randn``), the realistic LayerNorm / BatchNorm affine
      weight a trained network carries; they quantize per-tensor and are
      notoriously INT4-hostile.
    """
    shape = spec.weight_shape
    if spec.weight_tail == "gamma":
        w = (1.0 + rng.standard_normal(shape).astype(np.float32) * spec.weight_std).astype(
            np.float32
        )
        return w
    if spec.weight_tail == "uniform":
        w = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
    else:
        w = rng.standard_normal(shape).astype(np.float32)
    if len(shape) >= 2:
        # Per-output-channel scale spread (BN folding / training dynamics).
        chan = shape[0]
        scales = np.exp(
            rng.normal(0.0, spec.hetero, size=(chan,) + (1,) * (len(shape) - 1))
        )
        w = w * scales.astype(np.float32)
    w = (w * spec.weight_std).astype(np.float32)
    if spec.weight_tail == "heavy":
        # Intra-channel heavy tails: a per-value Gaussian mixture where a
        # fraction of weights draw from a much wider component. Every channel
        # then carries a stretched absmax, so the per-channel INT4 step grows
        # relative to the bulk and weight SQNR collapses below 14 dB: the
        # documented "depthwise convs hate INT4" phenomenon.
        hot = (rng.random(shape) < spec.weight_spike_prob).astype(np.float32)
        mult = 1.0 + hot * (spec.weight_spike_gain - 1.0)
        w = (w * mult).astype(np.float32)
    return w.astype(np.float32)


def synth_activation(
    rng: np.random.Generator, spec: LayerSpec, sigma: float
) -> np.ndarray:
    """Synthesize the layer's input activation tensor from the stream state.

    The base is a per-channel Gaussian mixture (channel RMS spread of 0.22
    log-sigma). ``spike_mode`` then reproduces the two documented activation
    outlier phenomena:

    * ``burst``: sparse extreme bursts on a few channels (CNN feature maps).
      Kurtosis explodes while the median stays put.
    * ``sustained``: whole hot channels inflated by ``spike_ratio`` (ViT
      residual streams, SmoothQuant-style). Two hot channels out of 192 at
      ratio ~15 stretch the per-tensor INT8 step enough to drop activation
      SQNR below 22 dB, exactly the regime SmoothQuant was designed for.
    """
    shape = (1,) + tuple(spec.in_shape)
    x = rng.standard_normal(shape).astype(np.float32)
    axis = spec.channel_axis
    if len(shape) >= 2 and axis < len(shape):
        chan = shape[axis]
        scales = np.exp(rng.normal(0.0, 0.22, size=chan)).astype(np.float32)
        broad = [1] * len(shape)
        broad[axis] = chan
        x = x * scales.reshape(broad)
        if spec.spike_channels > 0:
            hot = rng.choice(chan, size=min(spec.spike_channels, chan), replace=False)
            if spec.spike_mode == "sustained":
                boost = np.ones(chan, dtype=np.float32)
                boost[hot] = (rng.uniform(0.85, 1.0, size=len(hot)) * spec.spike_ratio).astype(np.float32)
                if spec.spike_cover >= 1.0:
                    x = x * boost.reshape(broad)
                else:
                    # Partial coverage: only a fraction of the hot channel's
                    # positions carry the inflated magnitude, which keeps the
                    # range stretched (large step) without adding outlier
                    # energy to the numerator of the SQNR.
                    covered = (rng.random(shape) < spec.spike_cover).astype(np.float32)
                    mult = 1.0 + (boost.reshape(broad) - 1.0) * covered
                    x = x * mult
            else:
                boost = rng.uniform(0.7, 1.0, size=len(hot)) * spec.spike_ratio
                mask = np.zeros(chan, dtype=np.float32)
                mask[hot] = boost.astype(np.float32)
                burst = (rng.random(shape) < 0.35).astype(np.float32)
                x = x + burst * mask.reshape(broad)
    return (x * sigma).astype(np.float32)


def flops_for(spec: LayerSpec) -> int:
    """FLOPs from concrete shapes, mirroring bitlens.profiler formulas."""
    if spec.flops is not None:
        return int(spec.flops)
    w = spec.weight_shape
    if spec.module_type == "Conv2d":
        out_numel = int(np.prod(spec.out_shape)) if spec.out_shape else 0
        kernel = int(np.prod(w[2:])) if len(w) > 2 else 1
        macs = out_numel * int(w[1]) * kernel
        return int(2 * macs + out_numel)  # + bias adds
    if spec.module_type == "Linear":
        out_features, in_features = int(w[0]), int(w[1])
        in_elements = int(np.prod(spec.in_shape)) if spec.in_shape else 1
        batch = max(1, in_elements // max(1, in_features))
        return int(2 * batch * in_features * out_features + batch * out_features)
    return int(5 * int(np.prod(spec.in_shape)))


def build_profile(
    model_name: str,
    input_shape: Tuple[int, ...],
    specs: List[LayerSpec],
    seed: int,
    total_params_override: Optional[int] = None,
    default_target: str = "stm32h7-1mb",
    timestamp: str = "2026-10-19T08:00:00Z",
    extra_params: int = 0,
) -> BitLensProfile:
    """Assemble the full profile document from layer specs.

    The stream RMS passed between layers is simply the next layer's target
    ``out_sigma``: trained networks are normalization-stabilized, so explicit
    per-layer targets reproduce realistic activation scales without running
    the actual convolutions.
    """
    rng = np.random.default_rng(seed)
    layers: List[LayerProfile] = []
    stream_sigma = 0.45  # normalized image input RMS after scaling
    for index, spec in enumerate(specs):
        weight = synth_weight(rng, spec)
        activation = synth_activation(rng, spec, stream_sigma)
        in_elements = int(np.prod(spec.in_shape))
        out_elements = int(np.prod(spec.out_shape))
        layers.append(
            assemble_layer(
                index=index,
                name=spec.name,
                module_type=spec.module_type,
                weight=weight,
                activation_in=activation,
                activation_shape=spec.in_shape,
                in_elements=in_elements,
                out_elements=out_elements,
                flops=flops_for(spec),
            )
        )
        stream_sigma = spec.out_sigma
    total_params = total_params_override or (
        sum(int(np.prod(s.weight_shape)) for s in specs) + extra_params
    )
    return BitLensProfile(
        model_name=model_name,
        timestamp=timestamp,
        input_shape=list(input_shape),
        total_params=total_params,
        total_flops=sum(layer.flops for layer in layers),
        default_hardware_target=default_target,
        layers=layers,
    )


# ---------------------------------------------------------------------------
# MobileNetV3-Small (1.0, 224 input, SE blocks, h-swish)
# ---------------------------------------------------------------------------

def mobilenet_v3_small_specs() -> List[LayerSpec]:
    """Structurally faithful MobileNetV3-Small with torchvision-style names."""
    specs: List[LayerSpec] = []
    spatial = 112

    specs.append(LayerSpec(
        name="features.0.0", module_type="Conv2d", weight_shape=(16, 3, 3, 3),
        in_shape=(3, 224, 224), out_shape=(16, 112, 112),
        weight_std=0.065, out_sigma=0.62, act_fn="hswish",
    ))

    # (block_idx, in_c, exp_c, out_c, stride, se, act, out_spatial)
    blocks = [
        (1, 16, None, 8, 2, False, "relu", 56),
        (2, 8, 72, 24, 2, False, "relu", 28),
        (3, 24, 88, 24, 1, False, "relu", 28),
        (4, 24, 96, 40, 2, True, "hswish", 14),
        (5, 40, 240, 40, 1, True, "hswish", 14),
        (6, 40, 120, 48, 1, True, "hswish", 14),
        (7, 48, 144, 48, 1, True, "hswish", 14),
        (8, 48, 288, 96, 2, True, "hswish", 7),
        (9, 96, 576, 96, 1, True, "hswish", 7),
        (10, 96, 576, 96, 1, True, "hswish", 7),
    ]
    sigma = 0.62
    rng_sigma = np.random.default_rng(5)
    for (idx, cin, exp_c, cout, stride, se, act, out_hw) in blocks:
        base = f"features.{idx}.block"
        sub = 0
        if exp_c is not None:
            specs.append(LayerSpec(
                name=f"{base}.0.0", module_type="Conv2d", weight_shape=(exp_c, cin, 1, 1),
                in_shape=(cin, spatial, spatial), out_shape=(exp_c, spatial, spatial),
                weight_std=float(0.05 + 0.04 * rng_sigma.random()),
                out_sigma=float(sigma * 1.25), act_fn=act,
                spike_channels=(2 if idx == 2 else 0), spike_ratio=11.0,
            ))
            sub = 1
            cin = exp_c
        # Depthwise kernels: uniform tails quantize cleanly to INT4 (W4A8
        # candidates); two late blocks carry heavy-tailed weights instead.
        dw_tail = "heavy" if idx in (9, 10) else "uniform"
        specs.append(LayerSpec(
            name=f"{base}.{sub}.0", module_type="Conv2d", weight_shape=(cin, 1, 3, 3),
            in_shape=(cin, spatial, spatial), out_shape=(cin, out_hw, out_hw),
            weight_std=0.09, out_sigma=float(sigma * 1.1), act_fn=act,
            weight_tail=dw_tail,
            weight_spike_prob=(0.25 if dw_tail == "heavy" else 0.0),
            weight_spike_gain=4.5,
            spike_channels=(3 if idx == 8 else 0), spike_ratio=11.0,
        ))
        spatial = out_hw
        if se:
            reduced = max(8, cin // 4)
            specs.append(LayerSpec(
                name=f"{base}.{sub + 1}.fc1", module_type="Conv2d",
                weight_shape=(reduced, cin, 1, 1),
                in_shape=(cin,), out_shape=(reduced,),
                weight_std=0.08, out_sigma=0.9, act_fn="relu",
                hetero=0.45, spike_channels=(1 if idx == 9 else 0), spike_ratio=13.0,
                weight_tail="uniform",
            ))
            # SE fc2 (the squeeze-excite MLP down-projection, the CNN analog
            # of a transformer MLP fc2) carries the CNN flavor of the
            # emergence outlier on the late blocks: five sustained high-gain
            # descriptor channels. The per-block ratios are hand-tuned so
            # every descriptor lands inside the Omega 24-65x band with
            # kurtosis > 20 despite the small-tensor draw variance; only the
            # larger late descriptors (72-144 elements) are used because
            # 30-element tensors are too draw-dominated for a stable verdict.
            fc2_outlier_ratio = {8: 20.0, 9: 17.0, 10: 19.0}
            specs.append(LayerSpec(
                name=f"{base}.{sub + 1}.fc2", module_type="Conv2d",
                weight_shape=(cin, reduced, 1, 1),
                in_shape=(reduced,), out_shape=(cin,),
                weight_std=0.09, out_sigma=0.55, act_fn="sigmoid", hetero=0.4,
                weight_tail="uniform",
                spike_channels=(5 if idx in fc2_outlier_ratio else 0),
                spike_ratio=float(fc2_outlier_ratio.get(idx, 0.0)),
                spike_mode="sustained",
            ))
            sigma *= 0.62  # SE gating scales the residual stream down
        specs.append(LayerSpec(
            name=f"{base}.{sub + 2 if se else sub + 1}", module_type="Conv2d",
            weight_shape=(cout, cin, 1, 1),
            in_shape=(cin, spatial, spatial), out_shape=(cout, spatial, spatial),
            weight_std=float(0.045 + 0.03 * rng_sigma.random()),
            out_sigma=float(np.clip(sigma * 0.9, 0.3, 1.6)), act_fn="none",
        ))
        sigma = float(np.clip(sigma * 1.05, 0.3, 1.6))

    specs.append(LayerSpec(
        name="features.11.0", module_type="Conv2d", weight_shape=(1024, 96, 1, 1),
        in_shape=(96, 7, 7), out_shape=(1024, 7, 7),
        weight_std=0.05, out_sigma=1.35, act_fn="hswish",
        spike_channels=2, spike_ratio=11.0,
    ))
    specs.append(LayerSpec(
        name="classifier.1", module_type="Linear", weight_shape=(1000, 1024),
        in_shape=(1024,), out_shape=(1000,),
        weight_std=0.028, out_sigma=1.0, act_fn="none", channel_axis=1,
    ))
    return specs


# ---------------------------------------------------------------------------
# ResNet-18 (ImageNet, torchvision naming)
# ---------------------------------------------------------------------------

def resnet18_specs() -> List[LayerSpec]:
    specs: List[LayerSpec] = []
    specs.append(LayerSpec(
        name="conv1", module_type="Conv2d", weight_shape=(64, 3, 7, 7),
        in_shape=(3, 224, 224), out_shape=(64, 112, 112),
        weight_std=0.048, out_sigma=0.85, act_fn="relu",
    ))
    sigma = 0.85
    spatial = 56
    channels = 64
    # (stage, out_c, stride); two basic blocks per stage.
    for stage, out_c, stride in ((1, 64, 1), (2, 128, 2), (3, 256, 2), (4, 512, 2)):
        for b in range(2):
            prefix = f"layer{stage}.{b}"
            in_c = channels
            s = stride if b == 0 else 1
            # Early-stage 3x3 kernels and all downsample 1x1 kernels get
            # light-tailed (uniform) weights: the classic W4A8 candidates.
            tail = "uniform" if (stage == 1 or (b == 0 and s == 2)) else "gaussian"
            specs.append(LayerSpec(
                name=f"{prefix}.conv1", module_type="Conv2d",
                weight_shape=(out_c, in_c, 3, 3),
                in_shape=(in_c, spatial, spatial),
                out_shape=(out_c, spatial // s, spatial // s),
                weight_std=0.048, out_sigma=float(sigma * 1.05), act_fn="relu",
                weight_tail=tail,
                spike_channels=(3 if stage == 4 else (2 if stage == 3 else 0)),
                spike_ratio=(12.5 if stage == 4 else 12.0),
            ))
            specs.append(LayerSpec(
                name=f"{prefix}.conv2", module_type="Conv2d",
                weight_shape=(out_c, out_c, 3, 3),
                in_shape=(out_c, spatial // s, spatial // s),
                out_shape=(out_c, spatial // s, spatial // s),
                weight_std=0.045, out_sigma=float(sigma * 0.95), act_fn="none",
                weight_tail=("heavy" if (stage, b) in ((3, 1), (4, 1)) else "gaussian"),
                weight_spike_prob=(0.25 if (stage, b) in ((3, 1), (4, 1)) else 0.0),
                weight_spike_gain=4.0,
            ))
            if b == 0 and s == 2:
                specs.append(LayerSpec(
                    name=f"{prefix}.downsample.0", module_type="Conv2d",
                    weight_shape=(out_c, in_c, 1, 1),
                    in_shape=(in_c, spatial, spatial),
                    out_shape=(out_c, spatial // s, spatial // s),
                    weight_std=0.055, out_sigma=float(sigma), act_fn="none",
                    weight_tail="uniform",
                ))
            if b == 0:
                spatial = spatial // s
            channels = out_c
        sigma = float(np.clip(sigma * 1.18, 0.8, 2.0))
    specs.append(LayerSpec(
        name="fc", module_type="Linear", weight_shape=(1000, 512),
        in_shape=(512,), out_shape=(1000,),
        weight_std=0.026, out_sigma=1.0, act_fn="none", channel_axis=1,
    ))
    return specs


# ---------------------------------------------------------------------------
# ViT-Tiny (patch 16, dim 192, depth 12, 3 heads, timm-style naming)
# ---------------------------------------------------------------------------

def vit_tiny_specs() -> List[LayerSpec]:
    specs: List[LayerSpec] = []
    dim, depth, tokens = 192, 12, 196
    specs.append(LayerSpec(
        name="patch_embed.proj", module_type="Conv2d", weight_shape=(192, 3, 16, 16),
        in_shape=(3, 224, 224), out_shape=(192, 14, 14),
        weight_std=0.045, out_sigma=1.0, act_fn="none",
    ))
    stream_sigma = 1.0
    for i in range(depth):
        prefix = f"blocks.{i}"
        # Residual-stream outlier channels: ONE channel sustains a large
        # ratio from block 5 onward, which stretches the per-tensor INT8 step
        # enough to drop activation SQNR below 22 dB, exactly the SmoothQuant
        # regime; milder wide outliers appear on attention projections.
        smooth = i in (5, 8, 11)
        hot_smooth = 1 if smooth else 0
        ratio_smooth = float(40.0 + 0.8 * i)
        hot_wide = 0 if i < 4 else (4 if i < 8 else 6)
        ratio_wide = float(np.clip(5.0 + 0.4 * i, 5.0, 9.5))
        # Moderate emergence outliers on the attention output projection and
        # the MLP down-projection: one sustained hot channel at a depth-
        # growing ratio (Omega 24-65x, kurtosis > 20), the realistic mid-
        # magnitude regime of the documented ViT outlier emergence, between
        # the healthy early blocks and the extreme qkv residual channels.
        proj_emergence = i in (7, 10)
        fc2_emergence = i in (11,)
        proj_emergence_ratio = {7: 11.5, 10: 12.5}
        specs.append(LayerSpec(
            name=f"{prefix}.norm1", module_type="LayerNorm", weight_shape=(dim,),
            in_shape=(tokens, dim), out_shape=(tokens, dim),
            weight_tail="gamma", weight_std=0.08, out_sigma=1.0, act_fn="layernorm",
        ))
        specs.append(LayerSpec(
            name=f"{prefix}.attn.qkv", module_type="Linear", weight_shape=(3 * dim, dim),
            in_shape=(tokens, dim), out_shape=(tokens, 3 * dim),
            weight_std=0.036, out_sigma=1.1, act_fn="none",
            channel_axis=2,
            spike_channels=hot_smooth, spike_ratio=ratio_smooth, spike_mode="sustained",
            spike_cover=(0.5 if hot_smooth else 1.0),
        ))
        specs.append(LayerSpec(
            name=f"{prefix}.attn.proj", module_type="Linear", weight_shape=(dim, dim),
            in_shape=(tokens, dim), out_shape=(tokens, dim),
            weight_std=0.043, out_sigma=float(stream_sigma * 1.05), act_fn="none",
            channel_axis=2,
            spike_channels=(1 if proj_emergence else hot_wide),
            spike_ratio=(proj_emergence_ratio[i] if proj_emergence else ratio_wide * 0.8),
            spike_mode=("sustained" if proj_emergence else "burst"),
            spike_cover=(0.5 if proj_emergence else 1.0),
        ))
        specs.append(LayerSpec(
            name=f"{prefix}.norm2", module_type="LayerNorm", weight_shape=(dim,),
            in_shape=(tokens, dim), out_shape=(tokens, dim),
            weight_tail="gamma", weight_std=0.08, out_sigma=1.0, act_fn="layernorm",
        ))
        specs.append(LayerSpec(
            name=f"{prefix}.mlp.fc1", module_type="Linear", weight_shape=(4 * dim, dim),
            in_shape=(tokens, dim), out_shape=(tokens, 4 * dim),
            weight_std=0.035, out_sigma=1.3, act_fn="gelu",
            channel_axis=2,
            spike_channels=(2 if i in (6, 9) else 0),
            spike_ratio=float(16.0 + 0.4 * i), spike_mode="sustained",
        ))
        specs.append(LayerSpec(
            name=f"{prefix}.mlp.fc2", module_type="Linear", weight_shape=(dim, 4 * dim),
            in_shape=(tokens, 4 * dim), out_shape=(tokens, dim),
            weight_std=0.031, out_sigma=float(stream_sigma * 1.12), act_fn="none",
            channel_axis=2,
            spike_channels=(1 if fc2_emergence else hot_wide),
            spike_ratio=(14.0 if fc2_emergence else ratio_wide * 0.7),
            spike_mode=("sustained" if fc2_emergence else "burst"),
            spike_cover=(0.5 if fc2_emergence else 1.0),
        ))
        stream_sigma = float(np.clip(stream_sigma * 1.06, 1.0, 2.6))
    specs.append(LayerSpec(
        name="norm", module_type="LayerNorm", weight_shape=(dim,),
        in_shape=(tokens, dim), out_shape=(tokens, dim),
        weight_tail="gamma", weight_std=0.08, out_sigma=1.0, act_fn="layernorm",
    ))
    specs.append(LayerSpec(
        name="head", module_type="Linear", weight_shape=(1000, dim),
        in_shape=(dim,), out_shape=(1000,),
        weight_std=0.025, out_sigma=1.0, act_fn="none", channel_axis=1,
        spike_channels=2, spike_ratio=8.0,
    ))
    return specs


# ---------------------------------------------------------------------------
# Emit the TypeScript data module
# ---------------------------------------------------------------------------

MODELS = [
    {
        "id": "mobilenetv3-small",
        "label": "MobileNetV3-Small",
        "description": "1.9M-param efficient CNN, 11 inverted-residual blocks with SE and h-swish. The classic TinyML deployment candidate.",
        "builder": lambda: build_profile(
            model_name="MobileNetV3-Small",
            input_shape=(1, 3, 224, 224),
            specs=mobilenet_v3_small_specs(),
            seed=101,
            default_target="stm32h7-1mb",
            timestamp="2026-10-19T08:00:00Z",
        ),
    },
    {
        "id": "resnet-18",
        "label": "ResNet-18",
        "description": "11.7M-param residual workhorse. INT8 overflows every MCU flash budget here, a perfect stress test for the Pareto solver.",
        "builder": lambda: build_profile(
            model_name="ResNet-18",
            input_shape=(1, 3, 224, 224),
            specs=resnet18_specs(),
            seed=202,
            default_target="esp32s3-8mb",
            timestamp="2026-10-19T08:00:00Z",
        ),
    },
    {
        "id": "vit-tiny",
        "label": "ViT-Tiny",
        "description": "5.7M-param vision transformer (dim 192, depth 12). Watch the residual-stream outlier channels light up the radar in later blocks.",
        "builder": lambda: build_profile(
            model_name="ViT-Tiny",
            input_shape=(1, 3, 224, 224),
            specs=vit_tiny_specs(),
            seed=303,
            default_target="rpi-zero2w-64mb",
            timestamp="2026-10-19T08:00:00Z",
            extra_params=196 * 192,  # positional embeddings
        ),
    },
]


def main() -> None:
    out_path = ROOT / "src" / "data" / "preloaded-profiles.ts"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for model in MODELS:
        profile = model["builder"]()
        payload = profile.to_json()
        flagged = [l.name for l in profile.layers if l.is_outlier_sensitive]
        flash_int8 = sum(l.metrics_by_precision["INT8"].flash_bytes for l in profile.layers)
        flash_int4 = sum(l.metrics_by_precision["INT4"].flash_bytes for l in profile.layers)
        recs: dict = {}
        for l in profile.layers:
            recs[l.recommendation_note.split(" (")[0].split(" +")[0][:28]] = recs.get(
                l.recommendation_note.split(" (")[0].split(" +")[0][:28], 0
            ) + 1
        print(
            f"{model['label']}: {len(profile.layers)} layers, "
            f"{profile.total_params:,} params, {profile.total_flops/1e6:.1f} MFLOPs\n"
            f"  flagged={len(flagged)} {flagged[:8]}\n"
            f"  flash INT8={flash_int8/1024:.0f} KB, INT4={flash_int4/1024:.0f} KB\n"
            f"  recs={recs}"
        )
        entries.append(
            {
                "id": model["id"],
                "label": model["label"],
                "description": model["description"],
                "profile": payload,
            }
        )

    compact = json.dumps(entries, separators=(",", ":"))
    header = (
        "// AUTO-GENERATED by scripts/generate_preloaded_profiles.py.\n"
        "// Every number below is computed by the real bitlens math (bitlens.quant_math)\n"
        "// from synthesized-but-faithful model reconstructions. Regenerate with:\n"
        "//   python3 scripts/generate_preloaded_profiles.py\n"
        "\n"
        "import type { BitLensProfile } from \"@/types/bitlens-schema\";\n"
        "\n"
        "/** A benchmark model bundled with the studio for instant exploration. */\n"
        "export interface PreloadedModel {\n"
        "  id: string;\n"
        "  label: string;\n"
        "  description: string;\n"
        "  profile: BitLensProfile;\n"
        "}\n"
        "\n"
        "/** Precomputed profiles rendered with the same math as the Python CLI. */\n"
        "export const PRELOADED_MODELS: PreloadedModel[] = "
    )
    out_path.write_text(header + compact + ";\n", encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(f"wrote {out_path} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
