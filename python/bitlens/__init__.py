"""BitLens: Chrome DevTools for neural network quantization.

Quick start::

    import torch
    from bitlens import profile

    model = torch.load("model.pt", map_location="cpu")
    doc = profile(model, torch.randn(1, 3, 224, 224), export="model.bitlens.json")

The resulting ``.bitlens.json`` drops straight into the BitLens Studio web
visualizer for interactive mixed-precision exploration.

Public API:

* :func:`profile`: single-pass PyTorch profiler (torch is imported lazily).
* :class:`~bitlens.schema.HardwareTargetSpec` and the presets in
  :mod:`bitlens.hardware_targets`.
* :func:`export_config`: torchao / ONNX Runtime / TFLite Micro config
  generation from a profile.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .hardware_targets import (
    DEFAULT_TARGET_ID,
    HARDWARE_TARGETS,
    HardwareTargetSpec,
    all_targets,
    get_target,
)
from .schema import (
    SCHEMA_VERSION,
    BitLensProfile,
    LayerProfile,
    PrecisionMetrics,
    TensorDistribution,
    profile_to_json_file,
    profile_to_json_string,
)

__version__ = "1.0.0"
__all__ = [
    "profile",
    "export_config",
    "recommended_plan",
    "HardwareTargetSpec",
    "HARDWARE_TARGETS",
    "DEFAULT_TARGET_ID",
    "all_targets",
    "get_target",
    "BitLensProfile",
    "LayerProfile",
    "PrecisionMetrics",
    "TensorDistribution",
    "profile_to_json_file",
    "profile_to_json_string",
    "SCHEMA_VERSION",
    "__version__",
]

if TYPE_CHECKING:  # pragma: no cover
    from .config_export import recommended_plan  # noqa: F401


def __getattr__(name: str) -> Any:
    """Lazy exports so the numpy core imports without torch installed.

    ``profile`` pulls in torch only when actually requested; ``export_config``
    and ``recommended_plan`` stay torch-free but live in their own module to
    keep the top-level import graph tiny.
    """
    if name == "profile":
        from .profiler import profile as _profile

        return _profile
    if name == "export_config":
        from .config_export import export_config as _export_config

        return _export_config
    if name == "recommended_plan":
        from .config_export import recommended_plan as _recommended_plan

        return _recommended_plan
    if name in __all__:
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
