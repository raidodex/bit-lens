"""Predefined MCU and edge hardware budgets for BitLens planning.

The web studio mirrors this exact table in
``src/data/hardware-targets``; keep the ids, budgets and supported
precision lists in sync when editing here.
"""

from __future__ import annotations

from typing import Dict, List

from .schema import HardwareTargetSpec

STM32F4_CORTEX_M4 = HardwareTargetSpec(
    id="stm32f4-512k",
    name="STM32F4 / Cortex-M4 (512 KB Flash / 128 KB SRAM)",
    max_flash_bytes=512 * 1024,
    max_sram_bytes=128 * 1024,
    supported_precisions=["FP32", "W8A8", "W4A8", "W4A4"],
)

STM32H7_CORTEX_M7 = HardwareTargetSpec(
    id="stm32h7-1mb",
    name="STM32H7 / Cortex-M7 (2 MB Flash / 1 MB SRAM)",
    max_flash_bytes=2 * 1024 * 1024,
    max_sram_bytes=1 * 1024 * 1024,
    supported_precisions=["FP32", "FP16", "W8A8", "W4A8", "W4A4"],
)

ESP32S3_AI_SOC = HardwareTargetSpec(
    id="esp32s3-8mb",
    name="ESP32-S3 AI SoC (8 MB Flash / 512 KB SRAM)",
    max_flash_bytes=8 * 1024 * 1024,
    max_sram_bytes=512 * 1024,
    supported_precisions=["FP32", "FP16", "W8A8", "W4A8", "W4A4"],
)

RASPBERRY_PI_ZERO_2W = HardwareTargetSpec(
    id="rpi-zero2w-64mb",
    name="Raspberry Pi Zero 2W (64 MB Budget / 16 MB Arena)",
    max_flash_bytes=64 * 1024 * 1024,
    max_sram_bytes=16 * 1024 * 1024,
    supported_precisions=["FP32", "FP16", "W8A8", "W4A8", "W4A4"],
)

JETSON_ORIN_NANO = HardwareTargetSpec(
    id="jetson-orin-nano",
    name="Edge GPU / Jetson Orin Nano (Custom Budget)",
    max_flash_bytes=256 * 1024 * 1024,
    max_sram_bytes=64 * 1024 * 1024,
    supported_precisions=["FP32", "FP16", "W8A8", "W4A8", "W4A4"],
)

#: All built-in targets keyed by id.
HARDWARE_TARGETS: Dict[str, HardwareTargetSpec] = {
    target.id: target
    for target in (
        STM32F4_CORTEX_M4,
        STM32H7_CORTEX_M7,
        ESP32S3_AI_SOC,
        RASPBERRY_PI_ZERO_2W,
        JETSON_ORIN_NANO,
    )
}

DEFAULT_TARGET_ID = "stm32h7-1mb"


def get_target(target_id: str) -> HardwareTargetSpec:
    """Look up a target by id, falling back to the STM32H7 default."""
    return HARDWARE_TARGETS.get(target_id, HARDWARE_TARGETS[DEFAULT_TARGET_ID])


def all_targets() -> List[HardwareTargetSpec]:
    """Built-in targets in display order."""
    return list(HARDWARE_TARGETS.values())
