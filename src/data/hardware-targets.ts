/**
 * Hardware target presets, mirroring `python/bitlens/hardware_targets.py`
 * exactly (ids, budgets and supported precision lists must stay in sync).
 */

import type { HardwareTargetSpec, PrecisionMode } from "@/types/bitlens-schema";

export const HARDWARE_TARGETS: HardwareTargetSpec[] = [
  {
    id: "stm32f4-512k",
    name: "STM32F4 / Cortex-M4 (512 KB Flash / 128 KB SRAM)",
    maxFlashBytes: 512 * 1024,
    maxSramBytes: 128 * 1024,
    supportedPrecisions: ["FP32", "W8A8", "W4A8", "W4A4"],
  },
  {
    id: "stm32h7-1mb",
    name: "STM32H7 / Cortex-M7 (2 MB Flash / 1 MB SRAM)",
    maxFlashBytes: 2 * 1024 * 1024,
    maxSramBytes: 1 * 1024 * 1024,
    supportedPrecisions: ["FP32", "FP16", "W8A8", "W4A8", "W4A4"],
  },
  {
    id: "esp32s3-8mb",
    name: "ESP32-S3 AI SoC (8 MB Flash / 512 KB SRAM)",
    maxFlashBytes: 8 * 1024 * 1024,
    maxSramBytes: 512 * 1024,
    supportedPrecisions: ["FP32", "FP16", "W8A8", "W4A8", "W4A4"],
  },
  {
    id: "rpi-zero2w-64mb",
    name: "Raspberry Pi Zero 2W (64 MB Budget / 16 MB Arena)",
    maxFlashBytes: 64 * 1024 * 1024,
    maxSramBytes: 16 * 1024 * 1024,
    supportedPrecisions: ["FP32", "FP16", "W8A8", "W4A8", "W4A4"],
  },
  {
    id: "jetson-orin-nano",
    name: "Edge GPU / Jetson Orin Nano (Custom Budget)",
    maxFlashBytes: 256 * 1024 * 1024,
    maxSramBytes: 64 * 1024 * 1024,
    supportedPrecisions: ["FP32", "FP16", "W8A8", "W4A8", "W4A4"],
  },
];

export const DEFAULT_TARGET_ID = "stm32h7-1mb";

export function getTarget(id: string): HardwareTargetSpec {
  return HARDWARE_TARGETS.find((t) => t.id === id) ?? HARDWARE_TARGETS[1];
}

/** Ladder order used by the Pareto solver for downgrades and upgrades. */
export const PRECISION_LADDER: PrecisionMode[] = ["W4A4", "W4A8", "W8A8", "FP16", "FP32"];
