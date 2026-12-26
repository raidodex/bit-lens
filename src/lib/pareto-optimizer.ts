/**
 * Greedy sensitivity-aware Pareto mixed-precision solver.
 *
 * "Auto-Fit to Hardware" pipeline (spec section 2D):
 *
 * 1. Start every layer at INT8 (FP16 fallback for targets without INT8).
 * 2. While Flash or Peak SRAM exceed the hardware ceiling, downgrade the
 *    layer with the smallest SQNR loss per KB saved. While Flash is over
 *    budget the KB are Flash bytes; once Flash fits and only Peak SRAM is
 *    still violated they are SRAM bytes of the oversized layer itself,
 *    because Peak SRAM is the maximum over per-layer working sets, not a
 *    sum. Steps walk FP32 -> FP16 -> INT8 -> INT4.
 * 3. When well under budget, upgrade the most sensitive bottleneck layers
 *    (lowest SQNR first) until 92% of the Flash budget is utilized.
 *
 * The result is deterministic: same profile + target always yields the same
 * mixed-precision plan.
 */

import { PRECISION_LADDER } from "@/data/hardware-targets";
import {
  computeBudget,
  layerFlashBytes,
  layerSramBytes,
  layerSqnrDb,
  type PrecisionMap,
} from "@/lib/budget-calculator";
import type { BitLensProfile, HardwareTargetSpec, PrecisionMode } from "@/types/bitlens-schema";

export interface SolverMove {
  index: number;
  name: string;
  from: PrecisionMode;
  to: PrecisionMode;
  reason: "downgrade" | "upgrade";
}

export interface SolverResult {
  precisionMap: PrecisionMap;
  moves: SolverMove[];
  finalFlashBytes: number;
  finalPeakSramBytes: number;
  finalNetworkSqnrDb: number;
  converged: boolean;
  iterations: number;
}

const UPGRADE_UTILIZATION_TARGET = 0.92;
const MAX_ITERATIONS = 4096;

function downgradeOf(mode: PrecisionMode): PrecisionMode | null {
  const i = PRECISION_LADDER.indexOf(mode); // ladder: INT4, INT8, FP16, FP32
  return i > 0 ? PRECISION_LADDER[i - 1] : null;
}

function upgradeOf(mode: PrecisionMode): PrecisionMode | null {
  const i = PRECISION_LADDER.indexOf(mode);
  return i >= 0 && i < PRECISION_LADDER.length - 1 ? PRECISION_LADDER[i + 1] : null;
}

function supports(target: HardwareTargetSpec, mode: PrecisionMode): boolean {
  return target.supportedPrecisions.includes(mode);
}

/**
 * Run the auto-fit solver. Always starts from a uniform INT8 baseline so the
 * result is independent of the user's current toggles.
 */
export function autoFitToHardware(
  profile: BitLensProfile,
  target: HardwareTargetSpec,
): SolverResult {
  const layerByIndex = new Map(profile.layers.map((l) => [l.index, l]));
  const baseline: PrecisionMode = supports(target, "W8A8") ? "W8A8" : "FP16";
  const map: PrecisionMap = {};
  for (const layer of profile.layers) {
    map[layer.index] = supports(target, baseline) ? baseline : "FP32";
  }

  const moves: SolverMove[] = [];
  let budget = computeBudget(profile, map, target);
  let iterations = 0;

  // Phase 1: greedily downgrade by smallest SQNR loss per KB saved while
  // either memory budget is violated.
  while (
    (budget.totalFlashBytes > target.maxFlashBytes ||
      budget.peakSramBytes > target.maxSramBytes) &&
    iterations < MAX_ITERATIONS
  ) {
    iterations += 1;
    const flashOver = budget.totalFlashBytes > target.maxFlashBytes;
    const sramOver = budget.peakSramBytes > target.maxSramBytes;
    let bestIndex = -1;
    let bestRatio = Infinity;
    let bestFrom: PrecisionMode = "W8A8";
    let bestTo: PrecisionMode = "W4A8";

    for (const layer of profile.layers) {
      const current = map[layer.index];
      const next = downgradeOf(current);
      if (next === null || !supports(target, next)) continue;

      const flashDelta = layerFlashBytes(layer, current) - layerFlashBytes(layer, next);
      const sramDelta = layerSramBytes(layer, current) - layerSramBytes(layer, next);
      if (flashDelta <= 0 && sramDelta <= 0) continue;

      const sqnrLoss = layerSqnrDb(layer, current) - layerSqnrDb(layer, next);
      // Prefer steps that actually relieve the violated constraint. Peak
      // SRAM is the maximum over per-layer working sets, not a sum, so an
      // SRAM step only relieves the violation when this layer's own working
      // set sits above the SRAM ceiling.
      const relievesFlash = flashOver && flashDelta > 0;
      const relievesSram =
        sramOver &&
        sramDelta > 0 &&
        layerSramBytes(layer, current) > target.maxSramBytes;
      if (!relievesFlash && !relievesSram) continue;

      // Rank by smallest SQNR loss per KB of Flash saved while Flash is the
      // violated budget; once Flash fits and only Peak SRAM is violated,
      // rank by SQNR loss per KB of SRAM saved instead.
      const savings = flashOver ? Math.max(flashDelta, 1) : Math.max(sramDelta, 1);
      const ratio = sqnrLoss / (savings / 1024);
      if (ratio < bestRatio) {
        bestRatio = ratio;
        bestIndex = layer.index;
        bestFrom = current;
        bestTo = next;
      }
    }

    if (bestIndex < 0) break; // nothing left to downgrade
    const layer = layerByIndex.get(bestIndex);
    if (!layer) break;
    map[bestIndex] = bestTo;
    moves.push({
      index: bestIndex,
      name: layer.name,
      from: bestFrom,
      to: bestTo,
      reason: "downgrade",
    });
    budget = computeBudget(profile, map, target);
  }

  // Phase 2: fill up to 92% of the flash budget by upgrading the most
  // sensitive layers (lowest SQNR first), never breaking either ceiling.
  const flashCeiling = Math.floor(target.maxFlashBytes * UPGRADE_UTILIZATION_TARGET);
  let upgraded = true;
  while (upgraded && iterations < MAX_ITERATIONS) {
    upgraded = false;
    iterations += 1;

    const bySensitivity = [...profile.layers].sort(
      (a, b) => layerSqnrDb(a, map[a.index]) - layerSqnrDb(b, map[b.index]),
    );
    for (const layer of bySensitivity) {
      const current = map[layer.index];
      const next = upgradeOf(current);
      if (next === null || !supports(target, next)) continue;

      const flashDelta = layerFlashBytes(layer, next) - layerFlashBytes(layer, current);
      const sramDelta = layerSramBytes(layer, next) - layerSramBytes(layer, current);
      if (budget.totalFlashBytes + flashDelta > flashCeiling) continue;
      // Peak SRAM is the max across layers, not a sum: an upgrade only
      // breaks the ceiling when the upgraded layer's own working set does.
      if (layerSramBytes(layer, next) > target.maxSramBytes) continue;
      if (flashDelta <= 0 && sramDelta <= 0) continue;

      map[layer.index] = next;
      moves.push({
        index: layer.index,
        name: layer.name,
        from: current,
        to: next,
        reason: "upgrade",
      });
      budget = computeBudget(profile, map, target);
      upgraded = true;
      break; // re-rank by sensitivity after each upgrade
    }
  }

  const converged =
    budget.totalFlashBytes <= target.maxFlashBytes &&
    budget.peakSramBytes <= target.maxSramBytes;

  return {
    precisionMap: map,
    moves,
    finalFlashBytes: budget.totalFlashBytes,
    finalPeakSramBytes: budget.peakSramBytes,
    finalNetworkSqnrDb: budget.networkSqnrDb,
    converged,
    iterations,
  };
}
