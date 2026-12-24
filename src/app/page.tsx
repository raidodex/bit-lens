"use client";

/**
 * BitLens Studio main workspace.
 *
 * Zero-backend, fully client-side: the preloaded benchmark profiles (or any
 * dropped .bitlens.json) are recomputed live through the budget calculator,
 * Pareto solver and config generators as the user toggles per-layer
 * precision. Layout: sticky telemetry HUD, flamegraph, deep inspector +
 * outlier radar, mixed-precision sandbox table.
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import { PRELOADED_MODELS } from "@/data/preloaded-profiles";
import { DEFAULT_TARGET_ID, getTarget } from "@/data/hardware-targets";
import {
  computeBudget,
  fmtBytes,
  fmtCompact,
  fmtDb,
  type PrecisionMap,
} from "@/lib/budget-calculator";
import { autoFitToHardware, type SolverResult } from "@/lib/pareto-optimizer";
import type { BitLensProfile, PrecisionMode } from "@/types/bitlens-schema";

import { ConfigExporterModal } from "@/components/ConfigExporterModal";
import { HeaderBudgetBar } from "@/components/HeaderBudgetBar";
import { LayerFlamegraphCanvas } from "@/components/LayerFlamegraphCanvas";
import { LayerPrecisionTable } from "@/components/LayerPrecisionTable";
import { OutlierRadarPanel } from "@/components/OutlierRadarPanel";
import { ProfileDropzone } from "@/components/ProfileDropzone";
import { TensorHistogramCanvas } from "@/components/TensorHistogramCanvas";

function recommendedMap(profile: BitLensProfile): PrecisionMap {
  const map: PrecisionMap = {};
  for (const layer of profile.layers) map[layer.index] = layer.recommendedPrecision;
  return map;
}

export default function BitLensStudioPage() {
  const [modelId, setModelId] = useState(PRELOADED_MODELS[0].id);
  const [profile, setProfile] = useState<BitLensProfile>(PRELOADED_MODELS[0].profile);
  const [profileName, setProfileName] = useState(PRELOADED_MODELS[0].label);
  const [targetId, setTargetId] = useState(PRELOADED_MODELS[0].profile.defaultHardwareTarget || DEFAULT_TARGET_ID);
  const [precisionMap, setPrecisionMap] = useState<PrecisionMap>(() =>
    recommendedMap(PRELOADED_MODELS[0].profile),
  );
  const [selectedLayerIndex, setSelectedLayerIndex] = useState(0);
  const [exporterOpen, setExporterOpen] = useState(false);
  const [toast, setToast] = useState<{ kind: "info" | "error"; text: string } | null>(null);
  const [solverSummary, setSolverSummary] = useState<string | null>(null);

  const target = useMemo(() => getTarget(targetId), [targetId]);
  const budget = useMemo(() => computeBudget(profile, precisionMap, target), [profile, precisionMap, target]);
  const selectedLayer = useMemo(
    () => profile.layers.find((l) => l.index === selectedLayerIndex) ?? profile.layers[0],
    [profile, selectedLayerIndex],
  );
  const selectedMode = precisionMap[selectedLayer?.index ?? 0] ?? "INT8";

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 4200);
    return () => window.clearTimeout(t);
  }, [toast]);

  const loadModel = useCallback((id: string) => {
    const model = PRELOADED_MODELS.find((m) => m.id === id);
    if (!model) return;
    setModelId(model.id);
    setProfile(model.profile);
    setProfileName(model.label);
    setTargetId(model.profile.defaultHardwareTarget || DEFAULT_TARGET_ID);
    setPrecisionMap(recommendedMap(model.profile));
    setSelectedLayerIndex(0);
    setSolverSummary(null);
  }, []);

  const handleLoadProfile = useCallback((loaded: BitLensProfile, fileName: string) => {
    setModelId("__custom");
    setProfile(loaded);
    setProfileName(fileName);
    setTargetId(loaded.defaultHardwareTarget || DEFAULT_TARGET_ID);
    setPrecisionMap(recommendedMap(loaded));
    setSelectedLayerIndex(0);
    setSolverSummary(null);
    setToast({ kind: "info", text: `Loaded ${fileName}: ${loaded.layers.length} layers, ${fmtCompact(loaded.totalParams)} params.` });
  }, []);

  const setLayerPrecision = useCallback((layerIndex: number, mode: PrecisionMode) => {
    setPrecisionMap((prev) => ({ ...prev, [layerIndex]: mode }));
  }, []);

  const handleAutoFit = useCallback(() => {
    const result: SolverResult = autoFitToHardware(profile, target);
    setPrecisionMap(result.precisionMap);
    const downgrades = result.moves.filter((m) => m.reason === "downgrade").length;
    const upgrades = result.moves.filter((m) => m.reason === "upgrade").length;
    setSolverSummary(
      `Auto-fit: ${downgrades} downgrades, ${upgrades} upgrades -> flash ${fmtBytes(
        result.finalFlashBytes,
      )} / ${fmtBytes(target.maxFlashBytes)}, peak SRAM ${fmtBytes(result.finalPeakSramBytes)}, network ${fmtDb(
        result.finalNetworkSqnrDb,
      )}${result.converged ? "" : " (budget unreachable at INT4, consider a smaller input resolution)"}`,
    );
    setToast({
      kind: "info",
      text: `Pareto solver finished after ${result.iterations} steps (${downgrades} down, ${upgrades} up).`,
    });
  }, [profile, target]);

  const handleReset = useCallback((mode: PrecisionMode) => {
    const map: PrecisionMap = {};
    for (const layer of profile.layers) map[layer.index] = mode;
    setPrecisionMap(map);
    setSolverSummary(null);
  }, [profile]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-200">
      <HeaderBudgetBar
        profile={profile}
        precisionMap={precisionMap}
        target={target}
        targetId={targetId}
        onTargetChange={setTargetId}
        onAutoFit={handleAutoFit}
        onReset={handleReset}
        onExport={() => setExporterOpen(true)}
      >
        <ProfileDropzone
          activeModelId={modelId}
          profileName={profileName}
          onSelectModel={loadModel}
          onLoadProfile={handleLoadProfile}
          onError={(message) => setToast({ kind: "error", text: message })}
        />
      </HeaderBudgetBar>

      <main className="mx-auto flex max-w-[1500px] flex-col gap-3 px-4 py-3">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[10px] text-slate-400">
          <span>
            {profile.layers.length} layers / {fmtCompact(profile.totalParams)} params /{" "}
            {fmtCompact(profile.totalFlops)} FLOPs / input [{profile.inputShape.join(", ")}]
          </span>
          <span>
            modes: FP32 {budget.modeCounts.FP32} / FP16 {budget.modeCounts.FP16} / INT8{" "}
            {budget.modeCounts.INT8} / INT4 {budget.modeCounts.INT4}
          </span>
          {solverSummary && <span className="text-cyan-400">{solverSummary}</span>}
        </div>

        <LayerFlamegraphCanvas
          profile={profile}
          precisionMap={precisionMap}
          target={target}
          selectedLayerIndex={selectedLayerIndex}
          onSelectLayer={setSelectedLayerIndex}
        />

        <div className="grid min-w-0 grid-cols-1 gap-3 xl:grid-cols-[minmax(0,1fr)_320px]">
          <TensorHistogramCanvas layer={selectedLayer} mode={selectedMode} />
          <OutlierRadarPanel
            profile={profile}
            onPinPrecision={setLayerPrecision}
            selectedLayerIndex={selectedLayerIndex}
            onSelectLayer={setSelectedLayerIndex}
          />
        </div>

        <LayerPrecisionTable
          profile={profile}
          precisionMap={precisionMap}
          onTogglePrecision={setLayerPrecision}
          selectedLayerIndex={selectedLayerIndex}
          onSelectLayer={setSelectedLayerIndex}
        />

        <footer className="flex flex-wrap items-center justify-between gap-2 py-4 font-mono text-[10px] text-slate-600">
          <span>
            BitLens Studio 1.0.0 / schema 1.0.0 / profile exported{" "}
            {profile.timestamp || "unknown"}
          </span>
          <span>
            budgets recomputed client-side from tensor statistics, no backend
          </span>
        </footer>
      </main>

      <ConfigExporterModal
        open={exporterOpen}
        onClose={() => setExporterOpen(false)}
        profile={profile}
        precisionMap={precisionMap}
        target={target}
      />

      {toast && (
        <div
          className={`fixed bottom-4 left-1/2 z-50 -translate-x-1/2 rounded-md border px-4 py-2 font-mono text-[11px] shadow-xl ${
            toast.kind === "error"
              ? "border-rose-800 bg-rose-950/95 text-rose-200"
              : "border-cyan-800 bg-slate-900/95 text-cyan-200"
          }`}
          role="status"
        >
          {toast.text}
        </div>
      )}
    </div>
  );
}
