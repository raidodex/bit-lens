"use client";

/**
 * BitLens Studio — Optical Quantization & Silicon Memory Workbench.
 *
 * Zero-backend Next.js experience by Raido Dex: pairs an interactive
 * quantization waveform hero with the full live profiler workbench
 * (Flamegraph, 128-bin Tensor Histograms, Outlier Radar, Virtualized
 * Precision Sandbox, Pareto Auto-Fit solver, and Runtime Config Exporter).
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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

import { StudioNav } from "@/components/StudioNav";
import { BitLensHero } from "@/components/BitLensHero";
import { ConfigExporterModal } from "@/components/ConfigExporterModal";
import { HeaderBudgetBar } from "@/components/HeaderBudgetBar";
import { LayerFlamegraphCanvas } from "@/components/LayerFlamegraphCanvas";
import { LayerPrecisionTable } from "@/components/LayerPrecisionTable";
import { OutlierRadarPanel } from "@/components/OutlierRadarPanel";
import { ProfileDropzone } from "@/components/ProfileDropzone";
import { TensorHistogramCanvas } from "@/components/TensorHistogramCanvas";
import { PipelineAndTargets } from "@/components/PipelineAndTargets";
import { StudioFooter } from "@/components/StudioFooter";

function recommendedMap(profile: BitLensProfile): PrecisionMap {
  const map: PrecisionMap = {};
  for (const layer of profile.layers) map[layer.index] = layer.recommendedPrecision;
  return map;
}

export default function BitLensStudioPage() {
  const [modelId, setModelId] = useState(PRELOADED_MODELS[0].id);
  const [profile, setProfile] = useState<BitLensProfile>(PRELOADED_MODELS[0].profile);
  const [profileName, setProfileName] = useState(PRELOADED_MODELS[0].label);
  const [targetId, setTargetId] = useState(
    PRELOADED_MODELS[0].profile.defaultHardwareTarget || DEFAULT_TARGET_ID,
  );
  const [precisionMap, setPrecisionMap] = useState<PrecisionMap>(() =>
    recommendedMap(PRELOADED_MODELS[0].profile),
  );
  const [selectedLayerIndex, setSelectedLayerIndex] = useState(0);
  const [exporterOpen, setExporterOpen] = useState(false);
  const [toast, setToast] = useState<{ kind: "info" | "error"; text: string } | null>(null);
  const [solverSummary, setSolverSummary] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const target = useMemo(() => getTarget(targetId), [targetId]);
  const budget = useMemo(
    () => computeBudget(profile, precisionMap, target),
    [profile, precisionMap, target],
  );
  const selectedLayer = useMemo(
    () => profile.layers.find((l) => l.index === selectedLayerIndex) ?? profile.layers[0],
    [profile, selectedLayerIndex],
  );
  const selectedMode = precisionMap[selectedLayer?.index ?? 0] ?? "W8A8";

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
    setToast({
      kind: "info",
      text: `Loaded ${fileName}: ${loaded.layers.length} layers, ${fmtCompact(loaded.totalParams)} params.`,
    });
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
      )} / ${fmtBytes(target.maxFlashBytes)}, peak SRAM ${fmtBytes(
        result.finalPeakSramBytes,
      )}, network ${fmtDb(result.finalNetworkSqnrDb)}${
        result.converged ? "" : " (budget unreachable at W4A4, consider smaller input)"
      }`,
    );
    setToast({
      kind: "info",
      text: `Pareto solver finished after ${result.iterations} steps (${downgrades} down, ${upgrades} up).`,
    });
  }, [profile, target]);

  const handleReset = useCallback(
    (mode: PrecisionMode) => {
      const map: PrecisionMap = {};
      for (const layer of profile.layers) map[layer.index] = mode;
      setPrecisionMap(map);
      setSolverSummary(null);
    },
    [profile],
  );

  return (
    <div className="bitlens-grid-bg min-h-screen bg-[#05070e] text-[#f2f5fc]">
      <a
        href="#studio"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[60] focus:rounded-md focus:bg-[#3fd8f0] focus:px-3 focus:py-2 focus:font-mono focus:text-xs focus:font-bold focus:text-[#04101a]"
      >
        Skip to live workbench
      </a>

      <StudioNav />

      <main>
        <BitLensHero
          activeModelId={modelId}
          profile={profile}
          target={target}
          onSelectModel={loadModel}
          onTriggerLoadFile={() => fileInputRef.current?.click()}
        />

        {/* LIVE INTERACTIVE WORKBENCH */}
        <section id="studio" className="mx-auto max-w-[1520px] scroll-mt-16 px-4 pt-12 pb-6 sm:px-6">
          <div className="flex flex-wrap items-end justify-between gap-4 pb-5">
            <div>
              <h2 className="font-display text-2xl font-bold tracking-tight text-[#f2f5fc] sm:text-3xl">
                Interactive Quantization Workbench
              </h2>
              <p className="mt-1 text-sm text-[#9fb0ce]">
                Drag a <code className="font-mono text-xs text-[#3fd8f0]">.bitlens.json</code>{" "}
                anywhere on this window or toggle any layer precision below in real time.
              </p>
            </div>
            <div className="font-mono text-[11px] text-[#8ea0c2]">
              schema {profile.schemaVersion} · client-side recalculation
            </div>
          </div>

          <div className="flex flex-col gap-3.5">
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
                fileInputRef={fileInputRef}
              />
            </HeaderBudgetBar>

            <div className="flex flex-wrap items-center gap-x-5 gap-y-1 px-1 font-mono text-[10.5px] text-[#8ea0c2]">
              <span>
                {profile.layers.length} layers / {fmtCompact(profile.totalParams)} params /{" "}
                {fmtCompact(profile.totalFlops)} FLOPs / input [{profile.inputShape.join(", ")}]
              </span>
              <span>
                modes: FP32 {budget.modeCounts.FP32} / FP16 {budget.modeCounts.FP16} / W8A8{" "}
                {budget.modeCounts.W8A8} / W4A8 {budget.modeCounts.W4A8} / W4A4{" "}
                {budget.modeCounts.W4A4}
              </span>
              {solverSummary && <span className="text-[#3fd8f0]">{solverSummary}</span>}
            </div>

            <LayerFlamegraphCanvas
              profile={profile}
              precisionMap={precisionMap}
              target={target}
              selectedLayerIndex={selectedLayerIndex}
              onSelectLayer={setSelectedLayerIndex}
            />

            <div className="grid min-w-0 grid-cols-1 gap-3.5 xl:grid-cols-[minmax(0,1fr)_340px]">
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
          </div>
        </section>

        <PipelineAndTargets
          profile={profile}
          precisionMap={precisionMap}
          activeTargetId={targetId}
          onSelectTarget={setTargetId}
        />
      </main>

      <StudioFooter />

      <ConfigExporterModal
        open={exporterOpen}
        onClose={() => setExporterOpen(false)}
        profile={profile}
        precisionMap={precisionMap}
        target={target}
      />

      {toast && (
        <div
          className={`fixed bottom-5 right-5 z-50 rounded-lg border px-4 py-2.5 font-mono text-xs shadow-2xl backdrop-blur-md ${
            toast.kind === "error"
              ? "border-[#fb7185]/60 bg-[#280e16]/95 text-[#fecdd3]"
              : "border-[#3fd8f0]/60 bg-[#0b1326]/95 text-[#cdf6fd]"
          }`}
          role="status"
        >
          {toast.text}
        </div>
      )}
    </div>
  );
}
