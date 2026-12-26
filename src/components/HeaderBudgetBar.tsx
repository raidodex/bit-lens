"use client";

/**
 * Sticky top HUD: model switcher + upload, hardware target selector, live
 * Flash / Peak SRAM / SQNR gauges and the Auto-Fit / Reset / Export actions.
 *
 * The Flash gauge turns emerald while within budget and crimson with a pulse
 * animation while exceeding the selected target's ceiling.
 */

import { useMemo, useState } from "react";
import {
  fmtBytes,
  fmtDb,
  fmtPct,
  sqnrBand,
  computeBudget,
  type PrecisionMap,
  type BudgetSummary,
} from "@/lib/budget-calculator";
import { HARDWARE_TARGETS } from "@/data/hardware-targets";
import type { BitLensProfile, HardwareTargetSpec, PrecisionMode } from "@/types/bitlens-schema";

import { Cpu, Download, MemoryStick, RotateCcw, Wand2, Waves } from "lucide-react";

interface HeaderBudgetBarProps {
  profile: BitLensProfile;
  precisionMap: PrecisionMap;
  target: HardwareTargetSpec;
  targetId: string;
  onTargetChange: (id: string) => void;
  onAutoFit: () => void;
  onReset: (mode: PrecisionMode) => void;
  onExport: () => void;
  children?: React.ReactNode;
}

function Gauge({
  label,
  icon,
  usedBytes,
  maxBytes,
  detail,
  danger,
}: {
  label: string;
  icon: React.ReactNode;
  usedBytes: number;
  maxBytes: number;
  detail: string;
  danger: boolean;
}) {
  const ratio = maxBytes > 0 ? Math.min(usedBytes / maxBytes, 1) : 0;
  return (
    <div className="min-w-44 flex-1">
      <div className="flex items-center justify-between gap-2 pb-1">
        <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[#99aac8]">
          {icon}
          {label}
        </span>
        <span
          className={`font-mono text-[10px] tabular-nums ${
            danger ? "text-[#fb7185]" : "text-[#99aac8]"
          }`}
        >
          {fmtPct(usedBytes / maxBytes)}
        </span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full border border-[#18223a] bg-[#05070e]">
        <div
          className={`h-full rounded-full transition-[width] duration-500 ease-out ${
            danger
              ? "animate-pulse bg-[#fb7185]"
              : ratio > 0.92
                ? "bg-[#ff9e2c]"
                : "bg-[#3ee6a8]"
          }`}
          style={{ width: `${ratio * 100}%` }}
        />
      </div>
      <div className="pt-1 font-mono text-[11px] tabular-nums">
        <span className={danger ? "text-[#fda4af]" : "text-[#f2f5fc]"}>
          {fmtBytes(usedBytes)}
        </span>
        <span className="text-[#788aa8]"> / {fmtBytes(maxBytes)}</span>
      </div>
      <div
        className="truncate font-mono text-[10px] text-[#8ea0c2]"
        title={detail}
      >
        {detail}
      </div>
    </div>
  );
}

export function HeaderBudgetBar({
  profile,
  precisionMap,
  target,
  targetId,
  onTargetChange,
  onAutoFit,
  onReset,
  onExport,
  children,
}: HeaderBudgetBarProps) {
  const [resetOpen, setResetOpen] = useState(false);
  const budget: BudgetSummary = useMemo(
    () => computeBudget(profile, precisionMap, target),
    [profile, precisionMap, target],
  );
  const band = sqnrBand(budget.networkSqnrDb);
  const bandLabel =
    band === "excellent" ? "Excellent" : band === "good" ? "Good" : "High Accuracy Drop Risk";
  const bandClass =
    band === "excellent" ? "text-[#3ee6a8]" : band === "good" ? "text-[#ff9e2c]" : "text-[#fb7185]";

  return (
    <div className="bl-panel z-30 rounded-xl backdrop-blur-md md:sticky md:top-14">
      <div className="flex flex-col gap-2.5 px-4 py-2.5">
        {/* Top control row */}
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="flex items-center gap-2.5 pr-1">
              <div className="flex size-8 items-center justify-center rounded-lg border border-[#3fd8f0]/35 bg-[#081726]">
                <Waves className="size-4 text-[#3fd8f0]" aria-hidden />
              </div>
              <div className="leading-tight">
                <div className="font-display text-[13px] font-bold tracking-wide text-[#f2f5fc]">
                  Workbench <span className="text-[#3fd8f0]">Telemetry</span>
                </div>
                <div className="font-mono text-[10px] text-[#8ea0c2]">
                  Live Flash, SRAM &amp; SQNR
                </div>
              </div>
            </div>

            {children}

            <label className="relative flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#223052] bg-[#070b15] px-2.5 py-1.5 text-[11px] font-medium text-[#dbe4f7] transition-colors hover:border-[#3fd8f0]/60">
              <Cpu className="size-3.5 text-[#8ea0c2]" aria-hidden />
              <span className="text-[#8ea0c2]">Target</span>
              <span className="max-w-52 truncate font-mono text-[#3fd8f0]">{target.id}</span>
              <select
                value={targetId}
                onChange={(e) => onTargetChange(e.target.value)}
                className="absolute inset-0 cursor-pointer appearance-none opacity-0"
                aria-label="Hardware target"
              >
                {HARDWARE_TARGETS.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.name}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onAutoFit}
              className="flex items-center gap-1.5 rounded-lg bg-[#3fd8f0] px-3.5 py-1.5 font-mono text-[11px] font-bold text-[#04101a] transition-colors hover:bg-[#6ae3f6]"
            >
              <Wand2 className="size-3.5" aria-hidden />
              Auto-Fit to Hardware
            </button>
            <div className="relative">
              <button
                type="button"
                onClick={() => setResetOpen((v) => !v)}
                aria-expanded={resetOpen}
                className="flex items-center gap-1.5 rounded-lg border border-[#223052] bg-[#070b15] px-3 py-1.5 font-mono text-[11px] font-medium text-[#dbe4f7] transition-colors hover:border-[#3fd8f0]/60"
              >
                <RotateCcw className="size-3.5" aria-hidden />
                Reset
              </button>
              {resetOpen && (
                <div
                  className="absolute right-0 top-9 z-50 w-40 overflow-hidden rounded-lg border border-[#243252] bg-[#0a0f1d] shadow-2xl"
                  onMouseLeave={() => setResetOpen(false)}
                >
                  <button
                    type="button"
                    className="block w-full px-3 py-2 text-left font-mono text-[11px] text-[#dbe4f7] hover:bg-[#141d35]"
                    onClick={() => {
                      onReset("W8A8");
                      setResetOpen(false);
                    }}
                  >
                    All layers W8A8
                  </button>
                  <button
                    type="button"
                    className="block w-full px-3 py-2 text-left font-mono text-[11px] text-[#dbe4f7] hover:bg-[#141d35]"
                    onClick={() => {
                      onReset("W4A8");
                      setResetOpen(false);
                    }}
                  >
                    All layers W4A8
                  </button>
                  <button
                    type="button"
                    className="block w-full px-3 py-2 text-left font-mono text-[11px] text-[#dbe4f7] hover:bg-[#141d35]"
                    onClick={() => {
                      onReset("FP32");
                      setResetOpen(false);
                    }}
                  >
                    All layers FP32
                  </button>
                </div>
              )}
            </div>
            <button
              type="button"
              onClick={onExport}
              className="flex items-center gap-1.5 rounded-lg border border-[#3ee6a8]/45 bg-[#09211c] px-3 py-1.5 font-mono text-[11px] font-semibold text-[#3ee6a8] transition-colors hover:border-[#3ee6a8]"
            >
              <Download className="size-3.5" aria-hidden />
              Export Quant Config
            </button>
          </div>
        </div>

        {/* Bottom 3-column horizontal telemetry strip */}
        <div className="grid grid-cols-1 gap-x-6 gap-y-2 border-t border-[#151e34] pt-2.5 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_220px]">
          <Gauge
            label="Weight Flash"
            icon={<Download className="size-3" aria-hidden />}
            usedBytes={budget.totalFlashBytes}
            maxBytes={target.maxFlashBytes}
            detail={`${budget.compressionRatio.toFixed(2)}x smaller than FP32`}
            danger={!budget.flashWithinBudget}
          />
          <Gauge
            label="Peak Activation SRAM"
            icon={<MemoryStick className="size-3" aria-hidden />}
            usedBytes={budget.peakSramBytes}
            maxBytes={target.maxSramBytes}
            detail={budget.peakLayerName ? `peak @ ${budget.peakLayerName}` : "-"}
            danger={!budget.sramWithinBudget}
          />
          <div className="flex items-center justify-between rounded-lg border border-[#162038] bg-[#060a14] px-3 py-1.5 md:flex-col md:items-end md:justify-center">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[#99aac8]">
              Network SQNR
            </div>
            <div className="flex items-baseline gap-2 md:flex-col md:items-end md:gap-0.5">
              <div className={`font-mono text-lg leading-none font-bold tabular-nums ${bandClass}`}>
                {fmtDb(budget.networkSqnrDb)}
              </div>
              <div className={`font-mono text-[10px] ${bandClass}`}>{bandLabel}</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
