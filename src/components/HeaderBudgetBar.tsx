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
        <span className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          {icon}
          {label}
        </span>
        <span
          className={`font-mono text-[10px] tabular-nums ${
            danger ? "text-rose-400" : "text-slate-400"
          }`}
        >
          {fmtPct(usedBytes / maxBytes)}
        </span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full rounded-full transition-[width] duration-500 ease-out ${
            danger
              ? "animate-pulse bg-rose-500"
              : ratio > 0.92
                ? "bg-amber-400"
                : "bg-emerald-500"
          }`}
          style={{ width: `${ratio * 100}%` }}
        />
      </div>
      <div className="pt-1 font-mono text-[11px] tabular-nums">
        <span className={danger ? "text-rose-300" : "text-slate-200"}>
          {fmtBytes(usedBytes)}
        </span>
        <span className="text-slate-500"> / {fmtBytes(maxBytes)}</span>
      </div>
      <div
        className="truncate font-mono text-[10px] text-slate-500"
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
    band === "excellent" ? "text-emerald-400" : band === "good" ? "text-amber-400" : "text-rose-400";

  return (
    <header className="sticky top-0 z-40 border-b border-slate-800 bg-slate-950/95 backdrop-blur">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-2.5">
        <div className="flex items-center gap-2.5">
          <div className="flex size-8 items-center justify-center rounded-lg border border-cyan-800 bg-cyan-950">
            <Waves className="size-4 text-cyan-400" aria-hidden />
          </div>
          <div className="leading-tight">
            <div className="text-[13px] font-bold tracking-wide text-slate-100">
              BitLens <span className="text-cyan-400">Studio</span>
            </div>
            <div className="text-[10px] text-slate-500">
              Quantization profiler for MCU + edge
            </div>
          </div>
        </div>

        {children}

        <label className="relative flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 transition-colors hover:border-cyan-600">
          <Cpu className="size-3.5 text-slate-400" aria-hidden />
          <span className="text-slate-400">Target</span>
          <span className="max-w-52 truncate font-mono text-cyan-300">{target.id}</span>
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

        <div className="flex flex-1 flex-wrap items-center gap-x-5 gap-y-2">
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
          <div className="min-w-32">
            <div className="pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              Network SQNR
            </div>
            <div className={`font-mono text-lg leading-none tabular-nums ${bandClass}`}>
              {fmtDb(budget.networkSqnrDb)}
            </div>
            <div className={`pt-1 text-[10px] ${bandClass}`}>{bandLabel}</div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onAutoFit}
            className="flex items-center gap-1.5 rounded-md bg-cyan-600 px-3 py-1.5 text-[11px] font-semibold text-slate-950 transition-colors hover:bg-cyan-500"
          >
            <Wand2 className="size-3.5" aria-hidden />
            Auto-Fit to Hardware
          </button>
          <div className="relative">
            <button
              type="button"
              onClick={() => setResetOpen((v) => !v)}
              className="flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-[11px] font-medium text-slate-300 transition-colors hover:border-slate-500"
            >
              <RotateCcw className="size-3.5" aria-hidden />
              Reset
            </button>
            {resetOpen && (
              <div
                className="absolute right-0 top-9 z-50 w-36 overflow-hidden rounded-md border border-slate-700 bg-slate-900 shadow-xl"
                onMouseLeave={() => setResetOpen(false)}
              >
                <button
                  type="button"
                  className="block w-full px-3 py-2 text-left font-mono text-[11px] text-slate-300 hover:bg-slate-800"
                  onClick={() => {
                    onReset("INT8");
                    setResetOpen(false);
                  }}
                >
                  All layers INT8
                </button>
                <button
                  type="button"
                  className="block w-full px-3 py-2 text-left font-mono text-[11px] text-slate-300 hover:bg-slate-800"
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
            className="flex items-center gap-1.5 rounded-md border border-emerald-700 bg-emerald-950 px-3 py-1.5 text-[11px] font-semibold text-emerald-300 transition-colors hover:border-emerald-500"
          >
            <Download className="size-3.5" aria-hidden />
            Export Quant Config
          </button>
        </div>
      </div>
    </header>
  );
}
