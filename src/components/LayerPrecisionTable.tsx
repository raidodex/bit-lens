"use client";

/**
 * Mixed-Precision Sandbox Table.
 *
 * Searchable, filterable, sortable and windowed (virtualized) table of every
 * layer with live Flash / SRAM / SQNR at the layer's currently selected mode
 * and the interactive 4-way FP32 | FP16 | INT8 | INT4 pill toggle.
 */

import { useMemo, useRef, useState } from "react";
import {
  fmtBytes,
  fmtCompact,
  fmtDb,
  layerFlashBytes,
  layerSramBytes,
  layerSqnrDb,
  PRECISION_CLASSES,
  type PrecisionMap,
} from "@/lib/budget-calculator";
import { PRECISION_MODES, type BitLensProfile, type PrecisionMode } from "@/types/bitlens-schema";

import { Search, TriangleAlert } from "lucide-react";

interface LayerPrecisionTableProps {
  profile: BitLensProfile;
  precisionMap: PrecisionMap;
  onTogglePrecision: (layerIndex: number, mode: PrecisionMode) => void;
  selectedLayerIndex: number;
  onSelectLayer: (index: number) => void;
}

type SortKey = "index" | "name" | "moduleType" | "paramCount" | "outlierRatio" | "kurtosis" | "sqnr" | "flash" | "sram";
type Filter = "all" | "flagged" | "degraded";

const ROW_HEIGHT = 30;
const HEADER_HEIGHT = 26;
const VISIBLE_ROWS = 14;

const COLUMNS: { key: SortKey; label: string; className: string }[] = [
  { key: "index", label: "#", className: "w-10 text-right" },
  { key: "name", label: "layer", className: "min-w-48" },
  { key: "moduleType", label: "type", className: "w-24" },
  { key: "paramCount", label: "params", className: "w-16 text-right" },
  { key: "outlierRatio", label: "Omega", className: "w-16 text-right" },
  { key: "kurtosis", label: "kurt", className: "w-14 text-right" },
  { key: "sqnr", label: "sqnr", className: "w-20 text-right" },
  { key: "flash", label: "flash", className: "w-18 text-right" },
  { key: "sram", label: "sram", className: "w-18 text-right" },
];

export function LayerPrecisionTable({
  profile,
  precisionMap,
  onTogglePrecision,
  selectedLayerIndex,
  onSelectLayer,
}: LayerPrecisionTableProps) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [sortKey, setSortKey] = useState<SortKey>("index");
  const [sortAsc, setSortAsc] = useState(true);
  const [scrollTop, setScrollTop] = useState(0);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const enriched = profile.layers.map((layer) => {
      const mode = precisionMap[layer.index] ?? "INT8";
      return {
        layer,
        mode,
        sqnr: layerSqnrDb(layer, mode),
        flash: layerFlashBytes(layer, mode),
        sram: layerSramBytes(layer, mode),
      };
    });
    const filtered = enriched.filter(({ layer, sqnr }) => {
      if (q && !layer.name.toLowerCase().includes(q) && !layer.moduleType.toLowerCase().includes(q)) {
        return false;
      }
      if (filter === "flagged" && !layer.isOutlierSensitive) return false;
      if (filter === "degraded" && sqnr >= 20) return false;
      return true;
    });
    const dir = sortAsc ? 1 : -1;
    filtered.sort((a, b) => {
      switch (sortKey) {
        case "name":
          return dir * a.layer.name.localeCompare(b.layer.name);
        case "moduleType":
          return dir * a.layer.moduleType.localeCompare(b.layer.moduleType);
        case "outlierRatio":
          return dir * (a.layer.activationDist.outlierRatio - b.layer.activationDist.outlierRatio);
        case "kurtosis":
          return dir * (a.layer.activationDist.kurtosis - b.layer.activationDist.kurtosis);
        case "sqnr":
          return dir * (a.sqnr - b.sqnr);
        case "flash":
          return dir * (a.flash - b.flash);
        case "sram":
          return dir * (a.sram - b.sram);
        case "paramCount":
          return dir * (a.layer.paramCount - b.layer.paramCount);
        default:
          return dir * (a.layer.index - b.layer.index);
      }
    });
    return filtered;
  }, [profile, precisionMap, query, filter, sortKey, sortAsc]);

  const totalHeight = rows.length * ROW_HEIGHT;
  const firstVisible = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - 2);
  const lastVisible = Math.min(rows.length, firstVisible + VISIBLE_ROWS + 4);
  const visible = rows.slice(firstVisible, lastVisible);

  const toggleSort = (key: SortKey) => {
    if (key === sortKey) setSortAsc((v) => !v);
    else {
      setSortKey(key);
      setSortAsc(key === "index" || key === "name" || key === "moduleType");
    }
  };

  const gridRef = useRef<HTMLDivElement>(null);

  return (
    <section className="flex min-w-0 flex-col rounded-lg border border-slate-800 bg-slate-900/60">
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-800 px-3 py-2">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Mixed-Precision Sandbox
        </h2>
        <div className="relative ml-2">
          <Search className="pointer-events-none absolute left-2 top-1/2 size-3 -translate-y-1/2 text-slate-600" aria-hidden />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="filter layers..."
            className="h-6 w-44 rounded border border-slate-700 bg-slate-950 pl-7 pr-2 font-mono text-[11px] text-slate-200 placeholder:text-slate-600 focus:border-cyan-600 focus:outline-none"
            aria-label="Filter layers by name or type"
          />
        </div>
        <div className="flex overflow-hidden rounded border border-slate-700">
          {(
            [
              ["all", "All"],
              ["flagged", "Outlier-flagged"],
              ["degraded", "SQNR < 20 dB"],
            ] as [Filter, string][]
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              onClick={() => setFilter(value)}
              className={`px-2 py-0.5 text-[10px] font-medium transition-colors ${
                filter === value
                  ? "bg-slate-700 text-slate-100"
                  : "bg-slate-900 text-slate-500 hover:text-slate-300"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        <span className="ml-auto font-mono text-[10px] text-slate-600">
          {rows.length} / {profile.layers.length} layers
        </span>
      </div>

      <div className="overflow-x-auto">
        <div className="min-w-[720px]">
          <div className="grid grid-cols-[28px_minmax(180px,1.5fr)_90px_70px_64px_56px_80px_76px_76px_190px] items-center border-b border-slate-800 bg-slate-900 px-2 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
            {COLUMNS.map((col) => (
              <button
                key={col.key}
                type="button"
                onClick={() => toggleSort(col.key)}
                className={`flex items-center gap-0.5 px-1 py-1.5 text-left hover:text-slate-300 ${col.className}`}
              >
                {col.label}
                <span className={`text-[8px] ${sortKey === col.key ? "text-cyan-400" : "text-slate-700"}`}>
                  {sortKey === col.key ? (sortAsc ? "▲" : "▼") : "▲"}
                </span>
              </button>
            ))}
            <div className="px-1 py-1.5 text-center">precision</div>
          </div>

          <div
            ref={gridRef}
            className="relative overflow-y-auto"
            style={{ height: Math.min(rows.length, VISIBLE_ROWS + 2) * ROW_HEIGHT + HEADER_HEIGHT / 2, maxHeight: (VISIBLE_ROWS + 2) * ROW_HEIGHT + 14 }}
            onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
            role="grid"
            aria-label="Layer precision table"
          >
            <div style={{ height: totalHeight, position: "relative" }}>
              {visible.map((row, vIdx) => {
                const rowIndex = firstVisible + vIdx;
                const { layer, mode, sqnr, flash, sram } = row;
                const selected = layer.index === selectedLayerIndex;
                return (
                  <div
                    key={layer.index}
                    role="row"
                    aria-selected={selected}
                    className={`grid cursor-pointer grid-cols-[28px_minmax(180px,1.5fr)_90px_70px_64px_56px_80px_76px_76px_190px] items-center border-b border-slate-800/60 px-2 font-mono text-[11px] tabular-nums transition-colors ${
                      selected
                        ? "bg-cyan-950/50"
                        : rowIndex % 2 === 0
                          ? "bg-slate-900/30 hover:bg-slate-800/60"
                          : "hover:bg-slate-800/60"
                    }`}
                    style={{ position: "absolute", top: rowIndex * ROW_HEIGHT, height: ROW_HEIGHT, width: "100%" }}
                    onClick={() => onSelectLayer(layer.index)}
                  >
                    <div className="px-1 text-right text-slate-500">{layer.index}</div>
                    <div className="flex min-w-0 items-center gap-1 px-1">
                      {layer.isOutlierSensitive && (
                        <TriangleAlert className="size-3 shrink-0 text-rose-400" aria-hidden />
                      )}
                      <span
                        className={`truncate ${selected ? "text-cyan-300" : "text-slate-200"}`}
                        title={layer.name}
                      >
                        {layer.name}
                      </span>
                    </div>
                    <div className="truncate px-1 text-slate-500">{layer.moduleType}</div>
                    <div className="px-1 text-right text-slate-400">{fmtCompact(layer.paramCount)}</div>
                    <div
                      className={`px-1 text-right ${
                        layer.activationDist.outlierRatio > 20 ? "text-rose-400" : "text-slate-400"
                      }`}
                    >
                      {layer.activationDist.outlierRatio.toFixed(1)}
                    </div>
                    <div
                      className={`px-1 text-right ${
                        layer.activationDist.kurtosis > 15 ? "text-amber-400" : "text-slate-400"
                      }`}
                    >
                      {layer.activationDist.kurtosis.toFixed(1)}
                    </div>
                    <div
                      className={`px-1 text-right ${
                        sqnr >= 30 ? "text-emerald-400" : sqnr >= 18 ? "text-amber-400" : "text-rose-400"
                      }`}
                    >
                      {fmtDb(sqnr)}
                    </div>
                    <div className="px-1 text-right text-slate-300">{fmtBytes(flash)}</div>
                    <div className="px-1 text-right text-slate-300">{fmtBytes(sram)}</div>
                    <div className="flex items-center justify-center gap-0.5 px-1">
                      {PRECISION_MODES.map((m) => {
                        const active = mode === m;
                        const classes = PRECISION_CLASSES[m];
                        return (
                          <button
                            key={m}
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onTogglePrecision(layer.index, m);
                            }}
                            aria-pressed={active}
                            title={`Set ${layer.name} to ${m}`}
                            className={`rounded border px-1.5 py-0.5 text-[9.5px] font-semibold transition-all ${
                              active
                                ? classes.pill
                                : "border-transparent bg-slate-900 text-slate-600 hover:border-slate-600 hover:text-slate-300"
                            }`}
                          >
                            {m}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
