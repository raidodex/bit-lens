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
    <section className="bl-panel flex min-w-0 flex-col rounded-xl overflow-hidden">
      <div className="flex flex-wrap items-center gap-2 border-b border-[#19233c] px-4 py-2.5">
        <h2 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[#b5c4df]">
          Mixed-Precision Sandbox
        </h2>
        <div className="relative ml-2">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3 -translate-y-1/2 text-[#788aa8]" aria-hidden />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="filter layers..."
            className="h-7 w-48 rounded-md border border-[#223052] bg-[#060913] pl-7 pr-2.5 font-mono text-[11px] text-[#f2f5fc] placeholder:text-[#788aa8] focus:border-[#3fd8f0] focus:outline-none"
            aria-label="Filter layers by name or type"
          />
        </div>
        <div className="flex overflow-hidden rounded-lg border border-[#223052] bg-[#060913]">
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
              className={`px-2.5 py-1 font-mono text-[10px] font-medium transition-colors ${
                filter === value
                  ? "bg-[#15203a] text-[#3fd8f0]"
                  : "text-[#8ea0c2] hover:text-[#f2f5fc]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        <span className="ml-auto font-mono text-[10.5px] text-[#8ea0c2]">
          {rows.length} / {profile.layers.length} layers
        </span>
      </div>

      <div className="overflow-x-auto bg-[#060913]">
        <div className="min-w-[740px]">
          <div className="grid grid-cols-[28px_minmax(180px,1.5fr)_90px_70px_64px_56px_80px_76px_76px_196px] items-center border-b border-[#19233c] bg-[#0a0f1d] px-3 font-mono text-[10px] font-semibold uppercase tracking-wide text-[#8ea0c2]">
            {COLUMNS.map((col) => (
              <button
                key={col.key}
                type="button"
                onClick={() => toggleSort(col.key)}
                className={`flex items-center gap-0.5 px-1 py-2 text-left hover:text-[#f2f5fc] ${col.className}`}
              >
                {col.label}
                <span className={`text-[8px] ${sortKey === col.key ? "text-[#3fd8f0]" : "text-[#4c5e82]"}`}>
                  {sortKey === col.key ? (sortAsc ? "▲" : "▼") : "▲"}
                </span>
              </button>
            ))}
            <div className="px-1 py-2 text-center">precision</div>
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
                    className={`grid cursor-pointer grid-cols-[28px_minmax(180px,1.5fr)_90px_70px_64px_56px_80px_76px_76px_196px] items-center border-b border-[#141d33]/70 px-3 font-mono text-[11px] tabular-nums transition-colors ${
                      selected
                        ? "bg-[#0e1b33]"
                        : rowIndex % 2 === 0
                          ? "bg-[#080c17] hover:bg-[#10182d]"
                          : "hover:bg-[#10182d]"
                    }`}
                    style={{ position: "absolute", top: rowIndex * ROW_HEIGHT, height: ROW_HEIGHT, width: "100%" }}
                    onClick={() => onSelectLayer(layer.index)}
                  >
                    <div className="px-1 text-right text-[#788aa8]">{layer.index}</div>
                    <div className="flex min-w-0 items-center gap-1 px-1">
                      {layer.isOutlierSensitive && (
                        <TriangleAlert className="size-3 shrink-0 text-[#fb7185]" aria-hidden />
                      )}
                      <span
                        className={`truncate ${selected ? "text-[#3fd8f0] font-semibold" : "text-[#e4ecfb]"}`}
                        title={layer.name}
                      >
                        {layer.name}
                      </span>
                    </div>
                    <div className="truncate px-1 text-[#8ea0c2]">{layer.moduleType}</div>
                    <div className="px-1 text-right text-[#a7b6d2]">{fmtCompact(layer.paramCount)}</div>
                    <div
                      className={`px-1 text-right ${
                        layer.activationDist.outlierRatio > 20 ? "text-[#fb7185]" : "text-[#a7b6d2]"
                      }`}
                    >
                      {layer.activationDist.outlierRatio.toFixed(1)}
                    </div>
                    <div
                      className={`px-1 text-right ${
                        layer.activationDist.kurtosis > 15 ? "text-[#ff9e2c]" : "text-[#a7b6d2]"
                      }`}
                    >
                      {layer.activationDist.kurtosis.toFixed(1)}
                    </div>
                    <div
                      className={`px-1 text-right font-semibold ${
                        sqnr >= 30 ? "text-[#3ee6a8]" : sqnr >= 18 ? "text-[#ff9e2c]" : "text-[#fb7185]"
                      }`}
                    >
                      {fmtDb(sqnr)}
                    </div>
                    <div className="px-1 text-right text-[#dbe4f7]">{fmtBytes(flash)}</div>
                    <div className="px-1 text-right text-[#dbe4f7]">{fmtBytes(sram)}</div>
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
                                : "border-transparent bg-[#0a0f1c] text-[#788aa8] hover:border-[#2c3d64] hover:text-[#f2f5fc]"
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
