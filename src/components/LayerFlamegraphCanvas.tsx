"use client";

/**
 * Interactive Layer Memory & Sensitivity Flamegraph.
 *
 * High-DPI (devicePixelRatio scaled) HTML5 canvas with two switchable modes:
 *
 * 1. MEM WATERFALL: one column per layer showing weight Flash bytes (solid
 *    bar) with the working-set SRAM lifetime overlaid as a step line and a
 *    dashed crimson ceiling at the selected MCU's maxSramBytes.
 * 2. SQNR SKYLINE: columns colored by the layer's current combined SQNR
 *    (emerald >= 30 dB, amber 18-30 dB, rose < 18 dB) with a warning glyph
 *    above outlier-flagged layers.
 *
 * Hover shows a floating tooltip; click selects the layer in the deep
 * inspector below.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  fmtBytes,
  fmtDb,
  layerFlashBytes,
  layerSramBytes,
  layerSqnrDb,
  PRECISION_CLASSES,
  type PrecisionMap,
} from "@/lib/budget-calculator";
import type { BitLensProfile, HardwareTargetSpec, LayerProfile } from "@/types/bitlens-schema";

import { Activity, MemoryStick } from "lucide-react";

type FlameMode = "memory" | "sqnr";

interface LayerFlamegraphCanvasProps {
  profile: BitLensProfile;
  precisionMap: PrecisionMap;
  target: HardwareTargetSpec;
  selectedLayerIndex: number;
  onSelectLayer: (index: number) => void;
}

interface HoverInfo {
  x: number;
  y: number;
  layer: LayerProfile;
  mode: PrecisionMap[number];
}

export function LayerFlamegraphCanvas({
  profile,
  precisionMap,
  target,
  selectedLayerIndex,
  onSelectLayer,
}: LayerFlamegraphCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [flameMode, setFlameMode] = useState<FlameMode>("memory");
  const [hover, setHover] = useState<HoverInfo | null>(null);
  const [size, setSize] = useState({ width: 800, height: 200 });

  const layerData = useMemo(
    () =>
      profile.layers.map((layer) => {
        const mode = precisionMap[layer.index] ?? "INT8";
        return {
          layer,
          mode,
          flash: layerFlashBytes(layer, mode),
          sram: layerSramBytes(layer, mode),
          sqnr: layerSqnrDb(layer, mode),
        };
      }),
    [profile, precisionMap],
  );

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver((entries) => {
      const rect = entries[0].contentRect;
      setSize({ width: Math.max(320, rect.width), height: 200 });
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = size.width;
    const h = size.height;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const pad = { l: 56, r: 12, t: 16, b: 24 };
    const plotW = w - pad.l - pad.r;
    const plotH = h - pad.t - pad.b;
    const n = layerData.length;
    const step = plotW / Math.max(n, 1);
    const barW = Math.max(2, Math.min(26, step * 0.62));

    const maxFlash = Math.max(...layerData.map((d) => d.flash), 1);
    const maxSram = Math.max(...layerData.map((d) => d.sram), target.maxSramBytes, 1);

    const yFlash = (v: number) => pad.t + plotH - (v / maxFlash) * plotH;
    const ySram = (v: number) => pad.t + plotH - (v / maxSram) * plotH;
    const xOf = (i: number) => pad.l + step * (i + 0.5);

    // grid lines + axis labels
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let g = 0; g <= 3; g += 1) {
      const ratio = g / 3;
      const y = pad.t + plotH - ratio * plotH;
      ctx.strokeStyle = "rgba(30,41,59,0.9)";
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "#64748b";
      if (flameMode === "memory") {
        // Skip the crowded 0 B label on the exact baseline.
        if (g > 0) ctx.fillText(fmtBytes(maxFlash * ratio).replace(".0 ", " "), pad.l - 6, y);
        else ctx.fillText(fmtBytes(maxFlash * ratio).replace(".0 ", " "), pad.l - 6, y - 7);
      } else {
        const db = 80 - ratio * 62;
        ctx.fillText(`${db.toFixed(0)} dB`, pad.l - 6, y);
      }
    }

    if (flameMode === "memory") {
      // solid flash bars
      layerData.forEach((d, i) => {
        const x = xOf(i) - barW / 2;
        const y = yFlash(d.flash);
        const isSel = d.layer.index === selectedLayerIndex;
        ctx.fillStyle = isSel ? "#22d3ee" : "#334e68";
        ctx.fillRect(x, y, barW, pad.t + plotH - y);
        if (isSel) {
          ctx.strokeStyle = "#67e8f9";
          ctx.strokeRect(x - 0.5, y - 0.5, barW + 1, pad.t + plotH - y + 1);
        }
      });

      // working-set SRAM lifetime overlay (step line)
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      layerData.forEach((d, i) => {
        const x = xOf(i);
        const y = ySram(d.sram);
        if (i === 0) ctx.moveTo(x, y);
        else {
          ctx.lineTo(x - step / 2, y);
          ctx.lineTo(x + step / 2, y);
        }
      });
      ctx.stroke();
      ctx.lineWidth = 1;

      // dashed crimson SRAM ceiling
      const ceilingY = ySram(target.maxSramBytes);
      if (ceilingY >= pad.t - 1 && ceilingY <= pad.t + plotH + 1) {
        ctx.strokeStyle = "rgba(244,63,94,0.85)";
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(pad.l, ceilingY);
        ctx.lineTo(pad.l + plotW, ceilingY);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#fb7185";
        ctx.textAlign = "left";
        ctx.fillText(`SRAM ceiling ${fmtBytes(target.maxSramBytes)}`, pad.l + 4, ceilingY - 6);
      }

      // legend (top right, clear of the plot)
      ctx.textAlign = "right";
      ctx.fillStyle = "#64748b";
      ctx.fillText(`flash axis 0 .. ${fmtBytes(maxFlash)}`, pad.l + plotW, pad.t - 4);
    } else {
      // SQNR skyline
      layerData.forEach((d, i) => {
        const x = xOf(i) - barW / 2;
        const ratio = Math.max(0.04, Math.min(1, (d.sqnr - 18) / 62));
        const y = pad.t + plotH - ratio * plotH;
        const color =
          d.sqnr >= 30 ? "#34d399" : d.sqnr >= 18 ? "#fbbf24" : "#fb7185";
        const isSel = d.layer.index === selectedLayerIndex;
        ctx.fillStyle = isSel ? "#22d3ee" : color;
        ctx.fillRect(x, y, barW, pad.t + plotH - y);
        if (isSel) {
          ctx.strokeStyle = "#67e8f9";
          ctx.strokeRect(x - 0.5, y - 0.5, barW + 1, pad.t + plotH - y + 1);
        }
        // warning glyph for outlier-flagged layers
        if (d.layer.isOutlierSensitive) {
          const cx = xOf(i);
          const gy = y - 7;
          ctx.fillStyle = "#fb7185";
          ctx.beginPath();
          ctx.moveTo(cx, gy - 4);
          ctx.lineTo(cx + 4, gy + 3);
          ctx.lineTo(cx - 4, gy + 3);
          ctx.closePath();
          ctx.fill();
        }
      });
      ctx.fillStyle = "#64748b";
      ctx.textAlign = "left";
      ctx.fillText("bands: >= 30 dB emerald / 18-30 dB amber / < 18 dB rose", pad.l, h - 8);
    }

    // x axis layer ticks
    ctx.fillStyle = "#64748b";
    ctx.textAlign = "center";
    ctx.fillText("layer 0", xOf(0) + 14, h - 8);
    ctx.fillText(`${n - 1}`, pad.l + plotW - 8, h - 8);
  }, [layerData, size, flameMode, selectedLayerIndex, target]);

  useEffect(() => {
    draw();
  }, [draw]);

  const pickLayer = (clientX: number, clientY: number): HoverInfo | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const pad = { l: 56, r: 12 };
    const plotW = rect.width - pad.l - pad.r;
    if (x < pad.l - 4 || x > rect.width - pad.r + 4) return null;
    const idx = Math.floor(((x - pad.l) / plotW) * layerData.length);
    if (idx < 0 || idx >= layerData.length) return null;
    const d = layerData[idx];
    return { x: clientX - rect.left, y, layer: d.layer, mode: d.mode };
  };

  return (
    <section className="rounded-lg border border-slate-800 bg-slate-900/60">
      <div className="flex items-center justify-between gap-2 border-b border-slate-800 px-3 py-2">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Layer Flamegraph
          <span className="ml-2 font-mono text-[10px] normal-case text-slate-600">
            click a bar to inspect
          </span>
        </h2>
        <div className="flex overflow-hidden rounded-md border border-slate-700">
          <button
            type="button"
            onClick={() => setFlameMode("memory")}
            className={`flex items-center gap-1 px-2 py-1 text-[10px] font-medium ${
              flameMode === "memory"
                ? "bg-slate-700 text-slate-100"
                : "bg-slate-900 text-slate-400 hover:text-slate-200"
            }`}
          >
            <MemoryStick className="size-3" aria-hidden />
            Mem Waterfall
          </button>
          <button
            type="button"
            onClick={() => setFlameMode("sqnr")}
            className={`flex items-center gap-1 px-2 py-1 text-[10px] font-medium ${
              flameMode === "sqnr"
                ? "bg-slate-700 text-slate-100"
                : "bg-slate-900 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Activity className="size-3" aria-hidden />
            SQNR Skyline
          </button>
        </div>
      </div>
      <div ref={containerRef} className="relative">
        <canvas
          ref={canvasRef}
          role="img"
          aria-label={
            flameMode === "memory"
              ? "Per-layer weight flash bars with SRAM lifetime overlay"
              : "Per-layer SQNR skyline colored by health band"
          }
          className="block cursor-crosshair"
          onMouseMove={(e) => setHover(pickLayer(e.clientX, e.clientY))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => {
            const hit = pickLayer(e.clientX, e.clientY);
            if (hit) onSelectLayer(hit.layer.index);
          }}
        />
        {hover && (
          <div
            className="pointer-events-none absolute z-20 w-60 rounded-md border border-slate-700 bg-slate-950/95 p-2 font-mono text-[10px] leading-relaxed text-slate-300 shadow-xl"
            style={{
              left: Math.min(hover.x + 12, size.width - 250),
              top: Math.max(4, hover.y - 84),
            }}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="truncate font-semibold text-cyan-300" title={hover.layer.name}>
                [{hover.layer.index}] {hover.layer.name}
              </span>
              <span className={PRECISION_CLASSES[hover.mode].text}>{hover.mode}</span>
            </div>
            <div className="text-slate-500">{hover.layer.moduleType}</div>
            <div className="grid grid-cols-2 gap-x-2">
              <span>flash: {fmtBytes(layerFlashBytes(hover.layer, hover.mode))}</span>
              <span>sram: {fmtBytes(layerSramBytes(hover.layer, hover.mode))}</span>
              <span>sqnr: {fmtDb(layerSqnrDb(hover.layer, hover.mode))}</span>
              <span>Omega: {hover.layer.activationDist.outlierRatio.toFixed(1)}</span>
              <span>params: {hover.layer.paramCount.toLocaleString("en-US")}</span>
              <span>kurt: {hover.layer.activationDist.kurtosis.toFixed(1)}</span>
            </div>
            {hover.layer.isOutlierSensitive && (
              <div className="mt-1 text-rose-400">outlier-sensitive layer</div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
