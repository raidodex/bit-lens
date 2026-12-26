"use client";

/**
 * Deep Tensor & Quantization Grid Inspector.
 *
 * Renders the selected layer's weight and activation distributions as
 * 128-bin histograms on a high-DPI HTML5 canvas (log-frequency y axis). As
 * the user toggles FP16 / INT8 / INT4 for the layer, the actual quantization
 * step lines are drawn over the histogram:
 *
 * * weights: symmetric per-channel grid, representative levels drawn from the
 *   max-magnitude channel's scale (16 storage levels for INT4, 64 visual
 *   representative ticks for INT8)
 * * activations: asymmetric per-tensor grid with the true scale and
 *   zero-point (16 levels for INT4, 64 representative ticks for INT8)
 *
 * A shaded crimson zone outside the robust [p00.1, p99.9] percentile range
 * makes outlier clipping visible in real time. The lower bound uses p00_1
 * (0.1st percentile of the signed values) with a dist.min clamp, so
 * post-ReLU histograms shade only their actual upper tail and skewed
 * tensors shade their true lower tail.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fmtDb } from "@/lib/budget-calculator";
import {
  PRECISION_ACTIVATION_BITS,
  PRECISION_WEIGHT_BITS,
  type LayerProfile,
  type PrecisionMode,
  type TensorDistribution,
} from "@/types/bitlens-schema";

interface TensorHistogramCanvasProps {
  layer: LayerProfile | null;
  mode: PrecisionMode;
}

type Role = "weight" | "activation";

const ACCENTS: Record<PrecisionMode, string> = {
  FP32: "rgba(148,163,184,0.55)",
  FP16: "rgba(34,211,238,0.60)",
  W8A8: "rgba(52,211,153,0.65)",
  W4A8: "rgba(196,181,253,0.70)",
  W4A4: "rgba(251,191,36,0.70)",
};

/** Symmetric levels from absmax and bit-width: codes -2^(b-1) .. 2^(b-1)-1. */
function symmetricLevels(dist: TensorDistribution, bits: number): { levels: number[]; scale: number } {
  const qmax = 2 ** (bits - 1) - 1;
  const scale = dist.absMax / (qmax + 1e-8);
  const levels: number[] = [];
  for (let k = -(qmax + 1); k <= qmax; k += 1) levels.push(k * scale);
  return { levels, scale };
}

/** Asymmetric levels from [min(dist.min, 0), max(dist.max, 0)], zero-point included. */
function asymmetricLevels(dist: TensorDistribution, bits: number): { levels: number[]; scale: number; zeroPoint: number } {
  const qmax = 2 ** bits - 1;
  const lo = Math.min(dist.min, 0);
  const hi = Math.max(dist.max, 0);
  const span = hi - lo;
  if (span <= 1e-12) {
    return { levels: [0], scale: 1, zeroPoint: 0 };
  }
  const scale = span / qmax;
  const zeroPoint = Math.max(0, Math.min(qmax, Math.round(-lo / scale)));
  const levels: number[] = [];
  for (let k = 0; k <= qmax; k += 1) levels.push((k - zeroPoint) * scale);
  return { levels, scale, zeroPoint };
}

/** Sample 64 representative ticks out of the full code range. */
function representativeTicks(levels: number[]): number[] {
  if (levels.length <= 64) return levels;
  const stride = (levels.length - 1) / 63;
  const out: number[] = [];
  for (let i = 0; i < 64; i += 1) out.push(levels[Math.round(i * stride)]);
  return out;
}

/**
 * Two-sided percentile clip zone. p00_1 (0.1st percentile of the signed
 * values) is used directly so shifted / right-skewed tensors shade their
 * true lower tail instead of being overwritten by the symmetric -p99_9
 * mirror; -p99_9 only stands in for legacy profiles that predate the p00_1
 * field. Both bounds clamp to the actual data range. Shared by the canvas
 * renderer and the legend so the label always matches the shaded zone.
 */
function clipBoundsOf(dist: TensorDistribution): { lo: number; hi: number } {
  const loPercentile =
    typeof dist.p00_1 === "number" && Number.isFinite(dist.p00_1)
      ? dist.p00_1
      : -dist.p99_9;
  return {
    lo: Math.max(loPercentile, dist.min),
    hi: Math.min(dist.p99_9, dist.max),
  };
}

function HistogramPanel({
  title,
  dist,
  role,
  mode,
  sqnrDb,
}: {
  title: string;
  dist: TensorDistribution;
  role: Role;
  mode: PrecisionMode;
  sqnrDb: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [dims, setDims] = useState({ w: 380, h: 170 });
  const wrapRef = useRef<HTMLDivElement>(null);

  const bits = role === "weight" ? PRECISION_WEIGHT_BITS[mode] : PRECISION_ACTIVATION_BITS[mode];
  const grid = useMemo(() => {
    if (bits === 8 || bits === 4) {
      return role === "weight"
        ? symmetricLevels(dist, bits)
        : asymmetricLevels(dist, bits);
    }
    return null;
  }, [dist, bits, role]);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0].contentRect;
      setDims({ w: Math.max(260, r.width), h: 170 });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const { w, h } = dims;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const pad = { l: 8, r: 8, t: 10, b: 18 };
    const plotW = w - pad.l - pad.r;
    const plotH = h - pad.t - pad.b;
    const edges = dist.histogramBins;
    const counts = dist.histogramCounts;
    const lo = edges[0];
    const hi = edges[edges.length - 1];
    const span = hi - lo || 1;
    const xOf = (v: number) => pad.l + ((v - lo) / span) * plotW;
    const maxC = Math.max(...counts, 1);
    const yOf = (c: number) => pad.t + plotH - (Math.log10(c + 1) / Math.log10(maxC + 1)) * plotH;

    // faint vertical gridlines at quarter positions
    ctx.strokeStyle = "rgba(38,54,89,0.45)";
    for (let g = 1; g < 4; g += 1) {
      const gx = pad.l + (plotW * g) / 4;
      ctx.beginPath();
      ctx.moveTo(gx, pad.t);
      ctx.lineTo(gx, pad.t + plotH);
      ctx.stroke();
    }

    // clipping zone outside the [p00.1, p99.9] robust range
    const { lo: clipLo, hi: clipHi } = clipBoundsOf(dist);
    const dataLo = Math.max(lo, dist.min);
    const dataHi = Math.min(hi, dist.max);
    ctx.fillStyle = "rgba(251,113,133,0.10)";
    if (clipLo > dataLo) {
      ctx.fillRect(xOf(dataLo), pad.t, Math.max(0, xOf(clipLo) - xOf(dataLo)), plotH);
    }
    if (clipHi < dataHi) {
      ctx.fillRect(xOf(clipHi), pad.t, Math.max(0, xOf(dataHi) - xOf(clipHi)), plotH);
    }

    // histogram bars
    const bw = plotW / counts.length;
    ctx.fillStyle = "rgba(63, 86, 128, 0.88)";
    counts.forEach((c, i) => {
      const x0 = pad.l + i * bw;
      const y = yOf(c);
      ctx.fillRect(x0 + 0.5, y, Math.max(0.8, bw - 1), pad.t + plotH - y);
    });

    // zero line
    ctx.strokeStyle = "rgba(148,163,184,0.35)";
    ctx.beginPath();
    ctx.moveTo(xOf(0), pad.t);
    ctx.lineTo(xOf(0), pad.t + plotH);
    ctx.stroke();

    // quantization grid overlay
    if (grid) {
      const ticks =
        bits === 4 ? grid.levels : representativeTicks(grid.levels);
      ctx.strokeStyle = ACCENTS[mode];
      ctx.lineWidth = 1;
      ticks.forEach((v) => {
        const x = xOf(v);
        if (x >= pad.l && x <= pad.l + plotW) {
          ctx.beginPath();
          ctx.moveTo(x, pad.t);
          ctx.lineTo(x, pad.t + plotH);
          ctx.stroke();
        }
      });
      ctx.lineWidth = 1;
    }

    // p00.1 / p99.9 dashed boundary ticks (only where they cross the plot)
    ctx.strokeStyle = "rgba(251,113,133,0.75)";
    ctx.setLineDash([3, 3]);
    [clipLo, clipHi].forEach((v) => {
      const x = xOf(v);
      if (x >= pad.l - 0.5 && x <= pad.l + plotW + 0.5) {
        ctx.beginPath();
        ctx.moveTo(x, pad.t);
        ctx.lineTo(x, pad.t + plotH);
        ctx.stroke();
      }
    });
    ctx.setLineDash([]);

    // axis labels
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "#a7b6d2";
    ctx.textAlign = "left";
    ctx.fillText(lo.toFixed(3), pad.l, h - 5);
    ctx.textAlign = "right";
    ctx.fillText(hi.toFixed(3), pad.l + plotW, h - 5);
    ctx.textAlign = "center";
    ctx.fillStyle = "#788aa8";
    ctx.fillText("log10 frequency", pad.l + plotW / 2, h - 5);
  }, [dims, dist, grid, mode, bits]);

  useEffect(() => {
    draw();
  }, [draw]);

  const gridInfo = grid
    ? bits === 4
      ? `${grid.levels.length} levels, step ${grid.scale.toPrecision(3)}${
          "zeroPoint" in grid ? `, z = ${(grid as { zeroPoint: number }).zeroPoint}` : ""
        }`
      : `64 of ${grid.levels.length} codes shown, step ${grid.scale.toPrecision(3)}${
          "zeroPoint" in grid ? `, z = ${(grid as { zeroPoint: number }).zeroPoint}` : ""
        }`
    : mode === "FP16"
      ? "fp16 grid is sub-pixel at this range (10-bit mantissa)"
      : "fp32 baseline (no quantization grid)";

  return (
    <div ref={wrapRef} className="min-w-0 flex-1">
      <div className="flex items-center justify-between gap-2 pb-1.5">
        <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-[#99aac8]">
          {title}
        </span>
        <span
          className={`font-mono text-[10.5px] font-semibold tabular-nums ${
            sqnrDb >= 30 ? "text-[#3ee6a8]" : sqnrDb >= 20 ? "text-[#ff9e2c]" : "text-[#fb7185]"
          }`}
        >
          {mode} SQNR {fmtDb(sqnrDb)}
        </span>
      </div>
      <canvas
        ref={canvasRef}
        role="img"
        aria-label={`${title} histogram with ${mode} quantization grid`}
        className="bl-well block w-full rounded-lg"
      />
      <div className="flex items-center justify-between gap-2 pt-1.5 font-mono text-[10px] text-[#8ea0c2]">
        <span>
          clip [{clipBoundsOf(dist).lo.toPrecision(3)}, {" "}
          {clipBoundsOf(dist).hi.toPrecision(3)}] / absmax {dist.absMax.toPrecision(3)}
        </span>
        <span className="truncate" title={gridInfo}>
          {gridInfo}
        </span>
      </div>
    </div>
  );
}

export function TensorHistogramCanvas({ layer, mode }: TensorHistogramCanvasProps) {
  if (!layer) {
    return (
      <section className="bl-panel flex min-h-56 items-center justify-center rounded-xl p-6 text-center font-mono text-xs text-[#8ea0c2]">
        Select a layer in the flamegraph or table to inspect its tensor distributions.
      </section>
    );
  }
  const weightMetrics = layer.metricsByPrecision[mode];
  const actMetrics = layer.metricsByPrecision[mode];
  return (
    <section className="bl-panel rounded-xl p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[#19233c] pb-2.5 mb-3">
        <h2 className="font-mono text-xs font-semibold text-[#3fd8f0]">
          [{layer.index}] {layer.name}
          <span className="ml-2 text-[10.5px] font-normal text-[#8ea0c2]">{layer.moduleType}</span>
        </h2>
        <span className="font-mono text-[10.5px] text-[#8ea0c2]">
          {layer.paramCount.toLocaleString("en-US")} params / shape [
          {layer.weightDist.shape.join(", ")}]
        </span>
      </div>
      <div className="flex flex-col gap-4 lg:flex-row">
        <HistogramPanel
          title={`Weight distribution (${
            layer.weightDist.shape.length <= 1 ? "symmetric per-tensor" : "symmetric per-channel"
          })`}
          dist={layer.weightDist}
          role="weight"
          mode={mode}
          sqnrDb={weightMetrics ? weightMetrics.weightSqnrDb : 80}
        />
        <HistogramPanel
          title="Activation distribution (asymmetric per-tensor)"
          dist={layer.activationDist}
          role="activation"
          mode={mode}
          sqnrDb={actMetrics ? actMetrics.activationSqnrDb : 80}
        />
      </div>
    </section>
  );
}
