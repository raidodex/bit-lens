"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { PRELOADED_MODELS } from "@/data/preloaded-profiles";
import { computeBudget, fmtBytes, fmtDb, type PrecisionMap } from "@/lib/budget-calculator";
import type { BitLensProfile, HardwareTargetSpec, PrecisionMode } from "@/types/bitlens-schema";
import { Check, Copy, FileUp, Pause, Play, Terminal } from "lucide-react";
import { ArrowDown } from "lucide-react";

interface BitLensHeroProps {
  activeModelId: string;
  profile: BitLensProfile;
  target: HardwareTargetSpec;
  onSelectModel: (id: string) => void;
  onTriggerLoadFile: () => void;
}

const MODES: { mode: PrecisionMode; color: string; desc: string }[] = [
  { mode: "FP32", color: "#94a3b8", desc: "Full 32-bit baseline" },
  { mode: "FP16", color: "#3fd8f0", desc: "Half-precision float" },
  { mode: "W8A8", color: "#3ee6a8", desc: "8-bit weights & activations" },
  { mode: "W4A8", color: "#c4b5fd", desc: "4-bit weights, 8-bit activations" },
  { mode: "W4A4", color: "#ff9e2c", desc: "4-bit weights & activations" },
];

export function BitLensHero({
  activeModelId,
  profile,
  target,
  onSelectModel,
  onTriggerLoadFile,
}: BitLensHeroProps) {
  const [lensMode, setLensMode] = useState<PrecisionMode>("W8A8");
  const [paused, setPaused] = useState(false);
  const [copiedCli, setCopiedCli] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const scanPhaseRef = useRef(0.56);

  // Compute exact real footprint of the current profile if uniformly quantized at lensMode
  const heroStats = useMemo(() => {
    const uniform: PrecisionMap = {};
    for (const l of profile.layers) uniform[l.index] = lensMode;
    return computeBudget(profile, uniform, target);
  }, [profile, lensMode, target]);

  const drawCanvas = useCallback(
    (phase: number) => {
      const canvas = canvasRef.current;
      const wrap = wrapRef.current;
      if (!canvas || !wrap) return;
      const rect = wrap.getBoundingClientRect();
      const w = Math.max(300, Math.round(rect.width));
      const h = Math.max(240, Math.round(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
        canvas.style.width = `${w}px`;
        canvas.style.height = `${h}px`;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const pad = { l: 22, r: 22, t: 28, b: 36 };
      const plotW = w - pad.l - pad.r;
      const plotH = h - pad.t - pad.b;

      // Subtle architectural coordinate grid
      ctx.strokeStyle = "rgba(38, 54, 89, 0.42)";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const y = pad.t + (plotH * i) / 4;
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + plotW, y);
        ctx.stroke();
      }
      for (let i = 0; i <= 8; i++) {
        const x = pad.l + (plotW * i) / 8;
        ctx.beginPath();
        ctx.moveTo(x, pad.t);
        ctx.lineTo(x, pad.t + plotH);
        ctx.stroke();
      }

      // Highlight outlier clipping tail at edges when integer quantized
      const scanX = pad.l + plotW * phase;
      const outlierThreshold = 0.78;
      if (lensMode === "W8A8" || lensMode === "W4A8" || lensMode === "W4A4") {
        const xClip = pad.l + plotW * outlierThreshold;
        ctx.fillStyle = "rgba(251, 113, 133, 0.08)";
        ctx.fillRect(xClip, pad.t, pad.l + plotW - xClip, plotH);
        ctx.strokeStyle = "rgba(251, 113, 133, 0.55)";
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(xClip, pad.t);
        ctx.lineTo(xClip, pad.t + plotH);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Synthetic high-resolution activation signal + heavy outlier spike (illustrative)
      const signalAt = (u: number) => {
        const bell = Math.exp(-((u - 0.36) * (u - 0.36)) / 0.032) * 0.78;
        const ripple = Math.sin(u * 26) * 0.08 * Math.exp(-Math.abs(u - 0.42) * 2.2);
        const tailSpike = Math.exp(-((u - 0.87) * (u - 0.87)) / 0.00055) * 0.86;
        return Math.max(0.02, Math.min(0.95, bell + ripple + tailSpike));
      };

      const levels =
        lensMode === "FP32"
          ? 4096
          : lensMode === "FP16"
            ? 128
            : lensMode === "W8A8"
              ? 28
              : lensMode === "W4A8"
                ? 18
                : 8;
      const modeColor = MODES.find((m) => m.mode === lensMode)?.color ?? "#3fd8f0";

      // Draw quantization levels horizontally inside the quantized region (right of scanX)
      if (lensMode === "W8A8" || lensMode === "W4A8" || lensMode === "W4A4") {
        ctx.strokeStyle =
          lensMode === "W4A4"
            ? "rgba(255, 158, 44, 0.16)"
            : lensMode === "W4A8"
              ? "rgba(196, 181, 253, 0.14)"
              : "rgba(62, 230, 168, 0.10)";
        for (let lv = 1; lv < levels; lv++) {
          const y = pad.t + plotH * (1 - lv / levels);
          ctx.beginPath();
          ctx.moveTo(scanX, y);
          ctx.lineTo(pad.l + plotW, y);
          ctx.stroke();
        }
      }

      // Continuous FP32 ghost curve across whole width
      ctx.strokeStyle = "rgba(63, 216, 240, 0.36)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      const samples = 240;
      for (let i = 0; i <= samples; i++) {
        const u = i / samples;
        const x = pad.l + plotW * u;
        const y = pad.t + plotH * (1 - signalAt(u));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Crisp live curve: smooth left of optical scan line, stepped/quantized right of scan line
      ctx.strokeStyle = modeColor;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let i = 0; i <= samples; i++) {
        const u = i / samples;
        const x = pad.l + plotW * u;
        let v = signalAt(u);
        if (x >= scanX && lensMode !== "FP32") {
          v = Math.round(v * levels) / levels;
        }
        const y = pad.t + plotH * (1 - v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Highlight outlier spike dot in rose if exceeding clip range
      const spikeX = pad.l + plotW * 0.87;
      const spikeV =
        spikeX >= scanX && lensMode !== "FP32"
          ? Math.round(signalAt(0.87) * levels) / levels
          : signalAt(0.87);
      const spikeY = pad.t + plotH * (1 - spikeV);
      ctx.fillStyle = "#fb7185";
      ctx.beginPath();
      ctx.arc(spikeX, spikeY, 4, 0, Math.PI * 2);
      ctx.fill();

      // Optical BitLens loupe gliding along the waveform at scanX
      const scanU = Math.max(0.05, Math.min(0.95, phase));
      const scanVal = signalAt(scanU);
      const lensX = scanX;
      const lensY = pad.t + plotH * (1 - scanVal);
      const nearOutlier = Math.abs(scanU - 0.87) < 0.08;

      const grad = ctx.createLinearGradient(scanX - 22, 0, scanX + 22, 0);
      grad.addColorStop(0, "rgba(126, 182, 255, 0)");
      grad.addColorStop(0.5, "rgba(126, 182, 255, 0.22)");
      grad.addColorStop(1, "rgba(126, 182, 255, 0)");
      ctx.fillStyle = grad;
      ctx.fillRect(scanX - 22, pad.t, 44, plotH);

      ctx.strokeStyle = "#7eb6ff";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(scanX, pad.t - 6);
      ctx.lineTo(scanX, pad.t + plotH + 6);
      ctx.stroke();

      // Draw crisp magnifying loupe + 2x2 bit cell sample anchored near scan position
      const clampedLensY = Math.max(pad.t + 26, Math.min(pad.t + plotH - 28, lensY));
      const rLens = 22;
      // Handle at 45deg
      ctx.strokeStyle = "#7eb6ff";
      ctx.lineWidth = 4.2;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(lensX + rLens * 0.72, clampedLensY + rLens * 0.72);
      ctx.lineTo(lensX + rLens + 10, clampedLensY + rLens + 10);
      ctx.stroke();
      // Lens backing + ice-blue ring
      ctx.fillStyle = "rgba(5, 7, 14, 0.92)";
      ctx.beginPath();
      ctx.arc(lensX, clampedLensY, rLens, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#c7e2ff";
      ctx.lineWidth = 2.6;
      ctx.stroke();
      // 2x2 micro bit cells inside lens (reacts when hovering the outlier spike!)
      const cs = 5.5;
      const gap = 2.2;
      const bx0 = lensX - cs - gap / 2;
      const by0 = clampedLensY - cs - gap / 2;
      ctx.fillStyle = "#4b96ff";
      ctx.fillRect(bx0, by0, cs, cs);
      ctx.fillRect(bx0, by0 + cs + gap, cs, cs);
      ctx.fillRect(bx0 + cs + gap, by0 + cs + gap, cs, cs);
      ctx.fillStyle = nearOutlier ? "#fb7185" : "#d9f4ff";
      ctx.fillRect(bx0 + cs + gap + 1.8, by0 - 1.8, cs + 0.5, cs + 0.5);
      ctx.lineCap = "butt";

      // Canvas labels
      ctx.font = "600 10px ui-monospace, SFMono-Regular, monospace";
      ctx.fillStyle = "#9fb0ce";
      ctx.textAlign = "left";
      ctx.fillText("FLOAT TENSOR STREAM", pad.l + 4, pad.t - 10);
      ctx.fillStyle = modeColor;
      ctx.textAlign = "right";
      ctx.fillText(`${lensMode} QUANTIZED GRID`, pad.l + plotW - 4, pad.t - 10);

      if (lensMode === "W8A8" || lensMode === "W4A8" || lensMode === "W4A4") {
        ctx.fillStyle = "#fb7185";
        ctx.textAlign = "right";
        ctx.fillText("OUTLIER SPIKE (p99.9+)", pad.l + plotW - 4, h - 12);
      }
      ctx.fillStyle = "#788aa8";
      ctx.textAlign = "left";
      ctx.fillText("move cursor to inspect tensor bins", pad.l + 4, h - 12);
    },
    [lensMode],
  );

  useEffect(() => {
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduced || paused) {
      drawCanvas(scanPhaseRef.current);
      return;
    }
    let raf = 0;
    let t0 = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - t0) / 1000);
      t0 = now;
      scanPhaseRef.current = 0.25 + 0.55 * (0.5 + 0.5 * Math.sin(now * 0.00085 + dt * 0));
      drawCanvas(scanPhaseRef.current);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [paused, drawCanvas]);

  useEffect(() => {
    const onResize = () => drawCanvas(scanPhaseRef.current);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [drawCanvas]);

  const copyInstall = () => {
    navigator.clipboard?.writeText('pip install "git+https://github.com/raidodex/bit-lens.git#subdirectory=python"');
    setCopiedCli(true);
    window.setTimeout(() => setCopiedCli(false), 1800);
  };

  return (
    <section
      id="hero"
      className="relative overflow-hidden scroll-mt-16 border-b border-[#17213a] pb-16 pt-12 lg:pb-20 lg:pt-16"
    >
      <div className="relative mx-auto grid max-w-[1520px] grid-cols-1 items-center gap-10 px-4 sm:px-6 lg:grid-cols-[minmax(0,1.02fr)_minmax(0,1fr)]">
        {/* Left: Sharp editorial engineering thesis */}
        <div className="flex flex-col items-start">
          <h1 className="font-display text-4xl font-extrabold leading-[1.02] tracking-[-0.03em] text-[#f2f5fc] sm:text-5xl lg:text-[3.5rem]">
            Precision is a memory budget.{" "}
            <span className="text-[#3fd8f0]">Quantize with evidence.</span>
          </h1>

          <p className="mt-5 max-w-[60ch] text-base leading-relaxed text-[#a7b6d2]">
            BitLens profiles PyTorch and ONNX layers in a single calibration pass, pinpoints
            activation outliers before INT8 or INT4 destroys accuracy, and solves Flash and
            SRAM budgets client-side with zero backend.
          </p>

          {/* Primary Actions + Copyable pip install */}
          <div className="mt-7 flex flex-wrap items-center gap-3">
            <a
              href="#studio"
              className="inline-flex items-center gap-2 rounded-lg bg-[#3fd8f0] px-5 py-2.5 font-mono text-xs font-bold tracking-wide text-[#04101a] shadow-[0_8px_28px_-8px_rgba(63,216,240,0.55)] transition-all hover:-translate-y-0.5 hover:bg-[#6ee5f7]"
            >
              <span>Inspect Live Workbench</span>
              <ArrowDown className="size-3.5" aria-hidden="true" />
            </a>

            <button
              type="button"
              onClick={onTriggerLoadFile}
              className="inline-flex items-center gap-2 rounded-lg border border-[#243252] bg-[#0c1121] px-4 py-2.5 font-mono text-xs font-semibold text-[#dbe4f7] transition-colors hover:border-[#3fd8f0]/60 hover:text-[#3fd8f0]"
            >
              <FileUp className="size-3.5" aria-hidden="true" />
              <span>Drop .bitlens.json</span>
            </button>

            <button
              type="button"
              onClick={copyInstall}
              className="inline-flex items-center gap-2 rounded-lg border border-[#1a2540] bg-[#070b16] px-3.5 py-2.5 font-mono text-xs text-[#9eb2d4] transition-colors hover:border-[#3ee6a8]/50 hover:text-[#f2f5fc]"
              aria-label="Copy GitHub source install command"
            >
              <Terminal className="size-3.5 text-[#3ee6a8]" aria-hidden="true" />
              <span>install from github</span>
              {copiedCli ? (
                <Check className="size-3.5 text-[#3ee6a8]" aria-hidden="true" />
              ) : (
                <Copy className="size-3.5 text-[#6e81a5]" aria-hidden="true" />
              )}
            </button>
          </div>

          {/* Model Switcher strip synced with live Studio below */}
          <div className="mt-8 w-full max-w-xl rounded-xl border border-[#1a243d] bg-[#090d19]/90 p-3">
            <div className="flex items-center justify-between gap-2 pb-2 font-mono text-[10px] uppercase tracking-wider text-[#7f92b5]">
              <span>Bundled Benchmark Profiles</span>
              <span>Synced with Studio</span>
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              {PRELOADED_MODELS.map((m) => {
                const active = m.id === activeModelId;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => onSelectModel(m.id)}
                    className={`rounded-lg border px-3 py-2 text-left transition-all ${
                      active
                        ? "border-[#3fd8f0]/70 bg-[#101c34] text-[#f2f5fc]"
                        : "border-[#19233c] bg-[#060913] text-[#9fb0ce] hover:border-[#2c3c64] hover:text-[#f2f5fc]"
                    }`}
                  >
                    <div className="font-mono text-xs font-semibold">{m.label}</div>
                    <div className="mt-0.5 font-mono text-[10px] text-[#788aa8]">
                      {m.profile.layers.length} layers · {(m.profile.totalParams / 1e6).toFixed(1)}M
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Right: Optical Quantization Lens Interactive Instrument */}
        <div className="bl-panel relative overflow-hidden rounded-2xl p-4 sm:p-5">
          {/* Subtle corner optical rim highlights contained strictly to the analyzer card */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute -left-16 -top-16 h-28 w-28 -rotate-45 border-b border-[#4b96ff]/35 bg-gradient-to-b from-[#4b96ff]/12 to-transparent"
          />
          <div
            aria-hidden="true"
            className="pointer-events-none absolute -bottom-16 -right-16 h-28 w-28 -rotate-45 border-t border-[#3fd8f0]/30 bg-gradient-to-t from-[#3fd8f0]/12 to-transparent"
          />
          <div className="relative flex flex-wrap items-center justify-between gap-2 pb-3">
            <div className="flex items-center gap-1 rounded-lg border border-[#1b2540] bg-[#060913] p-1">
              {MODES.map(({ mode, color, desc }) => {
                const active = lensMode === mode;
                return (
                  <button
                    key={mode}
                    type="button"
                    title={desc}
                    onClick={() => setLensMode(mode)}
                    className={`rounded-md px-2.5 py-1 font-mono text-[11px] font-bold transition-colors ${
                      active
                        ? "bg-[#151e36] text-[#f2f5fc] shadow-sm"
                        : "text-[#8092b4] hover:text-[#dbe4f7]"
                    }`}
                    style={active ? { color, boxShadow: `inset 0 0 0 1px ${color}55` } : undefined}
                  >
                    {mode}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={() => setPaused((p) => !p)}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#1b2540] bg-[#070b15] px-2.5 py-1 font-mono text-[10px] text-[#9fb0ce] transition-colors hover:border-[#3fd8f0]/50 hover:text-[#f2f5fc]"
            >
              {paused ? (
                <>
                  <Play className="size-3 text-[#3ee6a8]" aria-hidden="true" />
                  <span>Resume Sweep</span>
                </>
              ) : (
                <>
                  <Pause className="size-3 text-[#3fd8f0]" aria-hidden="true" />
                  <span>Pause Sweep</span>
                </>
              )}
            </button>
          </div>

          <div
            ref={wrapRef}
            className="bl-well relative h-64 w-full overflow-hidden rounded-xl sm:h-72"
          >
            <canvas
              ref={canvasRef}
              role="img"
              aria-label={`Interactive ${lensMode} quantization staircase preview across continuous tensor activation curve`}
              className="block h-full w-full cursor-ew-resize"
              onMouseMove={(e) => {
                const r = e.currentTarget.getBoundingClientRect();
                const u = Math.max(0.08, Math.min(0.92, (e.clientX - r.left) / r.width));
                scanPhaseRef.current = u;
                drawCanvas(u);
              }}
            />
          </div>

          {/* Real live footprint readout from the selected model */}
          <div className="mt-3.5 grid grid-cols-3 gap-2 rounded-xl border border-[#18223a] bg-[#060913] p-3 font-mono">
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#788aa8]">
                Uniform {lensMode} Flash
              </div>
              <div className="mt-0.5 text-sm font-bold text-[#f2f5fc] tabular-nums">
                {fmtBytes(heroStats.totalFlashBytes)}
              </div>
              <div className="text-[10px] text-[#3ee6a8]">
                {heroStats.compressionRatio.toFixed(2)}x vs FP32
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#788aa8]">
                Peak SRAM ({target.id})
              </div>
              <div
                className={`mt-0.5 text-sm font-bold tabular-nums ${
                  heroStats.sramWithinBudget ? "text-[#3fd8f0]" : "text-[#fb7185]"
                }`}
              >
                {fmtBytes(heroStats.peakSramBytes)}
              </div>
              <div className="text-[10px] text-[#8ea0c2]">
                limit {fmtBytes(target.maxSramBytes)}
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#788aa8]">
                Uniform SQNR
              </div>
              <div
                className={`mt-0.5 text-sm font-bold tabular-nums ${
                  heroStats.networkSqnrDb >= 30
                    ? "text-[#3ee6a8]"
                    : heroStats.networkSqnrDb >= 18
                      ? "text-[#ff9e2c]"
                      : "text-[#fb7185]"
                }`}
              >
                {fmtDb(heroStats.networkSqnrDb)}
              </div>
              <div className="truncate text-[10px] text-[#8ea0c2]">{profile.modelName}</div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
