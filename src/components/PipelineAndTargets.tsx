"use client";

import { useState } from "react";
import { HARDWARE_TARGETS } from "@/data/hardware-targets";
import { computeBudget, fmtBytes, type PrecisionMap } from "@/lib/budget-calculator";
import type { BitLensProfile } from "@/types/bitlens-schema";
import { Check, Copy, Cpu, Layers, Terminal, Workflow } from "lucide-react";

interface PipelineAndTargetsProps {
  profile: BitLensProfile;
  precisionMap: PrecisionMap;
  activeTargetId: string;
  onSelectTarget: (id: string) => void;
}

const SNIPPET = `pip install "git+https://github.com/raidodex/bit-lens.git#subdirectory=python"
bitlens demo --export demo.bitlens.json --html report.html
bitlens profile model.onnx \\
  --input-shape 1,3,224,224 \\
  --target stm32h7-1mb --export model.bitlens.json`;

export function PipelineAndTargets({
  profile,
  precisionMap,
  activeTargetId,
  onSelectTarget,
}: PipelineAndTargetsProps) {
  const [copied, setCopied] = useState(false);

  const copyCli = () => {
    navigator.clipboard?.writeText(SNIPPET);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <>
      {/* CALIBRATION ARCHITECTURE */}
      <section id="pipeline" className="mx-auto max-w-[1520px] scroll-mt-16 px-4 py-14 sm:px-6">
        <div className="grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]">
          <div>
            <h2 className="font-display text-2xl font-bold tracking-tight text-[#f2f5fc] sm:text-3xl">
              Single-pass telemetry without modifying model graphs
            </h2>
            <p className="mt-3 max-w-[58ch] text-sm leading-relaxed text-[#9fb0ce]">
              The Python profiler attaches non-intrusive forward hooks during one
              calibration pass, computes layer-level SQNR, kurtosis, outlier ratio Omega,
              and SRAM liveness, then serializes a deterministic{" "}
              <code className="font-mono text-xs text-[#3fd8f0]">.bitlens.json</code>{" "}
              document straight into this zero-backend studio.
            </p>

            <div className="mt-6 space-y-3">
              <div className="bl-panel flex items-start gap-3.5 rounded-xl p-4">
                <span className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-lg border border-[#243252] bg-[#0c1326] text-[#3fd8f0]">
                  <Workflow className="size-4" aria-hidden="true" />
                </span>
                <div>
                  <h3 className="font-mono text-xs font-bold text-[#f2f5fc]">
                    1. Forward Hooks &amp; Exact Tensor Capture
                  </h3>
                  <p className="mt-1 text-xs leading-relaxed text-[#8ea0c2]">
                    Logs symmetric per-channel weight grids and asymmetric per-tensor
                    activation bins (<code className="font-mono text-[#c7e2ff]">128</code>{" "}
                    log-frequency buckets) normalized to single-inference SRAM.
                  </p>
                </div>
              </div>

              <div className="bl-panel flex items-start gap-3.5 rounded-xl p-4">
                <span className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-lg border border-[#193b33] bg-[#081c19] text-[#3ee6a8]">
                  <Layers className="size-4" aria-hidden="true" />
                </span>
                <div>
                  <h3 className="font-mono text-xs font-bold text-[#f2f5fc]">
                    2. Pareto Sensitivity Solver
                  </h3>
                  <p className="mt-1 text-xs leading-relaxed text-[#8ea0c2]">
                    Downgrades weights/activations by minimum dB loss per KB saved until Flash
                    and Peak SRAM ceilings hold, then upgrades fragile outlier layers.
                  </p>
                </div>
              </div>

              <div className="bl-panel flex items-start gap-3.5 rounded-xl p-4">
                <span className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-lg border border-[#3a2815] bg-[#171108] text-[#ff9e2c]">
                  <Cpu className="size-4" aria-hidden="true" />
                </span>
                <div>
                  <h3 className="font-mono text-xs font-bold text-[#f2f5fc]">
                    3. Ready-to-Compile Runtime Export
                  </h3>
                  <p className="mt-1 text-xs leading-relaxed text-[#8ea0c2]">
                    Generates torchao FX mixed-precision scripts, ONNX Runtime per-node
                    overrides, and TFLite Micro CMSIS-NN C arena headers sized from peak liveness.
                  </p>
                </div>
              </div>
            </div>
          </div>

          {/* CLI Quickstart Code Well */}
          <div className="bl-panel flex flex-col justify-between rounded-2xl p-5">
            <div>
              <div className="flex items-center justify-between gap-2 pb-3">
                <div className="flex items-center gap-2 font-mono text-xs font-semibold text-[#dbe4f7]">
                  <Terminal className="size-4 text-[#3fd8f0]" aria-hidden="true" />
                  <span>Python CLI Quickstart</span>
                </div>
                <button
                  type="button"
                  onClick={copyCli}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[#1e2a48] bg-[#070b15] px-2.5 py-1 font-mono text-[11px] text-[#9fb0ce] transition-colors hover:border-[#3fd8f0]/60 hover:text-[#f2f5fc]"
                >
                  {copied ? (
                    <>
                      <Check className="size-3 text-[#3ee6a8]" aria-hidden="true" />
                      <span className="text-[#3ee6a8]">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="size-3" aria-hidden="true" />
                      <span>Copy commands</span>
                    </>
                  )}
                </button>
              </div>

              <pre className="bl-well overflow-x-auto rounded-xl p-4 font-mono text-xs leading-7 text-[#dbe4f7]">
                <code>
                  <span className="text-[#788aa8]"># install Python profiler from GitHub source</span>
                  {"\n"}
                  <span className="text-[#3ee6a8]">pip</span> install &quot;git+https://github.com/raidodex/bit-lens.git#subdirectory=python&quot;{"\n\n"}
                  <span className="text-[#788aa8]">
                    # emit demo profile + offline HTML report
                  </span>
                  {"\n"}
                  <span className="text-[#3fd8f0]">bitlens</span> demo --export demo.bitlens.json
                  --html report.html{"\n\n"}
                  <span className="text-[#788aa8]">
                    # profile ONNX (or trusted .pt with --trust-pickle)
                  </span>
                  {"\n"}
                  <span className="text-[#3fd8f0]">bitlens</span> profile model.onnx \{"\n"}
                  {"  "}--input-shape 1,3,224,224 \{"\n"}
                  {"  "}--target stm32h7-1mb --export model.bitlens.json
                </code>
              </pre>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              {[
                { label: "PyTorch", role: "torchao FX" },
                { label: "ONNX Runtime", role: "quantize_static" },
                { label: "TFLite Micro", role: "CMSIS-NN arena" },
                { label: "Schema", role: "v1.0.0 JSON" },
              ].map((item) => (
                <div
                  key={item.label}
                  className="rounded-lg border border-[#18223a] bg-[#060913] px-3 py-2 font-mono"
                >
                  <div className="text-[11px] font-semibold text-[#f2f5fc]">{item.label}</div>
                  <div className="text-[10px] text-[#788aa8]">{item.role}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* INTERACTIVE SILICON TARGET MATRIX */}
      <section
        id="targets"
        className="mx-auto max-w-[1520px] scroll-mt-16 border-t border-[#161f36] px-4 py-16 pb-20 sm:px-6"
      >
        <div className="flex flex-wrap items-end justify-between gap-4 pb-6">
          <div>
            <h2 className="font-display text-2xl font-bold tracking-tight text-[#f2f5fc] sm:text-3xl">
              Live Silicon Target Presets
            </h2>
            <p className="mt-1.5 text-sm text-[#9fb0ce]">
              Evaluated live against <span className="font-mono text-[#3fd8f0]">{profile.modelName}</span>{" "}
              at your current workbench precisions. Click any preset to switch target.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-5">
          {HARDWARE_TARGETS.map((t) => {
            const evalBudget = computeBudget(profile, precisionMap, t);
            const fits = evalBudget.flashWithinBudget && evalBudget.sramWithinBudget;
            const active = t.id === activeTargetId;

            return (
              <button
                key={t.id}
                type="button"
                onClick={() => {
                  onSelectTarget(t.id);
                  document.getElementById("studio")?.scrollIntoView({ behavior: "smooth" });
                }}
                className={`group flex flex-col justify-between rounded-xl border p-4 text-left transition-all ${
                  active
                    ? "border-[#3fd8f0] bg-[#0d182e]"
                    : "border-[#1b2540] bg-[#090d19]/90 hover:border-[#324675] hover:bg-[#0c1222]"
                }`}
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-bold text-[#3fd8f0]">{t.id}</span>
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold ${
                        fits
                          ? "bg-[#0d2a23] text-[#3ee6a8]"
                          : "bg-[#2c121b] text-[#fb7185]"
                      }`}
                    >
                      {fits ? "FITS" : "OVER"}
                    </span>
                  </div>
                  <div className="mt-2 text-xs font-semibold leading-snug text-[#f2f5fc]">
                    {t.name}
                  </div>
                </div>

                <div className="mt-4 space-y-1 border-t border-[#162038] pt-3 font-mono text-[11px] tabular-nums text-[#8ea0c2]">
                  <div className="flex justify-between">
                    <span>Max Flash</span>
                    <span className="text-[#dbe4f7]">{fmtBytes(t.maxFlashBytes)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Max SRAM</span>
                    <span className="text-[#dbe4f7]">{fmtBytes(t.maxSramBytes)}</span>
                  </div>
                  <div className="pt-1 text-[10px] text-[#788aa8]">
                    {t.supportedPrecisions.join(" / ")}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </section>
    </>
  );
}
