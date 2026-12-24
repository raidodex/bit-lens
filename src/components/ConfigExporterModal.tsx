"use client";

/**
 * 1-Click Production Config Exporter.
 *
 * Three tabs of syntax-highlighted, copy-pasteable code reflecting the exact
 * per-layer precision map currently configured in the studio:
 *
 * 1. PyTorch torchao / FX mixed-precision script (.py)
 * 2. ONNX Runtime quantize_static per-node override config (.py)
 * 3. TFLite Micro / CMSIS-NN C header memory arena config (.h & .py)
 *
 * Highlighting is a small purpose-built tokenizer (no external dependency):
 * comments, strings, numbers, keywords and preprocessor directives.
 */

import { useMemo, useState } from "react";
import {
  generateAllConfigs,
  type ConfigRuntime,
  type GeneratedConfig,
} from "@/lib/config-generators";
import { computeBudget, fmtBytes, fmtDb, type PrecisionMap } from "@/lib/budget-calculator";
import type { BitLensProfile, HardwareTargetSpec } from "@/types/bitlens-schema";

import { Check, Copy, Download, FileCode2, X } from "lucide-react";

interface ConfigExporterModalProps {
  open: boolean;
  onClose: () => void;
  profile: BitLensProfile;
  precisionMap: PrecisionMap;
  target: HardwareTargetSpec;
}

const TABS: { runtime: ConfigRuntime; label: string; hint: string }[] = [
  { runtime: "torchao", label: "PyTorch torchao", hint: "mixed-precision .py" },
  { runtime: "onnxruntime", label: "ONNX Runtime", hint: "quantize_static .py" },
  { runtime: "tflitemicro", label: "TFLite Micro", hint: "arena .h + .py" },
];

/** Escape HTML then wrap matches with colored spans (tokenizer-based). */
function highlightPython(code: string): string {
  const escape = (s: string) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  const KEYWORDS = new Set([
    "import", "from", "def", "return", "if", "else", "elif", "for", "in",
    "while", "class", "None", "True", "False", "not", "and", "or", "as",
    "with", "lambda", "raise", "print",
  ]);

  const out: string[] = [];
  let i = 0;
  while (i < code.length) {
    const rest = code.slice(i);
    // comment to end of line (also covers the trailing C header block)
    if (rest[0] === "#") {
      const end = rest.indexOf("\n");
      const line = end === -1 ? rest : rest.slice(0, end);
      out.push(`<span class="text-slate-500">${escape(line)}</span>`);
      i += line.length;
      continue;
    }
    // triple-quoted docstring
    const doc = rest.match(/^("""|''')/);
    if (doc) {
      const quote = doc[1];
      const end = rest.indexOf(quote, 3);
      const seg = end === -1 ? rest : rest.slice(0, end + 3);
      out.push(`<span class="text-emerald-300/80">${escape(seg)}</span>`);
      i += seg.length;
      continue;
    }
    // string literal
    const str = rest.match(/^(f?"(?:[^"\\\n]|\\.)*"|f?'(?:[^'\\\n]|\\.)*')/);
    if (str) {
      out.push(`<span class="text-emerald-300">${escape(str[0])}</span>`);
      i += str[0].length;
      continue;
    }
    // number
    const num = rest.match(/^\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/);
    if (num) {
      out.push(`<span class="text-amber-300">${escape(num[0])}</span>`);
      i += num[0].length;
      continue;
    }
    // identifier / keyword / builtin
    const ident = rest.match(/^[A-Za-z_][A-Za-z0-9_]*/);
    if (ident) {
      const word = ident[0];
      if (KEYWORDS.has(word)) {
        out.push(`<span class="text-cyan-400">${escape(word)}</span>`);
      } else if (/^[A-Z][A-Za-z0-9_]*$/.test(word)) {
        out.push(`<span class="text-slate-200 font-semibold">${escape(word)}</span>`);
      } else {
        out.push(escape(word));
      }
      i += word.length;
      continue;
    }
    out.push(escape(rest[0]));
    i += 1;
  }
  return out.join("");
}

export function ConfigExporterModal({
  open,
  onClose,
  profile,
  precisionMap,
  target,
}: ConfigExporterModalProps) {
  const [tab, setTab] = useState<ConfigRuntime>("torchao");
  const [copied, setCopied] = useState(false);

  const configs: GeneratedConfig[] = useMemo(
    () => (open ? generateAllConfigs(profile, precisionMap, target) : []),
    [open, profile, precisionMap, target],
  );
  const active = configs.find((c) => c.runtime === tab) ?? configs[0];
  const budget = useMemo(
    () => (open ? computeBudget(profile, precisionMap, target) : null),
    [open, profile, precisionMap, target],
  );

  const highlighted = useMemo(
    () => (active ? highlightPython(active.code) : ""),
    [active],
  );

  if (!open || !active || !budget) return null;

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(active.code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  const download = () => {
    const blob = new Blob([active.code], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = active.filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label="Export quantization config"
      onClick={onClose}
    >
      <div
        className="flex max-h-[88vh] w-full max-w-4xl flex-col overflow-hidden rounded-xl border border-slate-700 bg-slate-900 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2 border-b border-slate-800 px-4 py-3">
          <FileCode2 className="size-4 text-emerald-400" aria-hidden />
          <div className="min-w-0 flex-1">
            <h2 className="text-[13px] font-semibold text-slate-100">
              Export Quantization Config
            </h2>
            <p className="truncate font-mono text-[10px] text-slate-500">
              {profile.modelName} / {target.id} / flash {fmtBytes(budget.totalFlashBytes)} / peak
              sram {fmtBytes(budget.peakSramBytes)} / {fmtDb(budget.networkSqnrDb)}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-slate-500 transition-colors hover:bg-slate-800 hover:text-slate-200"
            aria-label="Close exporter"
          >
            <X className="size-4" aria-hidden />
          </button>
        </div>

        <div className="flex items-center gap-1 border-b border-slate-800 px-4 pt-2">
          {TABS.map((t) => (
            <button
              key={t.runtime}
              type="button"
              onClick={() => setTab(t.runtime)}
              className={`rounded-t-md border-b-2 px-3 py-1.5 text-[11px] font-medium transition-colors ${
                tab === t.runtime
                  ? "border-cyan-400 text-cyan-300"
                  : "border-transparent text-slate-500 hover:text-slate-300"
              }`}
            >
              {t.label}
              <span className="ml-1.5 font-mono text-[9px] text-slate-600">{t.hint}</span>
            </button>
          ))}
        </div>

        <div className="min-h-0 flex-1 overflow-auto bg-slate-950">
          <pre className="p-4 font-mono text-[11px] leading-relaxed text-slate-300">
            <code
              // Highlighted output is fully escaped before span injection.
              dangerouslySetInnerHTML={{ __html: highlighted }}
            />
          </pre>
        </div>

        <div className="flex items-center gap-2 border-t border-slate-800 px-4 py-2.5">
          <span className="mr-auto font-mono text-[10px] text-slate-500">
            {active.filename}
          </span>
          <button
            type="button"
            onClick={copy}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[11px] font-semibold transition-colors ${
              copied
                ? "bg-emerald-600 text-slate-950"
                : "bg-cyan-600 text-slate-950 hover:bg-cyan-500"
            }`}
          >
            {copied ? <Check className="size-3.5" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
            {copied ? "Copied" : "Copy"}
          </button>
          <button
            type="button"
            onClick={download}
            className="flex items-center gap-1.5 rounded-md border border-slate-700 px-3 py-1.5 text-[11px] font-medium text-slate-300 transition-colors hover:border-slate-500"
          >
            <Download className="size-3.5" aria-hidden />
            Download
          </button>
        </div>
      </div>
    </div>
  );
}
