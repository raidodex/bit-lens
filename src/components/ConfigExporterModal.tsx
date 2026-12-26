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

import { useEffect, useMemo, useRef, useState } from "react";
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
  const [fileIndex, setFileIndex] = useState(0);
  const [copied, setCopied] = useState(false);
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) dlg.showModal();
    else if (!open && dlg.open) dlg.close();
  }, [open]);

  const configs: GeneratedConfig[] = useMemo(
    () => (open ? generateAllConfigs(profile, precisionMap, target) : []),
    [open, profile, precisionMap, target],
  );
  const active = configs.find((c) => c.runtime === tab) ?? configs[0];
  const allFiles = useMemo(() => {
    if (!active) return [];
    return [
      { filename: active.filename, language: active.language, code: active.code },
      ...(active.companionFiles ?? []),
    ];
  }, [active]);
  const selectedFile = allFiles[fileIndex] ?? allFiles[0];
  const budget = useMemo(
    () => (open ? computeBudget(profile, precisionMap, target) : null),
    [open, profile, precisionMap, target],
  );

  const highlighted = useMemo(
    () => (selectedFile ? highlightPython(selectedFile.code) : ""),
    [selectedFile],
  );

  const copy = async () => {
    if (!selectedFile) return;
    try {
      await navigator.clipboard.writeText(selectedFile.code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  const downloadFile = (file: { filename: string; code: string }) => {
    const blob = new Blob([file.code], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = file.filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const download = () => {
    if (!selectedFile) return;
    for (const file of allFiles) downloadFile(file);
  };

  return (
    <dialog
      ref={dialogRef}
      onClose={onClose}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose();
      }}
      className="bl-dialog m-auto max-h-[88vh] w-[min(92vw,56rem)] overflow-hidden rounded-2xl border border-[#243252] bg-[#0b101e] p-0 text-[#f2f5fc] shadow-2xl"
      aria-label="Export quantization config"
    >
      {active && budget && (
        <div className="flex max-h-[88vh] flex-col">
          <div className="flex items-center gap-2.5 border-b border-[#19233c] px-5 py-3.5">
            <FileCode2 className="size-4 text-[#3ee6a8]" aria-hidden />
            <div className="min-w-0 flex-1">
              <h2 className="font-display text-sm font-bold text-[#f2f5fc]">
                Export Quantization Config
              </h2>
              <p className="truncate font-mono text-[10px] text-[#8ea0c2]">
                {profile.modelName} / {target.id} / flash {fmtBytes(budget.totalFlashBytes)} / peak
                sram {fmtBytes(budget.peakSramBytes)} / {fmtDb(budget.networkSqnrDb)}
              </p>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="rounded-md p-1.5 text-[#8ea0c2] transition-colors hover:bg-[#141d35] hover:text-[#f2f5fc]"
              aria-label="Close exporter"
            >
              <X className="size-4" aria-hidden />
            </button>
          </div>

          <div className="flex items-center gap-1.5 border-b border-[#19233c] px-5 py-2">
            {TABS.map((t) => (
              <button
                key={t.runtime}
                type="button"
                onClick={() => {
                  setTab(t.runtime);
                  setFileIndex(0);
                }}
                className={`rounded-md border px-3 py-1 font-mono text-[11px] font-medium transition-colors ${
                  tab === t.runtime
                    ? "border-[#3fd8f0]/45 bg-[#3fd8f0]/10 text-[#3fd8f0]"
                    : "border-transparent text-[#8ea0c2] hover:bg-[#141d35] hover:text-[#f2f5fc]"
                }`}
              >
                {t.label}
                <span className="ml-1.5 text-[9.5px] text-[#7c8fb3]">{t.hint}</span>
              </button>
            ))}
          </div>

          {allFiles.length > 1 && (
            <div className="flex items-center gap-1.5 border-b border-[#19233c] bg-[#080d1a] px-5 py-1.5">
              {allFiles.map((f, idx) => (
                <button
                  key={f.filename}
                  type="button"
                  onClick={() => setFileIndex(idx)}
                  className={`rounded border px-2.5 py-0.5 font-mono text-[10.5px] transition-colors ${
                    idx === (fileIndex < allFiles.length ? fileIndex : 0)
                      ? "border-[#3ee6a8]/45 bg-[#09211c] text-[#3ee6a8]"
                      : "border-[#1d2842] text-[#8ea0c2] hover:text-[#f2f5fc]"
                  }`}
                >
                  {f.filename}
                </button>
              ))}
            </div>
          )}

          <div className="min-h-0 flex-1 overflow-auto bg-[#05070e]">
            <pre className="p-5 font-mono text-[11.5px] leading-relaxed text-[#dbe4f7]">
              <code
                // Highlighted output is fully escaped before span injection.
                dangerouslySetInnerHTML={{ __html: highlighted }}
              />
            </pre>
          </div>

          <div className="flex items-center gap-2 border-t border-[#19233c] bg-[#0b101e] px-5 py-3">
            <span className="mr-auto font-mono text-[10px] text-[#8ea0c2]">
              {selectedFile?.filename}
            </span>
            <button
              type="button"
              onClick={copy}
              className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-mono text-[11px] font-bold transition-colors ${
                copied
                  ? "bg-[#3ee6a8] text-[#041410]"
                  : "bg-[#3fd8f0] text-[#04101a] hover:bg-[#6ae3f6]"
              }`}
            >
              {copied ? <Check className="size-3.5" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
              {copied ? "Copied" : "Copy"}
            </button>
            <button
              type="button"
              onClick={download}
              className="flex items-center gap-1.5 rounded-lg border border-[#243252] bg-[#070b15] px-3.5 py-1.5 font-mono text-[11px] font-medium text-[#dbe4f7] transition-colors hover:border-[#3fd8f0]/60"
            >
              <Download className="size-3.5" aria-hidden />
              {allFiles.length > 1 ? "Download All" : "Download"}
            </button>
          </div>
        </div>
      )}
    </dialog>
  );
}
