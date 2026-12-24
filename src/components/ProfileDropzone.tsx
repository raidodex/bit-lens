"use client";

/**
 * Drag-and-drop `.bitlens.json` loader + preloaded demo model switcher.
 *
 * The control itself renders in the sticky header; the drop target is the
 * whole window so engineers can fling a profile file anywhere onto the
 * studio. Files are validated against the schema before loading and
 * rejections surface as inline error toasts.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { PRELOADED_MODELS } from "@/data/preloaded-profiles";
import { parseBitLensProfile, type BitLensProfile } from "@/types/bitlens-schema";

import { FileUp, FolderOpen, RefreshCw } from "lucide-react";

interface ProfileDropzoneProps {
  activeModelId: string;
  profileName: string;
  onSelectModel: (id: string) => void;
  onLoadProfile: (profile: BitLensProfile, fileName: string) => void;
  onError: (message: string) => void;
}

export function ProfileDropzone({
  activeModelId,
  profileName,
  onSelectModel,
  onLoadProfile,
  onError,
}: ProfileDropzoneProps) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(
    (file: File) => {
      if (!file.name.endsWith(".json") && !file.name.endsWith(".bitlens.json")) {
        onError(`"${file.name}" is not a .bitlens.json profile.`);
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const raw: unknown = JSON.parse(String(reader.result));
          const result = parseBitLensProfile(raw);
          if (!result.ok || !result.profile) {
            onError(result.error ?? "The profile could not be parsed.");
            return;
          }
          onLoadProfile(result.profile, file.name);
        } catch (err) {
          onError(`JSON parse error: ${err instanceof Error ? err.message : "unknown"}`);
        }
      };
      reader.onerror = () => onError("The file could not be read.");
      reader.readAsText(file);
    },
    [onError, onLoadProfile],
  );

  useEffect(() => {
    const onDragOver = (e: DragEvent) => {
      e.preventDefault();
      if (e.dataTransfer?.types.includes("Files")) setDragging(true);
    };
    const onDragLeave = (e: DragEvent) => {
      if (e.relatedTarget === null) setDragging(false);
    };
    const onDrop = (e: DragEvent) => {
      e.preventDefault();
      setDragging(false);
      const file = e.dataTransfer?.files?.[0];
      if (file) handleFile(file);
    };
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, [handleFile]);

  return (
    <div className="flex items-center gap-2">
      <label className="group relative flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 transition-colors hover:border-cyan-600 hover:text-cyan-300 cursor-pointer">
        <FolderOpen className="size-3.5 text-slate-400 group-hover:text-cyan-400" aria-hidden />
        <span className="max-w-44 truncate font-mono" title={profileName}>
          {profileName}
        </span>
        <RefreshCw className="size-3 text-slate-600" aria-hidden />
        <select
          value={activeModelId}
          onChange={(e) => onSelectModel(e.target.value)}
          className="absolute inset-0 cursor-pointer appearance-none opacity-0"
          aria-label="Switch preloaded model"
        >
          {PRELOADED_MODELS.map((model) => (
            <option key={model.id} value={model.id}>
              {model.label}
            </option>
          ))}
          <option value="__custom" disabled>
            Custom profile (drop a file)
          </option>
        </select>
      </label>

      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        className="flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] font-medium text-slate-300 transition-colors hover:border-cyan-600 hover:text-cyan-300"
      >
        <FileUp className="size-3.5" aria-hidden />
        Load
      </button>
      <input
        ref={inputRef}
        type="file"
        accept=".json,application/json"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) handleFile(file);
          e.target.value = "";
        }}
      />

      {dragging && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-sm">
          <div className="flex flex-col items-center gap-3 rounded-xl border-2 border-dashed border-cyan-500 bg-slate-900/90 px-16 py-12">
            <FileUp className="size-10 text-cyan-400" aria-hidden />
            <p className="text-sm font-semibold text-cyan-200">Drop .bitlens.json to load</p>
            <p className="text-[11px] text-slate-400">
              Profiles exported by <code className="font-mono">bitlens profile --export</code>
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
