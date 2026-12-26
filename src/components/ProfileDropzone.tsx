"use client";

/**
 * Drag-and-drop `.bitlens.json` loader + preloaded demo model switcher.
 *
 * The control itself renders in the sticky header; the drop target is the
 * whole window so engineers can fling a profile file anywhere onto the
 * studio. Files are validated against the schema before loading and
 * rejections surface as inline error toasts.
 */

import { useCallback, useEffect, useState, type RefObject } from "react";
import { PRELOADED_MODELS } from "@/data/preloaded-profiles";
import { parseProfileJsonText, validateProfileFile } from "@/lib/upload-validation";
import type { BitLensProfile } from "@/types/bitlens-schema";

import { FileUp, FolderOpen, RefreshCw } from "lucide-react";

interface ProfileDropzoneProps {
  activeModelId: string;
  profileName: string;
  onSelectModel: (id: string) => void;
  onLoadProfile: (profile: BitLensProfile, fileName: string) => void;
  onError: (message: string) => void;
  fileInputRef: RefObject<HTMLInputElement | null>;
}

export function ProfileDropzone({
  activeModelId,
  profileName,
  onSelectModel,
  onLoadProfile,
  onError,
  fileInputRef,
}: ProfileDropzoneProps) {
  const [dragging, setDragging] = useState(false);

  const handleFile = useCallback(
    (file: File) => {
      if (!file.name.endsWith(".json") && !file.name.endsWith(".bitlens.json")) {
        onError(`"${file.name}" is not a .bitlens.json profile.`);
        return;
      }
      const sizeErr = validateProfileFile({ name: file.name, size: file.size });
      if (sizeErr) {
        onError(sizeErr);
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        const result = parseProfileJsonText(String(reader.result));
        if (!result.ok || !result.profile) {
          onError(result.error ?? "The profile could not be parsed.");
          return;
        }
        onLoadProfile(result.profile, file.name);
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
      <label className="group relative flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#223052] bg-[#070b15] px-2.5 py-1.5 text-[11px] font-medium text-[#dbe4f7] transition-colors hover:border-[#3fd8f0]/60 hover:text-[#3fd8f0]">
        <FolderOpen className="size-3.5 text-[#8ea0c2] group-hover:text-[#3fd8f0]" aria-hidden />
        <span className="max-w-44 truncate font-mono" title={profileName}>
          {profileName}
        </span>
        <RefreshCw className="size-3 text-[#788aa8]" aria-hidden />
        <select
          value={activeModelId}
          onChange={(e) => onSelectModel(e.target.value)}
          className="absolute inset-0 cursor-pointer appearance-none opacity-0"
          aria-label="Switch preloaded reference benchmark model (synthesized statistics via bitlens.quant_math)"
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
        onClick={() => fileInputRef.current?.click()}
        className="flex items-center gap-1.5 rounded-lg border border-[#223052] bg-[#070b15] px-2.5 py-1.5 font-mono text-[11px] font-medium text-[#dbe4f7] transition-colors hover:border-[#3fd8f0]/60 hover:text-[#3fd8f0]"
      >
        <FileUp className="size-3.5" aria-hidden />
        Load
      </button>
      <input
        ref={fileInputRef}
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
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#04060d]/85 backdrop-blur-sm">
          <div className="flex flex-col items-center gap-3 rounded-2xl border-2 border-dashed border-[#3fd8f0] bg-[#0a0f1e]/95 px-16 py-12 shadow-2xl">
            <FileUp className="size-10 text-[#3fd8f0]" aria-hidden />
            <p className="font-display text-base font-bold text-[#f2f5fc]">
              Drop .bitlens.json to load
            </p>
            <p className="font-mono text-xs text-[#9fb0ce]">
              Profiles exported by <code>bitlens profile --export</code>
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
