/**
 * Client-side upload size and JSON validation helpers for `.bitlens.json` profiles.
 */

import { parseBitLensProfile, type ProfileParseResult } from "@/types/bitlens-schema";

/** Hard ceiling for uploaded `.bitlens.json` files (50 MiB). */
export const MAX_PROFILE_BYTES = 50 * 1024 * 1024;

export interface UploadFileMeta {
  name: string;
  size: number;
}

export function validateProfileFile(file: UploadFileMeta): string | null {
  if (file.size === 0) {
    return `${file.name}: file is empty (0 bytes).`;
  }
  if (file.size > MAX_PROFILE_BYTES) {
    const limitMb = Math.round(MAX_PROFILE_BYTES / (1024 * 1024));
    return `${file.name}: file exceeds the ${limitMb} MB client-side profile limit.`;
  }
  return null;
}

export function parseProfileJsonText(text: string): ProfileParseResult {
  if (!text || text.trim().length === 0) {
    return { ok: false, error: "File is empty." };
  }
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (err) {
    return { ok: false, error: `Invalid JSON: ${(err as Error).message}` };
  }
  return parseBitLensProfile(raw);
}
