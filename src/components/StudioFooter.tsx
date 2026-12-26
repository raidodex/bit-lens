"use client";

import { BitLensLogo, RaidoMark } from "@/components/BitLensLogo";
import { ArrowUpRight } from "lucide-react";

export function StudioFooter() {
  return (
    <footer className="border-t border-[#161f36] bg-[#04060c]">
      <div className="mx-auto flex max-w-[1520px] flex-col gap-6 px-4 py-10 sm:px-6 md:flex-row md:items-center md:justify-between">
        <div className="flex items-start gap-3">
          <span className="mt-0.5 flex h-8 w-14 shrink-0 items-center justify-center gap-1.5 rounded-lg border border-[#243252] bg-[#0b1020] px-2">
            <BitLensLogo className="size-4" />
            <span className="h-3.5 w-px bg-[#243252]" aria-hidden="true" />
            <RaidoMark className="h-2.5 w-4 text-[#cbbdf8]" />
          </span>
          <div>
            <div className="flex flex-col gap-0.5 sm:flex-row sm:items-center sm:gap-2 font-display text-sm font-bold tracking-wide text-[#f2f5fc]">
              <span>Built by Raido Dex</span>
              <span className="font-mono text-[10px] font-normal text-[#788aa8]">
                Lightweight software. Serious engineering.
              </span>
            </div>
            <p className="mt-1 font-mono text-[11px] text-[#788aa8]">
              BitLens source code is MIT-licensed. Raido Dex marks &amp; studio assets are
              proprietary.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <a
            href="https://raidodex.vercel.app"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 rounded-md border border-[#242042] bg-[#0c0a1a] px-3 py-1.5 text-[#cbbdf8] transition-colors hover:border-[#8b6eff]"
          >
            Raido Dex Studio
            <ArrowUpRight className="size-3" aria-hidden="true" />
          </a>
          <a
            href="https://omendeck.vercel.app"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 rounded-md border border-[#2a2216] bg-[#141009] px-3 py-1.5 text-[#ff9e2c] transition-colors hover:border-[#ff9e2c]/70"
          >
            OmenDeck
            <ArrowUpRight className="size-3" aria-hidden="true" />
          </a>
          <a
            href="https://getstreamlite.vercel.app"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 rounded-md border border-[#142d26] bg-[#091815] px-3 py-1.5 text-[#3ee6a8] transition-colors hover:border-[#3ee6a8]/70"
          >
            StreamLite
            <ArrowUpRight className="size-3" aria-hidden="true" />
          </a>
          <a
            href="https://github.com/raidodex/bit-lens"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 rounded-md border border-[#1e2a48] bg-[#0b101e] px-3 py-1.5 text-[#3fd8f0] transition-colors hover:border-[#3fd8f0]"
          >
            GitHub
            <ArrowUpRight className="size-3" aria-hidden="true" />
          </a>
        </div>
      </div>
    </footer>
  );
}
