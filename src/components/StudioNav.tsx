"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, ArrowDown, Menu } from "lucide-react";
import { BitLensLogo, RaidoMark } from "@/components/BitLensLogo";

const NAV_ITEMS = [
  { id: "hero", label: "Overview" },
  { id: "studio", label: "Workbench" },
  { id: "pipeline", label: "Pipeline" },
  { id: "targets", label: "Targets" },
];

export function StudioNav() {
  const [activeId, setActiveId] = useState("hero");
  const manualLockUntilRef = useRef(0);

  useEffect(() => {
    let raf = 0;

    const computeActive = () => {
      if (Date.now() < manualLockUntilRef.current) return;

      const sections = NAV_ITEMS.map((item) => document.getElementById(item.id)).filter(
        (el): el is HTMLElement => Boolean(el),
      );
      if (!sections.length) return;

      // Measure overlap with the upper-half reading band below the 56px sticky header.
      const bandTop = 64;
      const bandBottom = Math.max(bandTop + 160, Math.round(window.innerHeight * 0.52));

      let bestId = sections[0].id;
      let bestOverlap = -1;

      for (const s of sections) {
        const r = s.getBoundingClientRect();
        const overlap = Math.max(0, Math.min(r.bottom, bandBottom) - Math.max(r.top, bandTop));
        if (overlap > bestOverlap) {
          bestOverlap = overlap;
          bestId = s.id;
        }
      }

      // When scrolled to the very bottom and Targets is squarely in the upper half, highlight Targets.
      const atBottom =
        window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 16;
      const targetsEl = document.getElementById("targets");
      if (atBottom && targetsEl && targetsEl.getBoundingClientRect().top <= window.innerHeight * 0.55) {
        bestId = "targets";
      } else if (bestOverlap === 0) {
        const probeY = bandTop + 120;
        for (const s of sections) {
          if (s.getBoundingClientRect().top <= probeY) bestId = s.id;
        }
      }

      setActiveId((prev) => (prev === bestId ? prev : bestId));
    };

    const onScroll = () => {
      if (raf) return;
      raf = window.requestAnimationFrame(() => {
        raf = 0;
        computeActive();
      });
    };

    computeActive();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
      if (raf) window.cancelAnimationFrame(raf);
    };
  }, []);

  const selectNav = (id: string) => {
    manualLockUntilRef.current = Date.now() + 900;
    setActiveId(id);
  };

  return (
    <header className="sticky top-0 z-50 border-b border-[#19233c] bg-[#05070e]/85 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-[1520px] items-center justify-between gap-4 px-4 sm:px-6">
        <a
          href="#hero"
          onClick={() => selectNav("hero")}
          className="group flex items-center gap-2.5 text-[#f2f5fc] transition-colors hover:text-[#c7e2ff]"
        >
          <span className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#243252] bg-[#070b15] transition-colors group-hover:border-[#7eb6ff]/70">
            <BitLensLogo className="size-5" />
          </span>
          <span className="font-display text-sm font-extrabold tracking-[0.14em]">
            BITLENS
          </span>
          <span className="rounded border border-[#243252] bg-[#0a0f1c] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#8ea0c2]">
            v1.0.0
          </span>
        </a>

        <nav aria-label="Primary" className="hidden items-center gap-1 md:flex">
          {NAV_ITEMS.map((item) => {
            const active = activeId === item.id;
            return (
              <a
                key={item.id}
                href={`#${item.id}`}
                onClick={() => selectNav(item.id)}
                aria-current={active ? "page" : undefined}
                className={`relative rounded-md px-3 py-1.5 font-mono text-xs transition-colors ${
                  active
                    ? "bg-[#111930] text-[#3fd8f0]"
                    : "text-[#99aac8] hover:bg-[#0d1326] hover:text-[#f2f5fc]"
                }`}
              >
                {item.label}
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-3 -bottom-[9px] h-[2px] rounded-full bg-[#3fd8f0]"
                  />
                )}
              </a>
            );
          })}
        </nav>

        <div className="flex items-center gap-2">
          <a
            href="https://raidodex.vercel.app"
            target="_blank"
            rel="noopener noreferrer"
            className="hidden items-center gap-1.5 rounded-md border border-[#2c2352] bg-[#0e0b1f]/90 px-2.5 py-1 font-mono text-[11px] font-medium text-[#cbbdf8] transition-colors hover:border-[#8b6eff] hover:text-[#f2f5fc] lg:inline-flex"
          >
            <RaidoMark className="h-2.5 w-3.5" />
            <span>Raido Dex</span>
            <ArrowUpRight className="size-3" aria-hidden="true" />
          </a>
          <a
            href="https://omendeck.vercel.app"
            target="_blank"
            rel="noopener noreferrer"
            className="hidden items-center gap-1 rounded-md border border-[#2a2216] bg-[#141009]/80 px-2.5 py-1 font-mono text-[11px] font-medium text-[#ff9e2c] transition-colors hover:border-[#ff9e2c]/60 xl:inline-flex"
          >
            OmenDeck
            <ArrowUpRight className="size-3" aria-hidden="true" />
          </a>
          <a
            href="https://getstreamlite.vercel.app"
            target="_blank"
            rel="noopener noreferrer"
            className="hidden items-center gap-1 rounded-md border border-[#142d26] bg-[#091815]/80 px-2.5 py-1 font-mono text-[11px] font-medium text-[#3ee6a8] transition-colors hover:border-[#3ee6a8]/60 xl:inline-flex"
          >
            StreamLite
            <ArrowUpRight className="size-3" aria-hidden="true" />
          </a>
          <a
            href="https://github.com/raidodex/bit-lens"
            target="_blank"
            rel="noopener noreferrer"
            className="hidden items-center gap-1 rounded-md border border-[#1e2a48] bg-[#0b101e] px-2.5 py-1 font-mono text-[11px] font-medium text-[#b9c6df] transition-colors hover:border-[#3fd8f0]/60 hover:text-[#f2f5fc] sm:inline-flex"
          >
            GitHub
            <ArrowUpRight className="size-3" aria-hidden="true" />
          </a>
          <a
            href="#studio"
            className="inline-flex items-center gap-1.5 rounded-md border border-[#3fd8f0]/45 bg-[#091829] px-3 py-1.5 font-mono text-[11px] font-bold text-[#3fd8f0] transition-colors hover:bg-[#3fd8f0] hover:text-[#04101a]"
          >
            <span>Open Studio</span>
            <ArrowDown className="size-3" aria-hidden="true" />
          </a>

          <button
            type="button"
            popoverTarget="bitlens-mobile-menu"
            popoverTargetAction="toggle"
            className="inline-flex items-center justify-center rounded-md border border-[#1e2a48] bg-[#0b101e] p-1.5 text-[#b9c6df] hover:border-[#3fd8f0]/60 md:hidden"
            aria-label="Open navigation menu"
          >
            <Menu className="size-4" aria-hidden="true" />
          </button>
          <ul
            id="bitlens-mobile-menu"
            popover="auto"
            className="m-0 ml-auto mt-16 mr-4 w-56 rounded-xl border border-[#1e2a48] bg-[#0a0f1d] p-2 text-[#f2f5fc] shadow-2xl"
          >
            {NAV_ITEMS.map((item) => (
              <li key={item.id}>
                <a
                  href={`#${item.id}`}
                  onClick={() => {
                    selectNav(item.id);
                    const pop = document.getElementById("bitlens-mobile-menu") as
                      | (HTMLElement & { hidePopover?: () => void })
                      | null;
                    pop?.hidePopover?.();
                  }}
                  className="block rounded-md px-3 py-2 font-mono text-xs text-[#c7d3eb] hover:bg-[#121a30] hover:text-[#3fd8f0]"
                >
                  {item.label}
                </a>
              </li>
            ))}
            <li className="my-1 border-t border-[#19233c]" />
            <li>
              <a
                href="https://raidodex.vercel.app"
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center justify-between rounded-md px-3 py-2 font-mono text-xs text-[#b5a7eb] hover:bg-[#121a30]"
              >
                Raido Dex Studio
                <ArrowUpRight className="size-3" aria-hidden="true" />
              </a>
            </li>
            <li>
              <a
                href="https://github.com/raidodex/bit-lens"
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center justify-between rounded-md px-3 py-2 font-mono text-xs text-[#3fd8f0] hover:bg-[#121a30]"
              >
                GitHub Repo
                <ArrowUpRight className="size-3" aria-hidden="true" />
              </a>
            </li>
          </ul>
        </div>
      </div>
    </header>
  );
}
