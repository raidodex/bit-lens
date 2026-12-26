"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, ArrowDown, Menu } from "lucide-react";
import { BitLensLogo } from "@/components/BitLensLogo";

const NAV_ITEMS = [
  { id: "hero", label: "Overview" },
  { id: "studio", label: "Workbench" },
  { id: "pipeline", label: "Pipeline" },
  { id: "targets", label: "Targets" },
];

export function RaidoMark({ className = "size-4" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 1475 780"
      fill="currentColor"
      className={className}
      aria-hidden="true"
    >
      <path d="M1351.5,776.0 L1048.5,776.0 L551.0,296.5 L599.5,295.0 L759.5,449.0 L1132.5,448.0 C1139.7,446.7 1161.7,444.2 1175.5,440.0 C1189.3,435.8 1203.2,430.4 1215.5,423.0 C1227.8,415.6 1240.6,404.6 1249.0,395.5 C1257.4,386.4 1261.7,378.8 1266.0,368.5 C1270.3,358.2 1273.5,343.0 1275.0,333.5 C1276.5,324.0 1275.7,318.7 1275.0,311.5 C1274.3,304.3 1274.3,299.5 1271.0,290.5 C1267.7,281.5 1262.2,267.6 1255.0,257.5 C1247.8,247.4 1239.8,238.4 1227.5,230.0 C1215.2,221.6 1198.2,212.5 1181.5,207.0 C1164.8,201.5 1136.5,198.7 1127.5,197.0 L520.5,197.0 L317.0,0.5 L1129.5,0.0 C1138.8,1.2 1165.5,2.8 1185.5,7.0 C1205.5,11.2 1230.3,18.2 1249.5,25.0 C1268.7,31.8 1285.8,40.3 1300.5,48.0 C1315.2,55.7 1325.0,62.0 1337.5,71.0 C1350.0,80.0 1363.8,90.9 1375.5,102.0 C1387.2,113.1 1398.4,125.4 1408.0,137.5 C1417.6,149.6 1425.3,161.0 1433.0,174.5 C1440.7,188.0 1448.5,204.3 1454.0,218.5 C1459.5,232.7 1463.0,245.5 1466.0,259.5 C1469.0,273.5 1471.2,286.7 1472.0,302.5 C1472.8,318.3 1472.5,338.5 1471.0,354.5 C1469.5,370.5 1467.0,383.7 1463.0,398.5 C1459.0,413.3 1453.5,429.2 1447.0,443.5 C1440.5,457.8 1432.3,472.0 1424.0,484.5 C1415.7,497.0 1407.1,507.6 1397.0,518.5 C1386.9,529.4 1375.6,540.2 1363.5,550.0 C1351.4,559.8 1337.7,569.2 1324.5,577.0 C1311.3,584.8 1298.2,591.2 1284.5,597.0 C1270.8,602.8 1257.9,607.6 1242.5,612.0 C1227.1,616.4 1200.4,621.6 1192.0,623.5 Z" />
      <path d="M965.5,776.0 L780.5,776.0 L514.5,527.0 L267.5,776.0 L0.0,775.5 L470.5,294.0 Z" />
    </svg>
  );
}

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
            href="https://omendeck.vercel.app"
            target="_blank"
            rel="noopener noreferrer"
            className="hidden items-center gap-1 rounded-md border border-[#2a2216] bg-[#141009]/80 px-2.5 py-1 font-mono text-[11px] font-medium text-[#ff9e2c] transition-colors hover:border-[#ff9e2c]/60 lg:inline-flex"
          >
            OmenDeck
            <ArrowUpRight className="size-3" aria-hidden="true" />
          </a>
          <a
            href="https://getstreamlite.vercel.app"
            target="_blank"
            rel="noopener noreferrer"
            className="hidden items-center gap-1 rounded-md border border-[#142d26] bg-[#091815]/80 px-2.5 py-1 font-mono text-[11px] font-medium text-[#3ee6a8] transition-colors hover:border-[#3ee6a8]/60 lg:inline-flex"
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
