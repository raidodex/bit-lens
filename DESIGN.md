# BitLens Studio Design System

## Identity & Visual World
- **Product:** BitLens (`bit-lens-v1.vercel.app`) — Optical Quantization & Silicon Memory Studio by Raido Dex.
- **Physical Scene:** Late-night embedded engineering workstation — high-contrast dark obsidian PCB surface (`#05070e`) with luminous optical cyan (`#3fd8f0`) quantization beams, signal mint (`#3ee6a8`) pass telemetry, violet (`#8b6eff`) `W4A8` mixed planes, amber (`#ff9e2c`) `W4A4` caution stairs, and rose (`#fb7185`) outlier clipping zones.

## Typography
- **Display:** `Archivo` (`600`, `700`, `800`) — tight architectural hardware headlines (`-0.03em` tracking).
- **Body & UI:** `Public Sans` (`400`, `500`, `600`, `700`) — clean control & explanation clarity.
- **Data & Code:** `JetBrains Mono` (`400`–`700`, `tabular-nums`) — `dB`, `KB/MB`, tensor shapes, CLI scripts, exported code.

## Surface Tokens
- `--background`: `#05070e` (micro-dot optical grid backdrop)
- `.bl-panel`: Elevated frosted obsidian container (`#0d1222` -> `#080b16`, `1px solid #1b2540`)
- `.bl-well`: Recessed plot & code surface (`#060913`, `1px solid #172038`)
- Semantic Accents: Cyan `#3fd8f0`, Mint `#3ee6a8`, Amber `#ff9e2c`, Rose `#fb7185`, Violet `#8b6eff`

## Native Interaction Patterns
- `ConfigExporterModal` uses native `<dialog>` (`showModal()`) with `@starting-style` and `transition-behavior: allow-discrete`.
- Mobile menu uses native `[popover="auto"]`.
- `BitLensHero` canvas sweep honors `prefers-reduced-motion` and exposes an explicit `Pause Sweep` / `Resume Sweep` control.
