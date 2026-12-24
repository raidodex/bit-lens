import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Static export for Vercel / GitHub Pages hosting of bitlens-studio.
  // The studio is zero-backend: everything computes client-side from the
  // profile JSON, so `next build` emits a fully static `out/` directory.
  output: "export",
  // Hide the dev-mode "N" watermark: it overlaps the histogram canvases.
  devIndicators: false,
  typescript: {
    ignoreBuildErrors: false,
  },
  reactStrictMode: false,
};

export default nextConfig;
