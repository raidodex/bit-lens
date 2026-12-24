import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "BitLens Studio - Chrome DevTools for Neural Network Quantization",
  description:
    "Zero-backend interactive quantization profiler: drag a .bitlens.json profile, toggle per-layer FP32/FP16/INT8/INT4, auto-fit MCU flash and SRAM budgets, and export torchao, ONNX Runtime and TFLite Micro configs.",
  keywords: [
    "quantization",
    "TinyML",
    "edge AI",
    "MCU",
    "SRAM",
    "flash budget",
    "SQNR",
    "mixed precision",
    "PyTorch",
    "ONNX",
    "TFLite Micro",
  ],
  authors: [{ name: "BitLens Contributors" }],
  openGraph: {
    title: "BitLens Studio",
    description:
      "Interactive per-layer quantization profiling for MCU and edge deployment.",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark" suppressHydrationWarning>
      <body
        className={`${geistSans.variable} ${geistMono.variable} antialiased bg-slate-950 text-slate-200`}
      >
        {children}
      </body>
    </html>
  );
}
