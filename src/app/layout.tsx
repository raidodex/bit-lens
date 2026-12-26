import type { Metadata, Viewport } from "next";
import { Archivo, Public_Sans, JetBrains_Mono } from "next/font/google";
import Script from "next/script";
import "./globals.css";

const archivo = Archivo({
  variable: "--font-display",
  subsets: ["latin"],
  weight: ["600", "700", "800"],
});

const publicSans = Public_Sans({
  variable: "--font-sans",
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-mono",
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
});

export const viewport: Viewport = {
  themeColor: "#05070e",
  colorScheme: "dark",
};

export const metadata: Metadata = {
  title: "BitLens | Neural Quantization & Silicon Memory Studio",
  description:
    "Profile PyTorch and ONNX models in one calibration pass. Inspect layer-by-layer SQNR, catch outlier collapse at INT8/INT4, auto-fit MCU Flash and SRAM budgets, and export torchao, ONNX Runtime, and TFLite Micro configs.",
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
    "Raido Dex",
  ],
  authors: [{ name: "Raido Dex", url: "https://raidodex.vercel.app" }],
  icons: {
    icon: [
      { url: "/favicon.svg?v=2", type: "image/svg+xml" },
      { url: "/favicon.ico?v=2", sizes: "32x32", type: "image/x-icon" },
    ],
    shortcut: [{ url: "/favicon.ico?v=2" }],
    apple: [{ url: "/apple-touch-icon.png?v=2", sizes: "180x180", type: "image/png" }],
  },
  openGraph: {
    title: "BitLens | Neural Quantization & Silicon Memory Studio",
    description:
      "Interactive per-layer quantization profiling for MCU and edge deployment by Raido Dex.",
    type: "website",
    url: "https://bit-lens-v1.vercel.app/",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark scroll-smooth" suppressHydrationWarning>
      <body
        className={`${archivo.variable} ${publicSans.variable} ${jetbrainsMono.variable} min-h-screen bg-[#05070e] font-sans text-[#f2f5fc] antialiased`}
      >
        {children}
        <Script id="vercel-analytics-init" strategy="afterInteractive">
          {`window.va = window.va || function () { (window.vaq = window.vaq || []).push(arguments); };`}
        </Script>
        <Script src="/_vercel/insights/script.js" strategy="afterInteractive" />
      </body>
    </html>
  );
}
