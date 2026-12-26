import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import ts from "typescript";

const root = process.cwd();
const outDir = path.join(root, ".test-dist");
fs.rmSync(outDir, { recursive: true, force: true });

const files = [
  "src/types/bitlens-schema.ts",
  "src/data/hardware-targets.ts",
  "src/data/preloaded-profiles.ts",
  "src/lib/budget-calculator.ts",
  "src/lib/pareto-optimizer.ts",
  "src/lib/config-generators.ts",
  "src/lib/upload-validation.ts",
  "tests/studio-lib.test.ts",
  "tests/order12-regressions.test.ts",
].map((rel) => path.join(root, rel));

const compilerOptions = {
  target: ts.ScriptTarget.ES2020,
  module: ts.ModuleKind.CommonJS,
  moduleResolution: ts.ModuleResolutionKind.Node10,
  esModuleInterop: true,
  strict: true,
  noImplicitAny: false,
  skipLibCheck: true,
  baseUrl: root,
  paths: { "@/*": ["src/*"] },
  outDir,
  rootDir: root,
};

const program = ts.createProgram(files, compilerOptions);
const emitRes = program.emit();
const diags = ts.getPreEmitDiagnostics(program).concat(emitRes.diagnostics);
if (diags.length > 0) {
  for (const d of diags) {
    console.error(ts.flattenDiagnosticMessageText(d.messageText, "\n"));
  }
  process.exit(1);
}

// Resolve `@/*` path aliases inside emitted CommonJS files so Node resolves local modules directly.
function rewriteImports(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      rewriteImports(full);
    } else if (entry.name.endsWith(".js")) {
      let src = fs.readFileSync(full, "utf8");
      if (src.includes('"@/')) {
        src = src.replace(/require\("@\/([^"]+)"\)/g, (_m, sub) => {
          const target = path.join(outDir, "src", sub);
          let rel = path.relative(path.dirname(full), target).replace(/\\/g, "/");
          if (!rel.startsWith(".")) rel = "./" + rel;
          return `require("${rel}")`;
        });
        fs.writeFileSync(full, src, "utf8");
      }
    }
  }
}

rewriteImports(outDir);
const testFiles = [
  path.join(outDir, "tests", "studio-lib.test.js"),
  path.join(outDir, "tests", "order12-regressions.test.js"),
];
const res = spawnSync(process.execPath, ["--test", ...testFiles], { stdio: "inherit" });
fs.rmSync(outDir, { recursive: true, force: true });
process.exit(res.status ?? 1);
