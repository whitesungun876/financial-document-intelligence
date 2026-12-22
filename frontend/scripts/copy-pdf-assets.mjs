// PDF.js loads fonts, character maps and image decoders at run time. Serving them ourselves
// keeps the viewer working offline and tells no outside service which documents are opened.
import { cpSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

const source = dirname(createRequire(import.meta.url).resolve("pdfjs-dist/package.json"));
const target = join(import.meta.dirname, "..", "public", "pdfjs");

rmSync(target, { recursive: true, force: true });
for (const folder of ["cmaps", "iccs", "standard_fonts", "wasm"]) {
  cpSync(join(source, folder), join(target, folder), { recursive: true });
}
