// ai: The installed app (2026-10-01, a content-hashed PWA): lizard-web/app/, built from the rig's source pages
// ai: (lizard-web/index.html, send.html, recv.html) and the files they reach, on a scheme ported from another project:
// ai: build output, never edited by hand.
// ai:   1. crawl: from the three pages, every file a page or a shipped module names by a literal (an import specifier,
// ai:      new URL(..., import.meta.url), a fetched path; referrer-relative, or a bare name beside the referrer), comments
// ai:      left out so a path in one ships nothing; the codec's module (BUILT, liblizard/build.sh's output, RaptorQ and
// ai:      zstd inside) among them, or no app;
// ai:   2. copy: the pages to the root, their references re-pointed, and every other file under assets/ at its path under
// ai:      the project's root (assets/lizard-web/recv.mjs, assets/liblizard/sim/ob.mjs,
// ai:      assets/liblizard/bindings/wasm/dist/lizard-mt.wasm), so the modules' relative references hold as they are;
// ai:      into each page's head the manifest, the theme colour and the build;
// ai:   3. strip comments (strip.mjs; not the emscripten glue), then parse every module again (node --check);
// ai:   4. content-address assets/ (hash.mjs): name.<hash>.ext, every reference rewritten, in dependency order;
// ai:   5. the worker (service-worker.js, the template here): its cache name, its shell (the pages, the manifest, every
// ai:      asset) and the SHA-256 of every byte that ships;
// ai:   6. verify: every name a true hash, no original name left, every listed path present.
// ai: node lizard-web/pwa/build.mjs [out] (from anywhere; out relative to lizard-web/, app by default). About a second.
import { readFileSync, writeFileSync, mkdirSync, rmSync, existsSync, statSync, copyFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { dirname, join, posix, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { strip } from "./strip.mjs";
import { hashTree, verifyTree, findTokens, walk } from "./hash.mjs";

// ai: ROOT: the project's root, which every source path below is relative to and assets/ mirrors.
const HERE = dirname(fileURLToPath(import.meta.url)), WEB = resolve(HERE, ".."), ROOT = resolve(WEB, "..");
const OUT = resolve(WEB, process.argv[2] ?? "app");
const PAGES = ["lizard-web/index.html", "lizard-web/send.html", "lizard-web/recv.html"];
// ai: what ships: the pages' own kinds of file and the codec's wasm (.safetensors: the LDPC stop nets of the archived
// ai: WebGPU decoder, which no page names today)
const SHIP = new Set([".html", ".css", ".mjs", ".js", ".svg", ".wasm", ".safetensors", ".json", ".woff2"]);
const SCAN = new Set([".html", ".css", ".mjs", ".js", ".svg"]);
// ai: emscripten's output (-O3): no comments, and its own string literals are the bare names it loads (lizard.wasm,
// ai: lizard-media.wasm, lizard-mt.wasm)
const GLUE = new Set(["liblizard/bindings/wasm/dist/lizard.mjs", "liblizard/bindings/wasm/dist/lizard-media.mjs", "liblizard/bindings/wasm/dist/lizard-mt.mjs"]);
// ai: The threaded module's glue starts each thread's worker from its own file, new URL("lizard-mt.mjs", import.meta.url):
// ai: a module naming itself, which no content address can hold (its name would be its own bytes'). The copy shipped
// ai: names itself by import.meta.url, the same URL, so the reference is gone before the hash.
const SELF = { "liblizard/bindings/wasm/dist/lizard-mt.mjs": ['new URL("lizard-mt.mjs",import.meta.url)', "new URL(import.meta.url)"] };
// ai: liblizard/build.sh's output, built and not in git: the crawl drops a name whose file is not there, so before
// ai: 2026-10-04 an app was built without the codec and the fountain where they were not built. Each must ship: the
// ai: path the tree imports the codec by (build/ob.mjs) and the module it names, the fountain and zstd inside since
// ai: 2026-10-25. The library's WebAssembly 1.0 fallback (dist/lizard-mvp.mjs) is its loader's (bindings/wasm/index.mjs),
// ai: which no page imports: the app is SIMD-only. The file camera's module (dist/lizard-media.mjs, FFmpeg's reader;
// ai: since 2026-11-07), reached by the receiver's media worker. The threaded module (dist/lizard-mt.mjs, since
// ai: 2026-11-25), the receiver's engine, reached by its engine worker.
const BUILT = { "liblizard/build/ob.mjs": "liblizard/build.sh", "liblizard/build/format.mjs": "liblizard/build.sh", "liblizard/build/blocks.js": "liblizard/build.sh", "liblizard/bindings/wasm/dist/lizard.mjs": "liblizard/build.sh", "liblizard/bindings/wasm/dist/lizard.wasm": "liblizard/build.sh",
  "liblizard/bindings/wasm/dist/lizard-mt.mjs": "liblizard/build.sh", "liblizard/bindings/wasm/dist/lizard-mt.wasm": "liblizard/build.sh",
  "liblizard/bindings/wasm/dist/lizard-media.mjs": "liblizard/build.sh", "liblizard/bindings/wasm/dist/lizard-media.wasm": "liblizard/build.sh" };
const fail = (msg) => { console.error(`build: ${msg}`); process.exit(1); };
const isFile = (p) => { try { return statSync(p).isFile(); } catch { return false; } };

// --- 1. crawl -----------------------------------------------------------------------
// ai: A token's file in the source tree, by the bases hash.mjs takes in the built one (referrer-relative, a bare name
// ai: beside the referrer); a query or fragment is the page's, not the file's (Home's "recv.html?auto").
function sourceRef(rel, token) {
  const tok = token.split(/[?#]/)[0];
  if (!tok || /^[a-z][a-z0-9+.-]*:/i.test(tok) || tok.startsWith("/")) return null;
  const here = posix.dirname(rel) === "." ? "" : posix.dirname(rel), c = posix.normalize(posix.join(here, tok));
  return !c.startsWith("..") && SHIP.has(posix.extname(c)) && isFile(join(ROOT, c)) ? c : null;
}
const shipped = new Set(), queue = [...PAGES];
while (queue.length) {
  const rel = queue.shift();
  if (shipped.has(rel)) continue;
  if (posix.extname(rel) === ".html" && !PAGES.includes(rel)) fail(`${rel} is named by a shipped file, and the app carries only ${PAGES.join(", ")}`);
  shipped.add(rel);
  const ext = posix.extname(rel);
  if (!SCAN.has(ext)) continue;
  let text = readFileSync(join(ROOT, rel), "utf8");
  if (SELF[rel]) text = text.split(SELF[rel][0]).join(SELF[rel][1]);
  if (!GLUE.has(rel)) try { text = strip(text, ext); } catch (e) { fail(`${rel}: ${e.message}`); }
  for (const t of findTokens(rel, text)) {
    const hit = sourceRef(rel, t.value);
    if (hit && !shipped.has(hit)) queue.push(hit);
  }
}
const unshipped = Object.keys(BUILT).filter((f) => !shipped.has(f)), unbuilt = unshipped.filter((f) => !isFile(join(ROOT, f)));
if (unbuilt.length) fail(`${unbuilt.join(", ")} not built: run ${[...new Set(unbuilt.map((f) => BUILT[f]))].join(" and ")} first (Emscripten; README.md, Building)`);
if (unshipped.length) fail(`${unshipped.join(", ")} named by no shipped file`);

// --- 2. copy ----------------------------------------------------------------------------
const unix = Math.floor(Date.now() / 1000), cacheName = `lizard-v${unix}`, built = new Date(unix * 1000).toISOString();
rmSync(OUT, { recursive: true, force: true });
for (const rel of shipped) {
  if (PAGES.includes(rel)) continue;
  mkdirSync(join(OUT, "assets", posix.dirname(rel)), { recursive: true });
  if (!SELF[rel]) { copyFileSync(join(ROOT, rel), join(OUT, "assets", rel)); continue; }
  const text = readFileSync(join(ROOT, rel), "utf8"), [from, to] = SELF[rel];
  if (text.split(from).length !== 2) fail(`${rel}: "${from}" is not there exactly once (emscripten's glue changed: see SELF)`);
  writeFileSync(join(OUT, "assets", rel), text.replace(from, to));
}
const HEAD = `<link rel="manifest" href="manifest.webmanifest"><meta name="theme-color" content="#ffffff"><meta name="lizard-build" content="${built} ${cacheName}">`;
for (const rel of PAGES) {
  let html = readFileSync(join(ROOT, rel), "utf8");
  // ai: from the end, so the recorded offsets hold: a reference to a shipped file other than a page goes under assets/
  const hits = findTokens(rel, html).map((t) => ({ ...t, target: sourceRef(rel, t.value) })).filter((t) => t.target && !PAGES.includes(t.target));
  for (const t of hits.sort((a, b) => b.start - a.start)) html = html.slice(0, t.start) + `assets/${t.target}${t.value.slice(t.value.split(/[?#]/)[0].length)}` + html.slice(t.end);
  if (!html.includes("</title>")) fail(`${rel} has no <title> to put the app's head after`);
  html = html.replace("</title>", `</title>${HEAD}`);
  writeFileSync(join(OUT, posix.basename(rel)), html);
}
copyFileSync(join(HERE, "manifest.webmanifest"), join(OUT, "manifest.webmanifest"));

// --- 3. strip ---------------------------------------------------------------------------------
let before = 0, after = 0;
for (const rel of walk(OUT)) {
  const ext = posix.extname(rel);
  if (!SCAN.has(ext) || GLUE.has(rel.replace(/^assets\//, ""))) continue;
  const src = readFileSync(join(OUT, rel), "utf8");
  let out;
  try { out = strip(src, ext); } catch (e) { fail(`${rel}: ${e.message}`); }
  before += Buffer.byteLength(src); after += Buffer.byteLength(out);
  writeFileSync(join(OUT, rel), out);
}
// ai: the stripper's one judgement is regex against division; a module it misjudged no longer parses
const broken = walk(OUT).filter((rel) => /\.(mjs|js)$/.test(rel)).filter((rel) => spawnSync(process.execPath, ["--check", join(OUT, rel)], { encoding: "utf8" }).status !== 0);
if (broken.length) fail(`a stripped module no longer parses: ${broken.join(", ")}`);

// --- 4. hash ----------------------------------------------------------------------------------
let renamed;
try { ({ renamed } = hashTree(OUT)); } catch (e) { fail(e.message); }

// --- 5. the worker ------------------------------------------------------------------------------
const sha = (rel) => createHash("sha256").update(readFileSync(join(OUT, rel))).digest("hex");
const pages = ["./", "./index.html", "./send.html", "./recv.html"];
const assets = ["./manifest.webmanifest", ...walk(OUT).filter((f) => f.startsWith("assets/")).sort().map((f) => `./${f}`)];
const fileOf = (p) => (p === "./" ? "index.html" : p.slice(2));
const list = (paths) => `[\n${paths.map((p) => `  "${p}",`).join("\n")}\n]`;
let sw = strip(readFileSync(join(HERE, "service-worker.js"), "utf8"), ".js");
const fill = [
  ["const CACHE_NAME = `${CACHE_PREFIX}v0`;", `const CACHE_NAME = \`\${CACHE_PREFIX}v${unix}\`;`],
  ["const SHELL_PAGE_URLS = [];", `const SHELL_PAGE_URLS = ${list(pages)};`],
  ["const SHELL_ASSET_URLS = [];", `const SHELL_ASSET_URLS = ${list(assets)};`],
  ["const SHELL_HASHES = {};", `const SHELL_HASHES = {\n${[...pages, ...assets].map((p) => `  "${p}": "${sha(fileOf(p))}",`).join("\n")}\n};`],
];
for (const [mark, line] of fill) {
  if (sw.split(mark).length !== 2) fail(`service-worker.js: "${mark}" is not there exactly once`);
  sw = sw.replace(mark, () => line);
}
writeFileSync(join(OUT, "service-worker.js"), sw);
// ai: Cloudflare Pages' headers (2026-10-03, the app deployed there as a static folder): every answer cross-origin
// ai: isolated (2026-11-25: COOP same-origin, COEP require-corp, so a page and its workers have SharedArrayBuffer for the
// ai: threaded module; the app loads nothing from another origin), the service worker's copies keeping them (it stores
// ai: a response's headers with its bytes); the content-addressed assets kept a year without asking again (a name is its
// ai: bytes); the pages, the manifest and the worker left to Pages' default, revalidated on every load. Pages reads the
// ai: file and does not serve it, and nothing loads it, so it is outside the worker's shell. Other hosts ignore it.
writeFileSync(join(OUT, "_headers"), "/*\n  Cross-Origin-Opener-Policy: same-origin\n  Cross-Origin-Embedder-Policy: require-corp\n/assets/*\n  Cache-Control: public, max-age=31536000, immutable\n");
// ai: The licenses the app ships under, one text beside the pages, outside the worker's shell as _headers is: its wasm
// ai: carries the codec, RaptorQ (the project's own, src/rq.c), BLAKE3 and Zstandard (BSD 3-Clause, which asks for its
// ai: notice with a binary),
// ai: the file camera's wasm FFmpeg (LGPL, its text headed with its source and configuration) and zlib, and the build
// ai: strips every comment.
const NOTICES = [["", "LICENSE"], ["", "NOTICE"],
  ["Zstandard (liblizard/vendor/zstd), under its BSD 3-Clause option", "liblizard/vendor/zstd/LICENSE"],
  ["RaptorQ's constants (liblizard/src/rq_tables.h), from RFC 6330, under the Simplified BSD License of the IETF Trust's Legal Provisions", "liblizard/src/rq_tables.LICENSE"],
  ["BLAKE3 (liblizard/vendor/blake3), under its Apache License 2.0 option", "liblizard/vendor/blake3/LICENSE_A2"],
  ["", "liblizard/build/ffmpeg/wasm/licenses/ffmpeg.txt"], ["", "liblizard/build/ffmpeg/wasm/licenses/zlib.txt"],
  ["Inter (liblizard/vendor/fonts/inter), under the SIL Open Font License 1.1", "liblizard/vendor/fonts/inter/LICENSE.txt"],
  ["JetBrains Mono (liblizard/vendor/fonts/jetbrains-mono), under the SIL Open Font License 1.1", "liblizard/vendor/fonts/jetbrains-mono/OFL.txt"]];
writeFileSync(join(OUT, "LICENSES.txt"), NOTICES.map(([t, f]) => (t ? `${t}\n\n` : "") + readFileSync(join(ROOT, f), "utf8").trimEnd()).join(`\n\n${"-".repeat(78)}\n\n`) + "\n");

// --- 6. verify ------------------------------------------------------------------------------------
const problems = verifyTree(OUT);
for (const p of [...pages, ...assets]) if (!existsSync(join(OUT, fileOf(p)))) problems.push(`listed, not there: ${p}`);
if (problems.length) { for (const p of problems) console.error(`  ${p}`); fail(`${problems.length} problem(s) in ${OUT}`); }
const bytes = walk(OUT).reduce((s, f) => s + statSync(join(OUT, f)).size, 0);
console.log(`built ${posix.relative(ROOT, OUT) || OUT}: ${pages.length - 1} pages and ${assets.length} shell files (${renamed.size} content-addressed), ${(bytes / 1e6).toFixed(2)} MB; comments ${((before - after) / 1e3).toFixed(0)} KB of ${(before / 1e3).toFixed(0)} KB; ${cacheName}, ${built}`);
