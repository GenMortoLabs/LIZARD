// ai: Does the sender page stand alone (2026-09-26)?
// ai: A plain static file server (no /api: every such request is answered 404 and logged) serves lizard/ to headless
// ai: Chrome, driven over the DevTools protocol (phone.mjs on a local port), its window 1920 x 1080. Six cases: the
// ai: test stream at 96 and at 64 sub-channels, 96 sub-channels carrying a 50,000-byte file chosen through the file input
// ai: (DOM.setFileInputFiles), and the test stream at the page's default with no preset (?payload=test&auto), which must
// ai: be 480 sub-channels (send.html #subch; until 2026-11-07 the page's auto, the library's pick for the room it measured),
// ai: then 272 sub-channels with two codes (&codes=2): the canvas 2:1, each half read on its own,
// ai: the right half's word the same and none of its ids the left's (no browser decodes two codes; the C here reads
// ai: each half as a native receiver would), and 480 sub-channels again, its density changed while it runs (below). The
// ai: canvas is read at its own pixels, so a format larger than the window reads the same. Each time the page's canvas is
// ai: read back as luma, padded with white as the page's surround is, and decoded by the C told nothing (sim/ob.mjs
// ai: LizardAny, its blocks judged from the light by blockJudge): the word must name the version painted (it states no rate), the blocks must verify, the state line
// ai: must say what is sent, and for the file one of the frames read must carry its session header, whose name, length and
// ai: BLAKE3 root (the C's receiving end's read, sim/ob.mjs Receiver) are the file's, or, for prose the page packs (the
// ai: C's pack, core/tx/pack.h), its packed stream's, received whole and unpacked by the C back to the prose. Then the server's log: no request under /api (the
// ai: sender posts no development log since 2026-10-22). Exit 1 on any failure. About 10 s; 21 s with ENC=gpu (SwiftShader).
// ai: The encoder (2026-09-29, gpu/encoder.mjs): plain, Chrome has no WebGPU adapter and the page's auto must fall back
// ai: to the wasm path and say why (#tx "encoder: wasm in the worker (WebGPU off: ...)"); ENC=gpu gives Chrome
// ai: SwiftShader's WebGPU and asks for the GPU encoder by name (&enc=gpu), and every case is then read off the GPU's
// ai: canvas (#cg) and #tx must name WebGPU. Two things about that canvas in headless Chrome (2026-09-29): with ANGLE on
// ai: SwiftShader's GL the first present loses the device ("A valid external Instance reference no longer exists", a
// ai: bare probe page the same), so the arm runs ANGLE on SwiftShader's Vulkan; and a WebGPU canvas keeps nothing after
// ai: it is presented (drawn later it reads transparent), so it is drawn into a 2D canvas inside an animation frame,
// ai: after the page's own tick in the same frame, on a frame in which the page presented (else the next one).
// ai: The sixth case (2026-09-29), in both arms, takes the two changes a running stream meets that the five above never
// ai: make: a re-pick and a new display rate. The code at 480 sub-channels is read once, then Density goes to 272 as a release of
// ai: the slider gives it (its change event; until 2026-11-07 a smaller viewport re-picked it under the page's auto):
// ai: send.mjs repick, which is the worker's respec and, under the GPU encoder, a new configuration made and
// ai: checked against the C while the frames already asked for present from the old one's slots, the old one released
// ai: after its last. The canvas is grabbed from the change on: every grab until the new version shows must read the old
// ai: version or the new with 0 bad (the frames in flight: AHEAD, 3, on wasm, up to two batches of 16 under
// ai: the GPU encoder; a GPU canvas with nothing presented for 120 animation frames, while the new configuration is made,
// ai: is counted, not judged), and the first frame at the new version (version 17, 272 sub-channels, n = 768, in the 128 ring) must read it, its blocks verified, 0 bad, off the arm's
// ai: canvas with the state line still sending, and its ids all above every id read before (send.mjs nextId: a re-pick
// ai: changes the blocks a frame, and ids counted from seq would come back as repeats). The page's report after it (#tx
// ai: and #nums, written together once a second, so a grab can hold the one from before the change) must name it in #nums
// ai: within 3 s, #tx's encoder line still the arm's: in the GPU arm WebGPU, so the check at the new picture passed and
// ai: nothing stopped. Then the display fps box is set to 30 as a script sets it (no change event, so the page keeps
// ai: nothing): the tick paces by it, and the page's report must say "of 30 asked" within 3 s, the same encoder, a frame
// ai: grabbed after it reading the version with 0 bad (the word states no rate since 2026-11-18; the box's rate was
// ai: restated into the border's word before).
// ai: Each wait is bounded (60 s for the re-pick, SwiftShader's compile and check at the new picture inside it; 30 s for
// ai: the rate), and how long each change took to reach the canvas is printed. The C's blind decoder missed a few clean
// ai: frames (2026-09-29, the C's own paint of the test stream, whole pixels in white: 8 of 2,000 at 208 sub-channels and 3 of
// ai: 1,000 at 480 sub-channels, each a false hold in the 32 ring, no word, no block, where a decoder told the version reads
// ai: every block; 0 of 8,000 such frames since the finder's hold at equal significance, 2026-10-04, and the 32 ring gone
// ai: since 2026-10-25, though 4 of 19,776 at 416 sub-channels on 1,296 px frames still read no word), which the case's
// ai: twenty-odd grabs could meet: a grab on the
// ai: way with no word is decoded told at the old and new versions, and read so it is printed as missed, not failed; a frame no decoder reads still fails. The first five
// ai: cases judge one grab each blind, a missed one read told and grabbed again (below).
// ai: Bundles (2026-10-16; the C's since 2026-11-25, sim/ob.mjs bundle over lizard.h liz_bundle_*): two files through the file input (one transfer, "check-send.bin and 1 more.tar")
// ai: and a folder of two, one in a subfolder, through the folder input (check-folder.tar), each case's header the
// ai: name, length and root of the tar the C lays out in node of the same files and times.
// ai: Spacing and Margin (2026-10-23, send.html's sliders; a gap slider from 2026-10-03): 480 sub-channels with one code at a
// ai: margin of 20; two codes again at spacings 4 and 44 (&spacing=), each canvas's
// ai: gap between the painted squares spacing - 4 modules within half a module and both halves read blind; then the
// ai: spacing moved to 8 while it runs (the slider's change event), grabbed until the canvas's gap is 4 (5 s at most),
// ai: both halves every block, 0 bad.
// ai:   node lizard-web/check_send.mjs            (from anywhere; APP=1 the built app, lizard-web/app)
// ai:   ENC=gpu node lizard-web/check_send.mjs
import { createServer } from "node:http";
import { spawn } from "node:child_process";
import { readFileSync, existsSync, statSync, mkdtempSync, mkdirSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { init as initOb, bundle, Lizard, LizardAny, blockJudge, streamMatches, idGet, ID_BYTES } from "../liblizard/sim/ob.mjs";
import { Sender, Receiver, ID_HEADER, PAYLOAD, BLOCK, blake3, hex, isControlId, idSbn, idPut } from "../liblizard/sim/ob.mjs";
import { N_FOR, NAME, SPAN, RING_DEFAULT, LIZARD_BITMAP, MODULES, OB_QUIET, blocksFor, subchOf, versionOf } from "../liblizard/sim/ob.mjs";
import { tabs, open, evaluate, navigate } from "./phone.mjs";

const ROOT = resolve(fileURLToPath(new URL("./..", import.meta.url))), PAD = 32, FPS = 24, FILE_BYTES = 50000, GRABS = 60, GPU = process.env.ENC === "gpu";
const MIME = { ".html": "text/html; charset=utf-8", ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".svg": "image/svg+xml", ".css": "text/css" };

// ai: The static server: files under lizard/, nothing else; every request logged as "METHOD path status".
const log = [];
const server = createServer((req, res) => {
  const p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  let file = normalize(join(ROOT, p)), status = 200;
  if (!file.startsWith(ROOT) || p.startsWith("/api/")) status = 404;
  else {
    if (existsSync(file) && statSync(file).isDirectory()) file = join(file, "index.html");
    if (!existsSync(file)) status = 404;
  }
  log.push(`${req.method} ${p} ${status}`);
  if (status !== 200) { res.writeHead(status); return res.end(); }
  // ai: cross-origin isolated, as the rig and the app serve the pages (SharedArrayBuffer for the threaded module)
  res.writeHead(200, { "content-type": MIME[extname(file)] ?? "application/octet-stream", "cache-control": "no-store", "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp" });
  res.end(readFileSync(file));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const HTTP = server.address().port, DEVTOOLS = 9300 + (process.pid % 300);

const scratch = mkdtempSync(join(tmpdir(), "lizard-send-")), filePath = join(scratch, "check-send.bin");
const fileBytes = new Uint8Array(FILE_BYTES);
for (let i = 0, v = 7; i < fileBytes.length; i++) { v = (Math.imul(v, 1103515245) + 12345) >>> 0; fileBytes[i] = v >>> 16; }
writeFileSync(filePath, fileBytes);
// ai: a file of four source blocks (the last 12,345 B), so the C's sending end makes its transfer on the threaded module's threads (send-worker.mjs Tx, 2026-11-25; a pool of workers, xfer-pool.mjs, from 2026-11-06):
// ai: every data block read is held to the serial sender's block of that id (the C's on the plain module, sim/ob.mjs Sender, under the page's seed)
const bigPath = join(scratch, "check-big.bin"), bigBytes = new Uint8Array(3 * 2 ** 24 + 12345);
for (let i = 0, v = 11; i < bigBytes.length; i++) { v = (Math.imul(v, 1103515245) + 12345) >>> 0; bigBytes[i] = v >>> 16; }
writeFileSync(bigPath, bigBytes);
// ai: prose, which the page packs (core/tx/pack.h, the default client's compression): its header is the packed stream's
const prosePath = join(scratch, "check-prose.txt"), proseBytes = new TextEncoder().encode(Array.from({ length: 40000 }, (_, i) => ["lizard ", "frame ", "block ", "the ", "ring ", "reads ", "a ", "\n"][(Math.imul(i + 1, 2654435761) >>> 13) % 8]).join(""));
writeFileSync(prosePath, proseBytes);
// ai: the bundles' files: a second one beside it, and a folder of the file and a text one level down
const twoPath = join(scratch, "check-two.txt"), dirPath = join(scratch, "check-folder");
writeFileSync(twoPath, "the second file\n");
mkdirSync(join(dirPath, "sub"), { recursive: true });
writeFileSync(join(dirPath, "a.bin"), fileBytes);
writeFileSync(join(dirPath, "sub", "b.txt"), "one level down\n");
await initOb();   // ai: the bundle is the C's, through the wasm
const entryOf = (path, disk) => ({ path, blob: new Blob([readFileSync(disk)]), mtime: Math.floor(statSync(disk).mtimeMs) / 1000 });
const BUNDLES = {
  files: { input: "#file", paths: [filePath, twoPath], made: bundle([entryOf("check-send.bin", filePath), entryOf("check-two.txt", twoPath)]) },
  folder: { input: "#folder", paths: [dirPath], made: bundle([entryOf("check-folder/a.bin", join(dirPath, "a.bin")), entryOf("check-folder/sub/b.txt", join(dirPath, "sub", "b.txt"))]) },
};
for (const b of Object.values(BUNDLES)) b.bytes = new Uint8Array(await b.made.blob.arrayBuffer());
const flags = GPU ? ["--enable-unsafe-webgpu", "--enable-unsafe-swiftshader", "--use-angle=vulkan", "--use-vulkan=swiftshader", "--enable-features=Vulkan"] : ["--disable-gpu", "--enable-unsafe-swiftshader"];
const chrome = spawn("google-chrome", ["--headless=new", "--no-sandbox", ...flags, `--remote-debugging-port=${DEVTOOLS}`, `--user-data-dir=${join(scratch, "profile")}`, "--window-size=1920,1080", "about:blank"], { stdio: "ignore", detached: true });
let cleaned = false;
const cleanup = () => { if (cleaned) return; cleaned = true; try { process.kill(-chrome.pid, "SIGKILL"); } catch {} server.close(); rmSync(scratch, { recursive: true, force: true }); };
// ai: A DevTools call that throws ends the run with its error; the detached Chrome and the scratch folder go with it.
process.on("exit", cleanup);

let s = null;
for (let t = 0; t < 50 && !s; t++) { try { const list = await tabs(DEVTOOLS); if (list.length) s = await open(list[0], DEVTOOLS); } catch { await new Promise((r) => setTimeout(r, 200)); } }
if (!s) { cleanup(); throw new Error("no DevTools session on the local Chrome"); }

const M = await initOb();
// ai: the threaded module for its unpack (engine.cpp lizw_unpack, core/tx/pack.h's), the packed prose read back
const MT = await (await import("../liblizard/bindings/wasm/dist/lizard-mt.mjs")).default();
function unpacked(bytes) {
  const p = MT._malloc(Math.max(1, bytes.length)), lp = MT._malloc(8);
  MT.HEAPU8.set(bytes, p);
  const q = MT._lizw_unpack(p, bytes.length, lp), n = new Float64Array(MT.wasmMemory.buffer)[lp >> 3];
  const out = q ? new Uint8Array(MT.wasmMemory.buffer).slice(q, q + n) : null;
  if (q) MT._free(q);
  MT._free(p); MT._free(lp);
  return out;
}
// ai: The receiver told nothing (sim/ob.mjs LizardAny: every ring, the word required, the picture the word names, to
// ai: the ladder's top), its blocks judged from the light (blockJudge): { got, seen, bad, test, judged, found, n, ring, fmt }
const blind = new LizardAny(), judge = blockJudge(blind.blockBytes - ID_BYTES);
function readBlind(img, W, H) {
  const r = blind.decode(img, W, H);
  return { ...judge.frame(r.ok, r.blocks), found: r.found, n: r.pictureN, ring: r.ring, fmt: r.fmt };
}

// ai: The page's canvas as luma (the rig's formula, src/acquire.c), with the #tx line that says what was painted. The
// ai: canvas shown: #c (2D) or the GPU encoder's #cg, read through a 2D canvas it is drawn into.
// ai: the column's block as the page draws it (ui.mjs details and detailsOf, 2026-11-07: the state line and figures
// ai: before): { name, end, spin, frac, ghost, rows: { label: value } }, null while hidden
const DT = `(() => { const el = document.getElementById("dt"); if (!el || el.hidden) return null; const rows = {}; for (const r of el.querySelectorAll(".dt-row")) rows[r.dataset.k] = r.lastElementChild.textContent; const m = el.querySelector(".meter>span"); return { name: el.querySelector(".nm")?.textContent ?? "", end: el.querySelector(".pc")?.textContent ?? "", spin: !!el.querySelector(".spin"), frac: m ? parseFloat(m.style.width) / 100 : null, ghost: el.classList.contains("ghost"), rows }; })()`;
const GRAB = `(async () => { const s = [document.getElementById("cg"), document.getElementById("c")].find((e) => !e.hidden);
  let c = s;
  if (s.id === "cg") for (let k = 0; ; k++) {
    if (k > 120) throw new Error("the GPU canvas was never read in a frame it was presented in");
    c = await new Promise((ok) => requestAnimationFrame(() => { const t = Object.assign(document.createElement("canvas"), { width: s.width, height: s.height }), x = t.getContext("2d"); x.drawImage(s, 0, 0); ok(x.getImageData(0, 0, 1, 1).data[3] ? t : null); }));
    if (c) break;
  }
  const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data, n = c.width * c.height, y = new Uint8Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) y[i] = (77 * d[j] + 150 * d[j + 1] + 29 * d[j + 2] + 128) >> 8;
  let b = ""; for (let i = 0; i < n; i += 8192) b += String.fromCharCode.apply(null, y.subarray(i, i + 8192));
  return { w: c.width, h: c.height, which: s.id, b64: btoa(b), gap: +document.getElementById("tx").dataset.gap || 0, tx: document.getElementById("tx").textContent, state: document.getElementById("state").textContent, dt: ${DT} }; })()`;
// ai: One grab decoded blind, the canvas set in PAD px of white as the page's white surround sets it. With two codes
// ai: the canvas is two squares side by side: each half is set in white and decoded on its own (halves), as a receiver
// ai: reading both would, and r is the left's.
// ai: Two codes sit a gap apart (the page's #tx dataset.gap, canvas px; send.mjs layout): each half is a symbol's
// ai: width, k (side + gap) in.
async function readOnce(codes = 1) {
  const g = await evaluate(s, GRAB), px = Buffer.from(g.b64, "base64"), gap = codes > 1 ? g.gap : 0, side = (g.w - (codes - 1) * gap) / codes, W = side + 2 * PAD, H = g.h + 2 * PAD, halves = [], imgs = [];
  for (let k = 0; k < codes; k++) {
    const img = new Uint8Array(W * H).fill(255);
    for (let y = 0; y < g.h; y++) img.set(px.subarray(y * g.w + k * (side + gap), y * g.w + k * (side + gap) + side), (y + PAD) * W + PAD);
    halves.push(readBlind(img, W, H)); imgs.push(img);
  }
  return { g, r: halves[0], halves, img: imgs[0], imgs, W, H };
}
// ai: A grab the blind decoder read no word on, decoded told (sim/ob.mjs Lizard; each verified block held to the test
// ai: stream's bytes of its id, streamMatches, a session header uncompared: seen those that hold, bad the rest) at
// ai: each sub-channel count in subs, in the default ring: the first whose blocks verify, { sub, r }, or null. One told
// ai: codec at a time (the wasm holds one; the blind receiver's are its own), freed after.
async function readTold(x, subs) {
  for (const sub of subs) {
    const n = N_FOR(sub), fc = new Lizard(n, sub, 1, { span: SPAN(n, RING_DEFAULT), bitmap: LIZARD_BITMAP });
    try {
      const d = fc.decode(x.img, x.W, x.H), r = { seen: 0, bad: 0 };
      for (let k = 0; k < fc.blocks; k++) {
        if (!d.ok[k]) continue;
        const o = k * BLOCK, id = idGet(d.blocks, o);
        if (isControlId(id) || streamMatches(id, d.blocks.subarray(o + ID_BYTES, o + BLOCK))) r.seen++; else r.bad++;
      }
      if (r.seen > 0) return { sub, r };
    } finally { fc.free(); }
  }
  return null;
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const waitPainted = async () => { for (let t = 0; t < 100; t++) { if (/painted [\d.]+\/s/.test(await evaluate(s, `document.getElementById("tx").textContent`))) return true; await sleep(200); } return false; };
// ai: #tx's encoder line, and whether it and the canvas read are the arm's: WebGPU off #cg, or wasm off #c saying why
// ai: WebGPU is off.
function encoderOf(g) {
  const line = g.tx.split("\n").find((l) => l.startsWith("encoder: ")) ?? "no encoder line";
  return { line, ok: GPU ? g.which === "cg" && line.startsWith("encoder: WebGPU") : g.which === "c" && /^encoder: wasm in the worker \(WebGPU off: .+\)$/.test(line) };
}
const decoded = (g, r) => `canvas ${g.w} x ${g.h}, picture n = ${r.n}, word ${r.fmt ? `version ${r.fmt.version}` : "not read"}, ${r.seen} blocks verified, ${r.bad} bad`;
const pageLine = (g) => `  page: ${g.state} | ${JSON.stringify(g.dt)} | ${g.tx.split("\n").slice(0, 3).join(" | ")} | ${g.tx.split("\n").find((l) => l.startsWith("painted ")) ?? "no painted line"} | ${encoderOf(g).line} (#${g.which})`;

const faults = [];
// ai: 496 (version 31, an odd version, 60 blocks under the default senders' layout): set as the slider sets it (488, version 61 of
// ai: the 8-sub-channel ladder, from 2026-10-01 to 2026-10-29)
for (const c of [{ subch: 96 }, { subch: 64 }, { subch: 496 }, { subch: 96, file: true }, { subch: 96, file: true, big: true }, { subch: 96, file: true, prose: true }, { subch: 96, file: true, bundle: "files" }, { subch: 96, file: true, bundle: "folder" }, { subch: "default" }, { subch: 480, margin: 20 }, { subch: 272, codes: 2 }, { subch: 272, codes: 2, spacing: 4 }, { subch: 272, codes: 2, spacing: 44, respacing: 8 }, { subch: 480, midStream: true }]) {
  const codes = c.codes ?? 1;
  const bun = c.bundle ? BUNDLES[c.bundle] : null;
  let name = `${c.subch === "default" ? "the page's default" : `${c.subch} sub-channels`}${bun ? `, ${bun.made.name} (${bun.made.files} files, ${bun.bytes.length} B)` : c.big ? `, a ${bigBytes.length} B file of 4 source blocks` : c.prose ? `, ${proseBytes.length} B of prose, packed` : c.file ? `, a ${FILE_BYTES} B file` : ", test stream"}${c.margin !== undefined ? `, margin ${c.margin}` : ""}${c.spacing !== undefined ? `, spacing ${c.spacing}` : ""}`;
  await navigate(s, `http://127.0.0.1:${HTTP}/lizard-web/${process.env.APP ? "app/" : ""}send.html?${c.subch === "default" ? `fps=${FPS}&payload=test&auto` : `subch=${c.subch}&fps=${FPS}${c.file ? "&payload=file" : "&payload=test&auto"}`}${codes > 1 ? `&codes=${codes}` : ""}${c.margin !== undefined ? `&margin=${c.margin}` : ""}${c.spacing !== undefined ? `&spacing=${c.spacing}` : ""}${GPU ? "&enc=gpu" : ""}`);
  if (c.file) {
    // ai: The file picked as a user picks one: into the file input, then the start button.
    const doc = await s.send("DOM.getDocument"), { nodeId } = await s.send("DOM.querySelector", { nodeId: doc.root.nodeId, selector: bun?.input ?? "#file" });
    await s.send("DOM.setFileInputFiles", { nodeId, files: bun?.paths ?? [c.big ? bigPath : c.prose ? prosePath : filePath] });
    // ai: the pick's ready line under the upload's card (#choice, 2026-11-06; the column's #state before), a bundle's
    // ai: naming its files (a folder's change event comes once Chrome has listed it)
    // ai: the card's head, the count and the size of what goes (2026-11-07; a line under the card named it before)
    const nItems = bun ? (bun.input === "#folder" ? 1 : bun.paths.length) : 1, wantReady = `${nItems} ${nItems === 1 ? "item" : "items"} · `;
    let ready = "";
    for (let t = 0; t < 50 && !ready.startsWith(wantReady); t++) { ready = await evaluate(s, `document.getElementById("selSum").textContent`); if (!ready.startsWith(wantReady)) await new Promise((ok) => setTimeout(ok, 100)); }
    if (!ready.startsWith(wantReady)) faults.push(`${name}: the card's head says "${ready}"`);
    await evaluate(s, `document.getElementById("go").click()`);
    // ai: Start sends at once (no first-send question since 2026-11-03)
    if (await evaluate(s, `!!document.getElementById("first")`)) faults.push(`${name}: a first-send question is back`);
  }
  if (!(await waitPainted())) { faults.push(`${name}: the page never said it painted: ${await evaluate(s, `document.getElementById("tx").textContent`)}`); continue; }
  // ai: The default case's version: the page's own, 480 sub-channels (version 30; send.html #subch), with no preset.
  let subch = c.subch;
  if (subch === "default") { subch = 480; name = "the page's default, 480 sub-channels, test stream"; }
  if (c.midStream) name += ", before a new density and a new rate";
  // ai: For the file, frames until one carries the header (a control block every few frames at this size); else one.
  // ai: A grab a half of which the C's blind decoder reads no word on (its miss on a few clean frames, above) is decoded
  // ai: told at the version painted: read so with 0 bad it is counted as missed and another grab taken, at most four
  // ai: (2026-09-29: one blind grab a case failed a good run about 2% of the time). Read by neither, it is
  // ai: judged as it is and fails.
  let out = null, header = null, received = null, fileTag = 0, frames = 0, blocks = 0, missed = 0;
  const read = [];
  for (let k = 0; k < (c.file ? GRABS : 1) + missed; k++) {
    out = await readOnce(codes); frames++;
    const miss = out.halves.findIndex((h) => !h.fmt);
    if (miss >= 0 && missed < 4) {
      const t = await readTold({ img: out.imgs[miss], W: out.W, H: out.H }, [subch]);
      if (t && t.r.bad === 0) { missed++; console.log(`  a grab missed blind${codes > 1 ? ` (half ${miss})` : ""}, read told: ${t.r.seen} blocks, 0 bad; grabbed again`); continue; }
    }
    blocks += out.r.seen; read.push(...out.r.got);
    // ai: the session header read by the C's receiving end (sim/ob.mjs Receiver: liz_rx), with every block read so far: its
    // ai: name, root and length; a file of one block whole with it (the packed prose); fileTag, the TOI its data blocks
    // ai: go under (the session header's is the session's)
    const h = out.r.got.find((b) => b.id === ID_HEADER);
    if (h) {
      const rx = new Receiver(), all = new Uint8Array(read.length * BLOCK);
      read.forEach((b, k) => { idPut(all, k * BLOCK, b.id, b.toi); all.set(b.bytes, k * BLOCK + 12); });
      rx.frame(all);
      header = rx.header; received = rx.data;
      fileTag = read.find((b) => !isControlId(b.id))?.toi ?? 0;
      rx.free();
      break;
    }
  }
  // ai: the word states the version and, since 2026-11-22, the sender's clock: the page's FPS and its largest Refresh delay (1 here)
  const { g, r } = out, v = versionOf(subch), wordOk = r.fmt?.version === v && r.fmt?.fps === +FPS && r.fmt?.delay === 1, blocksOk = r.seen > 0 && r.bad === 0;
  // ai: a file's header is the file's, or its packed stream's where packing pays (core/tx/pack.h): random bytes do not shrink
  // ai: its figures kept whole by no-break spaces (send.mjs sizeText, 2026-10-23), read as spaces here
  // ai: the block (2026-11-07; "Sending <name>, <sizes>" before): the file's name with its size at the line's end (a Size
  // ai: row until 2026-11-28), a bundle's Files; the test
  // ai: stream its name and Speed; no spinner once it paints, no error line
  const rows = g.dt?.rows ?? {}, wantName = bun ? bun.made.name : c.big ? "check-big.bin" : c.prose ? "check-prose.txt" : c.file ? "check-send.bin" : "Test stream";
  const stateOk = g.state === "" && g.dt?.name === wantName && !g.dt.spin && (c.file ? !!g.dt.end && (!bun || rows.Files === String(bun.made.files)) && (bun || c.big || c.prose || /^50\sKB$/.test(g.dt.end)) : Object.keys(rows).join() === "Speed");
  const want = bun ? { name: bun.made.name, bytes: bun.bytes } : c.big ? { name: "check-big.bin", bytes: bigBytes } : c.prose ? { name: "check-prose.txt", bytes: proseBytes } : { name: "check-send.bin", bytes: fileBytes };
  // ai: the prose packed by the page (the C's pack, core/tx/pack.h): its header the packed stream's (<name>.zst), the
  // ai: stream received whole (one block) and unpacked by the C to the prose; any other file its own header
  const back = c.prose && received ? unpacked(received) : null;
  const packedOk = !c.prose || (!!header && header.name === `${want.name}.zst` && !!back && Buffer.compare(Buffer.from(back), Buffer.from(want.bytes)) === 0 && header.root === hex(blake3(received)) && header.length === received.length);
  const headerOk = !c.file || (header && (c.prose ? packedOk : header.name === want.name && header.length === want.bytes.length && header.root === hex(blake3(want.bytes))));
  console.log(`${name}: canvas ${g.w} x ${g.h}, picture n = ${r.n} (want ${N_FOR(subch)}), word ${r.fmt ? `version ${r.fmt.version}, clock ${r.fmt.fps} / ${r.fmt.delay}` : "not read"}, ${r.seen} blocks verified, ${r.bad} bad${c.file ? `; ${frames} frames read, ${blocks} blocks, header ${header ? `${header.name}, ${header.length} B, root ${header.root.slice(0, 16)}...` : "not read"}` : ""}`);
  const enc = encoderOf(g);
  console.log(pageLine(g));
  if (!enc.ok) faults.push(`${name}: the encoder is not the one asked for: ${enc.line}, read off #${g.which}`);
  if (!wordOk) faults.push(`${name}: the word is not version ${v} at ${FPS} fps`);
  if (!blocksOk) faults.push(`${name}: ${r.seen} blocks, ${r.bad} bad`);
  if (r.n !== N_FOR(subch)) faults.push(`${name}: registered at n = ${r.n}`);
  if (!stateOk) faults.push(`${name}: the block says ${JSON.stringify(g.dt)}${g.state ? `, the state line "${g.state}"` : ""}`);
  if (c.big) {
    // ai: the file's data blocks alone (under the TOI its description lists it by)
    // ai: the serial sender (the C on the plain module, every source block made before its first frame) under the page's
    // ai: seed (its readout's), its frames until every id read is among them: a block's bytes are its id's whatever the frame
    const seed = +(/seed (\d+)/.exec(g.tx)?.[1] ?? NaN), data = read.filter((b) => !isControlId(b.id) && b.toi === fileTag), want = new Map(data.map((b) => [b.id, null]));
    const ref = new Sender(bigBytes, { name: "check-big.bin", seed }), x = new Uint8Array(PAYLOAD);
    for (let f = 0, left = want.size; left && f < 200000; f++) for (const id of ref.frameIds(64)) if (want.get(id) === null) { want.set(id, ref.block(id, new Uint8Array(PAYLOAD))); left--; }
    const sourceBlocks = new Set(data.map((b) => idSbn(b.id))), differ = data.filter((b) => { const r = want.get(b.id); return !r || b.bytes.some((v, i) => v !== r[i]); }).length;
    ref.free();
    console.log(`  the pool's blocks: ${data.length} data blocks of ${sourceBlocks.size} source blocks held to the serial sender's, ${differ} differ`);
    if (!data.length || sourceBlocks.size < 2 || differ) faults.push(`${name}: ${data.length} data blocks of ${sourceBlocks.size} source blocks read, ${differ} not the serial sender's`);
  }
  if (c.prose && !packedOk) faults.push(`${name}: the prose's packed stream (the C's pack) not read back to the prose`);
  if (!headerOk) faults.push(`${name}: the header read is not the file's (want ${sent.name}, ${sent.bytes.length} B, root ${root.slice(0, 16)}..., compression ${sent.compression})`);
  // ai: Two codes: the right half read on its own as well, its word the same, its blocks verified and none of its ids
  // ai: the left's (the page gives the second symbol the frame's next blocksPerFrame ids).
  if (codes > 1) {
    const right = out.halves[1], ids = (x) => new Set(x.got.map((b) => b.id)), left = ids(r), shared = [...ids(right)].filter((id) => left.has(id));
    console.log(`  right half: word ${right.fmt ? `version ${right.fmt.version}` : "not read"}, ${right.seen} blocks verified, ${right.bad} bad, ${shared.length} ids shared with the left`);
    if (right.fmt?.version !== v) faults.push(`${name}: the right half's word is not version ${v}`);
    if (!(right.seen > 0 && right.bad === 0)) faults.push(`${name}: the right half read ${right.seen} blocks, ${right.bad} bad`);
    if (shared.length) faults.push(`${name}: the halves share ${shared.length} ids`);
    // ai: two squares a gap apart (send.mjs gapOf: spacing - 4 modules, 12 at the default spacing of 16; the page's #tx
    // ai: dataset.gap in canvas px): 2:1 plus the gap, and the gap the spacing asks (the 128 ring's symbol, quiet zone
    // ai: included, the canvas's height)
    if (g.w !== 2 * g.h + g.gap) faults.push(`${name}: the canvas is ${g.w} x ${g.h}, not two squares ${g.gap} px apart`);
    const mods = g.gap / g.h * (MODULES(256, RING_DEFAULT) + 2 * OB_QUIET), asked = (c.spacing ?? 16) - 2 * OB_QUIET;
    console.log(`  gap ${g.gap} canvas px, ${mods.toFixed(2)} modules (${asked} asked)`);
    if (Math.abs(mods - asked) > 0.5) faults.push(`${name}: the gap is ${mods.toFixed(2)} modules, not ${asked}`);
  }
  if (c.midStream) await midStream(subch, r);
  // ai: The spacing slider moved while it runs (2026-10-03, the gap's then): its change event, as a release gives it,
  // ai: re-picks (send.mjs repickOnce: the worker's respec, and under the GPU encoder a new configuration) and the
  // ai: canvas's gap follows. Grabs until the gap is the one the spacing asks (5 s at most), then both halves read
  // ai: blind, every block, 0 bad.
  if (c.respacing !== undefined) {
    const regap = c.respacing - 2 * OB_QUIET;
    await evaluate(s, `(() => { const e = document.getElementById("spacing"); e.value = "${c.respacing}"; e.dispatchEvent(new Event("change")); })()`);
    const T = MODULES(256, RING_DEFAULT) + 2 * OB_QUIET, t0 = Date.now();
    let o = null, mods = -1;
    while (Date.now() - t0 < 5000) {
      await sleep(100);
      o = await readOnce(codes);
      mods = o.g.gap / o.g.h * T;
      if (Math.abs(mods - regap) <= 0.5 && o.halves.every((h) => h.fmt)) break;
    }
    const n2 = `${name}, the spacing moved to ${c.respacing} (a gap of ${regap}) while running`;
    console.log(`${n2}: ${((Date.now() - t0) / 1000).toFixed(1)} s, gap ${mods.toFixed(2)} modules, halves ${o.halves.map((h) => `version ${h.fmt?.version ?? "none"} ${h.seen} verified ${h.bad} bad`).join(", ")}`);
    if (Math.abs(mods - regap) > 0.5) faults.push(`${n2}: the gap is ${mods.toFixed(2)} modules after 5 s`);
    // ai: every block of the half: the default senders' layout's count for the version its word names (the rate
    // ai: profile's from 2026-10-07; the version itself before, one 8-sub-channel block a version)
    for (const [k, h] of o.halves.entries()) if (!(h.fmt && h.seen > 0 && h.bad === 0 && h.seen === blocksFor(subchOf(h.fmt.version)))) faults.push(`${n2}: half ${k} read ${h.seen} blocks of ${h.fmt ? blocksFor(8 * h.fmt.version) : "?"}, ${h.bad} bad, word ${h.fmt ? h.fmt.version : "none"}`);
    if (o.g.w !== 2 * o.g.h + o.g.gap) faults.push(`${n2}: the canvas is ${o.g.w} x ${o.g.h}, not two squares ${o.g.gap} px apart`);
  }
}

// ai: The canvas grabbed and decoded from the moment of a change until want(r) holds, or ms pass. Every grab on the way
// ai: must read a word `ok` allows (the frames the change left in flight, or the new ones) with 0 bad. A grab the blind
// ai: decoder reads no word on is decoded told at the sub-channel counts in subs (readTold): read so, with 0 bad and a
// ai: word ok allows, it is a good frame the blind decoder missed (the C's blind decoder registered the wrong ring on a
// ai: few clean frames, 2026-09-29, the C's own paint of the same ids alike; rarer since 2026-10-04, and that ring gone
// ai: since 2026-10-25, above), counted as missed; read by neither, it is
// ai: a stray, a fault. A grab of the GPU canvas that saw nothing presented in 120 animation frames (GRAB throws) is
// ai: counted as idle, not judged. before: the words read on the way, run-length ("60@24 x3"); ids: every id they verified.
async function grabUntil(want, ok, subs, ms) {
  const t0 = Date.now(), words = [], ids = [];
  let out = null, idle = 0, strays = 0, missed = 0, bad = 0;
  for (;;) {
    let x = null;
    try { x = await readOnce(); } catch (e) { if (!/never read in a frame it was presented in/.test(e.message)) throw e; idle++; }
    if (x) {
      out = x; bad += x.r.bad;
      if (want(x.r)) break;
      let word = x.r.fmt ? `${x.r.fmt.version}` : "no word";
      if (!x.r.fmt) {
        const t = await readTold(x, subs);
        if (t) bad += t.r.bad;
        if (t && t.r.bad === 0 && ok(t.r)) { missed++; word = `missed blind, told ${t.r.fmt.version}`; for (const b of t.r.got) ids.push(b.id); }
        else strays++;
      } else if (!ok(x.r)) strays++;
      words.push(word);
      for (const b of x.r.got) ids.push(b.id);
    }
    if (Date.now() - t0 > ms) { out = null; break; }
  }
  const before = [];
  for (const w of words) { const last = before.at(-1); if (last?.w === w) last.k++; else before.push({ w, k: 1 }); }
  return { ...(out ?? {}), found: !!out, before: before.map(({ w, k }) => (k > 1 ? `${w} x${k}` : w)).join(", ") || "none", grabs: words.length + (out ? 1 : 0), idle, strays, missed, bad, ids, secs: (Date.now() - t0) / 1000 };
}
// ai: The sixth case's second half (the header): the re-pick to the room of a 1280 x 720 viewport, then 30 fps asked.
// ai: r0: the case's first grab, at the old version. Block ids rise frame to frame (send.mjs nextId, never seq x
// ai: blocksPerFrame: a re-pick changes the blocks a frame), so each change's first frame must carry only ids above every
// ai: id read before it, or a receiver would count the new frames' blocks as repeats.
async function midStream(subch0, r0) {
  const v0 = versionOf(subch0);
  let maxId = Math.max(-1, ...r0.got.map((b) => b.id));
  // ai: Density moved while it runs, as a release of the slider gives it (its change event): 272 sub-channels, version
  // ai: 17 (a window's shrink re-picked it under the page's auto until 2026-11-07)
  const subch = 272, v = versionOf(subch);
  const t0 = Date.now();
  await evaluate(s, `(() => { const e = document.getElementById("blocks"); e.value = "${v}"; e.dispatchEvent(new Event("change")); })()`);
  let name = `a new density while it runs: ${subch0} to ${subch} sub-channels, test stream`;
  // ai: The change's first frame on the canvas: its word, blocks, picture and ids, the canvas it was read off and the state
  // ai: line at that moment.
  const judge = (o, what) => {
    if (!o.found) { faults.push(`${what}: no grab read version ${v} in ${o.secs.toFixed(0)} s (read on the way: ${o.before}; ${o.idle} idle)`); return false; }
    const { g, r } = o, ids = r.got.map((b) => b.id), lo = Math.min(...ids), prior = Math.max(maxId, ...o.ids);
    console.log(`${what}: ${o.grabs} grab${o.grabs === 1 ? "" : "s"} in ${o.secs.toFixed(1)} s until the word read it (on the way: ${o.before}${o.missed ? `; ${o.missed} missed by the blind decoder, read told` : ""}${o.idle ? `; ${o.idle} with nothing presented` : ""}); ${decoded(g, r)} (want n = ${N_FOR(subch)}), ids ${lo} to ${Math.max(...ids)}, the highest read before ${prior}`);
    if (r.fmt?.version !== v) faults.push(`${what}: the word is not version ${v}`);
    if (!(r.seen > 0 && r.bad === 0)) faults.push(`${what}: ${r.seen} blocks, ${r.bad} bad`);
    if (o.bad) faults.push(`${what}: ${o.bad} bad blocks over the grabs until it`);
    if (o.strays) faults.push(`${what}: ${o.strays} grabs on the way that neither the blind decoder nor a told one reads as the old frames or the new (${o.before})`);
    if (r.n !== N_FOR(subch)) faults.push(`${what}: registered at n = ${r.n} (want ${N_FOR(subch)})`);
    if (g.state !== "" || g.dt?.name !== "Test stream") faults.push(`${what}: the block says ${JSON.stringify(g.dt)}${g.state ? `, the state line "${g.state}"` : ""}`);
    if (g.which !== (GPU ? "cg" : "c")) faults.push(`${what}: read off #${g.which}`);
    if (!(lo > prior)) faults.push(`${what}: its ids start at ${lo}, not above the ${prior} read before it`);
    maxId = Math.max(prior, ...ids);
    return true;
  };
  // ai: The page's own lines once its report after the change is written (#tx and #nums together, once a second, so a
  // ai: frame's grab can hold the report from before the change): said(p) must hold within 3 s, and then the encoder line
  // ai: must still be the arm's (under the GPU encoder no stop or fallback since) and the state line sending.
  const PAGE = `(() => ({ dt: ${DT}, lab: document.getElementById("tx").textContent.split("\\n")[0], tx: document.getElementById("tx").textContent, state: document.getElementById("state").textContent, which: ["cg", "c"].find((id) => !document.getElementById(id).hidden) }))()`;
  const reported = async (what, said, want) => {
    let p = await evaluate(s, PAGE);
    for (let t = 0; t < 30 && !said(p); t++) { await sleep(100); p = await evaluate(s, PAGE); }
    const enc = encoderOf(p);
    console.log(pageLine(p));
    if (!said(p)) faults.push(`${what}: 3 s after the canvas showed it the page does not say ${want}: #tx "${p.lab}", the block ${JSON.stringify(p.dt)}, #tx "${p.tx.split("\n").find((l) => l.startsWith("painted ")) ?? ""}"`);
    if (!enc.ok) faults.push(`${what}: the encoder is not the one asked for: ${enc.line}, on #${p.which}`);
    if (p.state !== "" || p.dt?.name !== "Test stream") faults.push(`${what}: the block says ${JSON.stringify(p.dt)}${p.state ? `, the state line "${p.state}"` : ""}`);
  };
  // ai: The re-pick: grabbed from the resize on (the old version until the worker, and under the GPU encoder the new
  // ai: configuration, has the new code, and the frames asked for before it have painted); the first frame at the new
  // ai: version is judged, then #tx must name it.
  const o = await grabUntil((r) => r.fmt?.version === v, (r) => r.fmt?.version === v0 || r.fmt?.version === v, [subch0, subch], 60000);
  if (!judge(o, name)) return;
  // ai: the version is #tx's first line's since 2026-10-02 (the lab line #lab's from 2026-10-01); the block's Speed the rate
  await reported(name, (p) => p.lab.startsWith(`${NAME(subch)} (`), `${NAME(subch)} in #tx`);
  // ai: The display rate, set as a script sets it (no change event, so the page keeps nothing); the page's tick paces by
  // ai: the box: #tx must say 30 asked, and a frame grabbed after it still reads the version with 0 bad.
  name = `${NAME(subch)} with the display fps box moved from ${FPS} to 30`;
  await evaluate(s, `document.getElementById("fps").value = 30`);
  await reported(name, (p) => / of 30 asked/.test(p.tx), `"of 30 asked" in #tx`);
  const after = await grabUntil((r) => r.fmt?.version === v && r.seen > 0, (r) => r.fmt?.version === v, [subch], 30000);
  if (!after.found || after.r.bad || after.bad) faults.push(`${name}: no clean frame of version ${v} read after the change (${after.before})`);
}
s.close();
cleanup();
blind.free();

const api = log.filter((l) => / \/api\//.test(l));
console.log(`static server: ${log.length} requests; under /api: ${api.length} (${[...new Set(api)].join(", ") || "none"})`);
if (api.length) faults.push(`the page sent the server ${[...new Set(api)].join(", ")}`);
if (faults.length) { console.log(`FAIL\n  ${faults.join("\n  ")}`); process.exit(1); }
console.log("ok");
process.exit(0);
