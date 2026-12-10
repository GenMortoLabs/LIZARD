// The JS face of the codec's own exports (src/wasm.c) in the library's WebAssembly module, which build/ob.mjs names
// (liblizard/build.sh: bindings/wasm/dist/lizard.mjs).
import create from "../build/ob.mjs";
import F from "../build/format.mjs";

// OB_BUILD names ANOTHER build's ob.mjs, as a path relative to liblizard/, so a harness run can be held against a
// different build of the same source without rebuilding in between: an A/B otherwise costs a full emcc run each
// way round and the two arms cannot then run at once.
//
// THIS MODULE IS LOADED BY THE BROWSER. lizard-web/send.mjs and lizard-web/send-worker.mjs import it, so it may not
// carry a node: import or touch `process` at the top level; doing either
// stops both demo pages before they run. The static import above is what the browser takes, and the dynamic one
// is only ever reached under node with the variable set.
const ALT = typeof process !== "undefined" && process.env && process.env.OB_BUILD;
let M, base;
// ai: The default build's instance, one a worker or a script: the codec's exports, RaptorQ's and zstd's
// ai: (sim/fountain.mjs, sim/zstd.mjs) are one module since 2026-10-25, so they share it. OB_BUILD's module (an A/B) is
// ai: init()'s alone; the shims stay the default build's (a build from before has none).
export function baseModule() { return (base ??= create()); }
// ai: No top-level await here: a worker whose imports await loses the messages that arrive meanwhile
// ai: (the web's decode workers read nothing that way), and a page that only wants the arithmetic below would pay for a
// ai: codec instance.
export async function init() {
  if (!M) {
    M = ALT ? await (await import(`../${ALT}`)).default() : await baseModule();
  }
  return M;
}
const needM = (what) => { if (!M) throw new Error(`${what}: the codec is not loaded yet: await sim/ob.mjs init() first`); return M; };
const lastError = () => new Error(M.UTF8ToString(M._liz_last_error()));

// ai: THE FORMAT'S ARITHMETIC, the C's (src/lizard_phy.c, api/format.cpp), as the table it writes at the build
// ai: (build/format.mjs, gen/format.mjs over src/wasm.c lizard_format_json): no codec instance needed, so a page, a worker
// ai: or a script reads it at once. A format is its sub-channel count, 16 x its version (1 to 67, the version its word
// ai: carries); its picture size, blocks, tiers and rooms follow from it. The rings are indices into RINGS (64, 128 and
// ai: 256 cells a side); a ring left out is the senders' default, RING_DEFAULT (the 128).
export const STEP = F.STEP;
export const VERSIONS = Array.from({ length: F.VERSION_MAX - F.VERSION_MIN + 1 }, (_, i) => F.STEP * (F.VERSION_MIN + i));
// ai: a format as the pages name it: its sub-channel count (LIZARD-64, -128 and -256 name the rings)
export const NAME = (subch) => `${subch} sub-channels`;
export const subchOf = (version) => F.STEP * version;
export const versionOf = (subch) => subch / F.STEP;   // ai: what the format word carries
// ai: the margin the codec paints round a symbol, modules (LIZARD_QUIET); the border's depth past the ring's span
// ai: (OB_MARGIN); the one bit map (LIZARD_BITMAP); a sub-channel's data slots; a block's slots by rate (6 the 6/7, 4
// ai: 3/4, 3 2/3, 2 1/2); the picture sizes, smallest first; the senders' size unless one is chosen (blocks)
export const QUIET = F.QUIET, OB_QUIET = F.QUIET, OB_MARGIN = F.OB_MARGIN, LIZARD_BITMAP = F.BITMAP, SUB_SLOTS = F.SUB_SLOTS;
export const BLOCK_SLOTS = F.BLOCK_SLOTS, PICTURE_SIZES = F.PICTURE_SIZES, RINGS = F.RINGS, RING_DEFAULT = F.RING_DEFAULT;
export const BLOCKS_DEFAULT = F.BLOCKS_DEFAULT;
// ai: the border's depths in modules (src/layout.h): a corner mark's side, the line's inner edge, the band's inner edge
export const OB_THIN_CORNER = F.OB_THIN_CORNER, OB_THIN_GAP = F.OB_THIN_GAP, OB_THIN = F.OB_THIN;
// ai: a corner mark's centres in modules from its corner (src/acquire.c ob_mark_geom): the gapped core's, the merged square's
export const MARK_GAPPED_MID = F.MARK_GAPPED_MID, MARK_MERGED_MID = F.MARK_MERGED_MID;
// ai: the gap between two codes of a frame, in modules, where none is set (lizard.h LIZ_GAP_MODULES: the native painter's,
// ai: gpu/encoder.mjs's and send-worker.mjs's; the page's slider gives another)
export const GAP_MODULES = F.GAP_MODULES;
// ai: A block (src/xfer.h, the C's numbers): its 12-byte id, then its 460-byte payload. The id is 96 bits: the bare id
// ai: (16 bits of source block over 24 of symbol) in bytes 0 to 4, the 48-bit TOI in bytes 5 to 10, both little-endian,
// ai: and a reserved byte (0). Here a bare id is a number taken apart by arithmetic (40 bits, past JS's 32-bit
// ai: operators; exact to 2^53), a list of ids a Float64Array; a TOI a number too (48 bits).
export const PAYLOAD = F.PAYLOAD, ID_BYTES = F.ID_BYTES, BLOCK = F.ID_BYTES + F.PAYLOAD, CONTROL = F.CONTROL, LOG2_DEFAULT = F.LOG2_DEFAULT;
const SYMBOLS = 2 ** F.ESI_BITS;
export const ID_HEADER = F.CONTROL * SYMBOLS;   // ai: the session header's bare id (the control source block's symbol 0)
export const idSbn = (id) => Math.floor(id / SYMBOLS);
export const idEsi = (id) => id % SYMBOLS;
export const isControlId = (id) => idSbn(id) === F.CONTROL;
export const idOf = (sbn, symbol) => sbn * SYMBOLS + symbol;
// ai: a block's bare id from its first five bytes and its TOI from the next six; both into them, the reserved byte 0
export const idGet = (b, o = 0) => b[o] + b[o + 1] * 2 ** 8 + b[o + 2] * 2 ** 16 + b[o + 3] * 2 ** 24 + b[o + 4] * 2 ** 32;
export const toiGet = (b, o = 0) => { let t = 0; for (let i = F.TOI_BYTES - 1; i >= 0; i--) t = t * 256 + b[o + F.ID_TOI + i]; return t; };
export const idPut = (b, o, id, toi = 0) => {
  for (let i = 0; i < F.ID_TOI; i++, id = Math.floor(id / 256)) b[o + i] = id % 256;
  for (let i = 0; i < F.TOI_BYTES; i++, toi = Math.floor(toi / 256)) b[o + F.ID_TOI + i] = toi % 256;
  b[o + F.ID_BYTES - 1] = 0;
};
export const hex = (a) => Array.from(a, (v) => v.toString(16).padStart(2, "0")).join("");
export const PAINTED_MARGIN = () => F.QUIET;
const ver = (subch) => (Number.isInteger(subch / F.STEP) ? F.versions[subch / F.STEP - F.VERSION_MIN] : undefined);
const of = (subch) => { const v = ver(subch); if (!v) throw new Error(`${subch} sub-channels: no format (${F.STEP * F.VERSION_MIN} to ${F.STEP * F.VERSION_MAX} in ${F.STEP}s)`); return v; };
// ai: the picture size a format takes (lizard_n_for: the first picture size at least three times its radius); a count
// ai: off the ladder (a harness's) through the codec, after init()
export const N_FOR = (subch) => ver(subch)?.n ?? needM(`a picture for ${subch} sub-channels`)._lizard_n_for(subch);
// ai: the default senders' layout (lizard_tiers_for): [[rate, blocks, slots], ...] inner first, the tiers with blocks
// ai: alone, the 8-PSK tiers among them (rates 15 and 13), or with qpsk a QPSK sender's (the downgrade); [] for a count
// ai: that is no format's. blocksFor its blocks; countsFor the six counts in TIER_RATES' order (8-PSK 4/5, 8-PSK 2/3, 6/7,
// ai: 3/4, 2/3, 1/2); blocksMaxFor the most blocks any layout of it holds (8-PSK 4/5 blocks alone). TIER_RATES and
// ai: TIER_NAMES the C's (src/fmt.c OB_TIER_RATE, OB_TIER_NAME).
export const TIER_RATES = F.TIER_RATES, TIER_NAMES = F.TIER_NAMES, TIERS = F.TIER_RATES.length;
export const tiersFor = (subch, qpsk = false) => ver(subch)?.[qpsk ? "qtiers" : "tiers"].map((t) => [...t]) ?? [];
export const blocksFor = (subch, qpsk = false) => ver(subch)?.[qpsk ? "qblocks" : "blocks"] ?? 0;
export const blocksMaxFor = (subch) => ver(subch)?.max ?? 0;
export const countsFor = (subch, qpsk = false) => { const t = tiersFor(subch, qpsk), at = (r) => t.find(([q]) => q === r)?.[1] ?? 0; return TIER_RATES.map(at); };
// ai: a frame's layout from its word's counts (src/fmt.c ob_fmt_layout: the counts whose blocks fill the frame exactly;
// ai: the six in TIER_RATES' order, or the four QPSK counts [6/7, 3/4, 2/3, 1/2] with no 8-PSK blocks): all six tiers as
// ai: [rate, blocks, slots], or [] where it is no frame. After init().
let pCounts = 0;
export function layoutOf(subch, counts) {
  const m = needM("layoutOf");
  if (counts.length === TIERS - 2) counts = [0, 0, ...counts];
  if (!ver(subch) || counts.length !== TIERS || !counts.every((x) => Number.isInteger(x) && x >= 0 && x < 2 ** 31)) return [];
  pCounts ||= m._malloc(4 * TIERS);
  m.HEAP32.set(counts, pCounts >> 2);
  if (!m._ob_fmt_layout(subch / F.STEP, pCounts)) return [];
  return TIER_RATES.map((r, i) => [r, counts[i], F.BLOCK_SLOTS[r]]);
}
// ai: a picture's span (2 x the ring's cells) and its symbol's modules a side (the span and the border, liz_ring_modules),
// ai: neither depending on n; pixels a module (lizard_pxm_for: the fewest that do not shrink the picture); the painted
// ai: symbol's pixels a side, its margin not counted
export const SPAN = (n, ring = F.RING_DEFAULT) => F.SPANS[ring];
export const MODULES = (n, ring = F.RING_DEFAULT) => F.MODULES[ring];
export function CELL_OF(n, ring = F.RING_DEFAULT) {
  const i = F.PICTURE_SIZES.indexOf(n);
  if (i >= 0) return F.pxm[i][ring];
  return needM(`a picture of ${n}`)._lizard_pxm_for(n, F.SPANS[ring]);
}
export const SAMPLES = (n, ring = F.RING_DEFAULT) => MODULES(n, ring) * CELL_OF(n, ring);
// ai: the half-disc's radius a format's coefficients reach (liz_radius_for); the camera pixels across its symbol and the
// ai: display pixels its room takes with the margin the codec paints (liz_camera_for, liz_room_for)
export const R_RING = (subch) => of(subch).radius;
export const CAMERA_PX_FOR = (subch, ring = F.RING_DEFAULT) => of(subch).camera[ring];
export const ROOM_FOR = (subch, ring = F.RING_DEFAULT) => of(subch).room[ring];
// ai: pickVersion(roomPx, top, ring): the largest sub-channel count up to top whose room fits in roomPx device px
// ai: (liz_pick), with what follows from it; `tight` a room too small even for the smallest, `squeezed` one that cannot
// ai: hold the picture's samples (reported, never silent). After init().
export function pickVersion(roomPx, top = VERSIONS.at(-1), ring = null) {
  const m = needM("pickVersion"), r = ring ?? F.RING_DEFAULT;
  const b = m._liz_pick(roomPx, roomPx, 1, r, Math.max(F.VERSION_MIN, Math.min(F.VERSION_MAX, Math.floor(top / F.STEP))));
  if (b < 0) throw lastError();
  const subch = F.STEP * b, n = N_FOR(subch), samples = SAMPLES(n, r);
  return { n, subch, ring: r, span: SPAN(n, r), version: b, samples, scale: roomPx / samples, needPx: ROOM_FOR(subch, r),
    cameraPx: CAMERA_PX_FOR(subch, r), whole: Math.max(1, Math.floor(roomPx / samples)), tight: ROOM_FOR(subch, r) > roomPx, squeezed: samples > roomPx };
}

// ai: THE SENDERS' BUNDLE (lizard.h liz_bundle_*, api/tar.cpp): a choice of files and folders as one payload, laid out
// ai: by the C. entries: [{ path, dir: true, mtime } | { path, blob, mtime }], '/' between a path's parts, relative, in
// ai: any order; mtime seconds, left out for none. One file alone is itself; anything else one tar whose parts are the
// ai: C's heads and the files' blobs by reference (no file's bytes copied or read here). Returns { name, size, files,
// ai: bundled, blob }. After init().
const u64 = (m, p) => m.HEAPU32[p >> 2] + m.HEAPU32[(p >> 2) + 1] * 2 ** 32;
// ai: THE TRANSFER'S SENDING END, the C's (lizard.h liz_tx over this module: core/tx/xfer_tx.cpp, every source block made
// ai: before the constructor returns, the plain module having no threads), for the checks and the lab that paint a file's
// ai: frames (the pages' sender is the threaded module's, lizard-web/send-worker.mjs). A file's bytes, its name, the source
// ai: block size's power of two (the C's choice unless given), the schedule's seed (a random one unless given), zstd
// ai: where the bytes are the default client's stream, the sender's name its description carries (none unless given). frameIds(n) takes the next n blocks of the schedule and gives
// ai: their ids (a Float64Array: a bare id is 40 bits); block(id, out) and toiFor(id) answer for the frame's ids; info is
// ai: liz_tx_info's (cycle, root, seed, sbLog2, sourceBlocks, length); K(c) source block c's source symbols.
export class Sender {
  constructor(bytes, { name = "", sbLog2 = -1, seed = null, zstd = false, sender = "" } = {}) {
    const m = needM("Sender"), n = m.lengthBytesUTF8(name) + 1, np = m._malloc(n);
    this.p = m._malloc(Math.max(1, bytes.length));
    m.HEAPU8.set(bytes, this.p);
    m.stringToUTF8(name, np, n);
    this.h = sbLog2 >= 0 ? m._liz_tx_new_sized(this.p, bytes.length, np, zstd ? 2 : 0, sbLog2) : m._liz_tx_new(this.p, bytes.length, np, zstd ? 2 : 0);
    m._free(np);
    if (!this.h) { m._free(this.p); throw lastError(); }
    if (seed != null && m._liz_tx_seed(this.h, seed >>> 0) < 0) throw lastError();
    // ai: the sender's name its description carries (lizard.h liz_tx_sender), no part of the file's TOI
    if (sender) {
      const sn = m.lengthBytesUTF8(sender) + 1, sp = m._malloc(sn);
      m.stringToUTF8(sender, sp, sn);
      const r = m._liz_tx_sender(this.h, sp);
      m._free(sp);
      if (r < 0) throw lastError();
    }
    this.blocks = new Map(); this.buf = 0; this.cap = 0;
  }
  get info() {
    const p = M._malloc(64);
    M._liz_tx_info_get(this.h, p);
    const dv = new DataView(M.HEAPU8.buffer, p, 64);
    const i = { length: Number(dv.getBigUint64(8, true)), sourceBlocks: dv.getUint32(16, true), cycle: dv.getUint32(20, true), root: hex(M.HEAPU8.slice(p + 24, p + 56)), seed: dv.getUint32(56, true), sbLog2: dv.getUint32(60, true) };
    M._free(p);
    return i;
  }
  K(c) { const { length, sbLog2 } = this.info, size = 2 ** sbLog2; return Math.ceil(Math.min(size, length - c * size) / F.PAYLOAD); }
  frameIds(n) {
    if (n > this.cap) { if (this.buf) M._free(this.buf); this.buf = M._malloc(n * BLOCK); this.cap = n; }
    if (M._liz_tx_next(this.h, n, this.buf) < 0) throw lastError();
    const b = M.HEAPU8.slice(this.buf, this.buf + n * BLOCK), ids = new Float64Array(n);
    this.blocks = new Map();
    for (let k = 0; k < n; k++) { ids[k] = idGet(b, k * BLOCK); this.blocks.set(ids[k], b.subarray(k * BLOCK, (k + 1) * BLOCK)); }
    return ids;
  }
  block(id, out) { out.set(this.blocks.get(id).subarray(F.ID_BYTES)); return out; }
  toiFor(id) { return toiGet(this.blocks.get(id), 0); }
  free() { if (!this.h) return; M._liz_tx_free(this.h); M._free(this.p); if (this.buf) M._free(this.buf); this.h = 0; }
}
// ai: BLAKE3 of bytes (b3sum's; src/xfer.h xfer_b3_hash), 32 bytes
export function blake3(bytes) {
  const m = needM("blake3"), p = m._malloc(Math.max(1, bytes.length)), o = m._malloc(32);
  m.HEAPU8.set(bytes, p);
  m._xfer_b3_hash(p, bytes.length, o);
  const r = m.HEAPU8.slice(o, o + 32);
  m._free(p); m._free(o);
  return r;
}
// ai: A session header's or a frame's blocks read by the C's receiving end (lizard.h liz_rx, in memory), for a check
// ai: that wants what the light said: frame(blocks) takes a frame's 376-byte blocks; header the description's name,
// ai: root (hex) and length once a session header was read, else null; data the file once whole, else null.
export class Receiver {
  constructor() { this.h = needM("Receiver")._liz_rx_new(0); if (!this.h) throw lastError(); this.buf = 0; this.cap = 0; this.v = M._malloc(20); }
  frame(blocks) {
    if (blocks.length > this.cap) { if (this.buf) M._free(this.buf); this.buf = M._malloc(blocks.length); this.cap = blocks.length; }
    M.HEAPU8.set(blocks, this.buf);
    if (M._liz_rx_frame(this.h, this.buf, blocks.length / BLOCK, this.v) < 0) throw lastError();
    const [seen, bad, judged, fresh, test] = M.HEAP32.subarray(this.v >> 2, (this.v >> 2) + 5);
    return { seen, bad, judged, fresh, test: !!test };
  }
  get progress() {
    const p = M._malloc(80);
    M._liz_rx_progress(this.h, p);
    const dv = new DataView(M.HEAPU8.buffer, p, 80);
    const r = { header: dv.getInt32(0, true) !== 0, done: dv.getInt32(4, true) !== 0, length: Number(dv.getBigUint64(8, true)), verified: dv.getUint32(36, true), rejected: dv.getUint32(40, true) };
    M._free(p);
    return r;
  }
  get header() { const p = this.progress; return p.header ? { name: M.UTF8ToString(M._liz_rx_meta(this.h, 0)), root: M.UTF8ToString(M._liz_rx_meta(this.h, 1)), length: p.length } : null; }
  get data() { const dp = M._malloc(8); try { if (M._liz_rx_data(this.h, dp, dp + 4)) return null; const a = M.HEAPU32[dp >> 2], n = M.HEAPU32[(dp + 4) >> 2]; return M.HEAPU8.slice(a, a + n); } finally { M._free(dp); } }
  free() { if (this.h) M._liz_rx_free(this.h); if (this.buf) M._free(this.buf); M._free(this.v); this.h = 0; }
}

// ai: REFRESH (2026-11-17), the senders' hold rule, the C's (core/tx/refresh.h; lizard.h liz_refresh_places,
// ai: liz_refresh_held), for a sender whose ids are its own (lizard-web/send-worker.mjs): every[r] the delay of code rate
// ai: r (0 8-PSK 4/5, 1 8-PSK 2/3, 2 6/7, 3 3/4, 4 2/3, 5 1/2), a whole number of pictures 1 to REFRESH_MAX (the word's largest delay, src/fmt.h).
// ai: In the frame painted seq-th a block repeats the id at its place in the frame before where there is one in this run
// ai: and its place's delay is past 1 and seq no multiple of it; every other block takes a new id.
export const REFRESH_MAX = F.DELAY_MAX;
// ai: six whole values 1 to REFRESH_MAX, 1 for anything else (a page's sliders, a tier each)
export const everyOf = (every) => TIER_RATES.map((_, r) => Math.max(1, Math.min(REFRESH_MAX, Math.round(+every?.[r]) || 1)));
// ai: the delays of a format's `blocks` places from the six (the default senders' layout, qpsk a QPSK sender's), an
// ai: Int32Array; null where its layout lays other than `blocks` (then nothing is held). After init().
export function refreshPlaces(subch, blocks, every, qpsk = false) {
  const m = needM("refreshPlaces"), e = m._malloc(4 * TIERS), p = m._malloc(4 * Math.max(1, blocks));
  try {
    m.HEAP32.set(everyOf(every), e >> 2);
    return m._liz_refresh_places(subch, qpsk ? 1 : 0, blocks, e, p) < 0 ? null : m.HEAP32.slice(p >> 2, (p >> 2) + blocks);
  } finally { m._free(e); m._free(p); }
}
// ai: the frame painted seq-th, `total` blocks (codes x the places): held[t] 1 where block t repeats the frame before's
// ai: (before: there is one of the same blocks)
export function refreshHeld(places, total, seq, before) {
  const m = needM("refreshHeld"), p = m._malloc(4 * Math.max(1, places.length)), h = m._malloc(Math.max(1, total));
  try {
    m.HEAP32.set(places, p >> 2);
    if (m._liz_refresh_held(p, places.length, total, BigInt(seq), before ? 1 : 0, h) < 0) throw lastError();
    return m.HEAPU8.slice(h, h + total);
  } finally { m._free(p); m._free(h); }
}
// ai: One run's state: the setting, the format's places and the frame before's ids. A new format (start, a re-pick) or
// ai: a stop forgets the frame before, so the next frame is new throughout. next(seq, total, take): the ids of the
// ai: frame painted seq-th, take(m) giving the m new ids in order (asked only for m > 0): { ids, fresh, m }, fresh[t] 1
// ai: where block t took a new id; the ids a Float64Array (a bare block id is 40 bits).
export class Refresh {
  constructor() { this.every = TIER_RATES.map(() => 1); this.subch = 0; this.blocks = 0; this.qpsk = false; this.places = null; this.prev = null; }
  setEvery(every) { this.every = everyOf(every); this.places = this.blocks ? refreshPlaces(this.subch, this.blocks, this.every, this.qpsk) : null; }
  setFormat(subch, blocks, qpsk = false) { this.subch = subch; this.blocks = blocks; this.qpsk = qpsk; this.places = refreshPlaces(subch, blocks, this.every, qpsk); this.prev = null; }
  reset() { this.prev = null; }
  next(seq, total, take) {
    const { places, prev } = this, laid = !!places && total % places.length === 0;
    const held = laid ? refreshHeld(places, total, seq, !!prev && prev.length === total) : new Uint8Array(total);
    const fresh = new Uint8Array(total), ids = new Float64Array(total);
    let m = 0;
    for (let t = 0; t < total; t++) { fresh[t] = held[t] ? 0 : 1; m += fresh[t]; }
    const got = m ? take(m) : null;
    for (let t = 0, k = 0; t < total; t++) ids[t] = fresh[t] ? got[k++] : prev[t];
    this.prev = ids;
    return { ids, fresh, m };
  }
}

// ai: THE GPU SENDER'S TABLES for the module's codec (the latest Lizard's), the native painter's own (core/tx/send_tables.cpp
// ai: through bindings/wasm/tables.cpp), for encodes of `frames` frames of `codes` symbols `gap` modules apart:
// ai: { why } where it cannot be painted, else the sizes (n, subch, blocks, npos, Vr, sdWords, q, sq, W, FW, RW, FS,
// ai: codes, gap in pixels, copy), the tables copied out (rows, uv, su, g, taps, pu, anch, tab: Uint32Array; tw:
// ai: Float32Array) and the plan's constants (P_DIMS, P_WORDS, G_WORDS, RSH_THREADS, RSH_BAND, BLOCK_BYTES). After init().
export function sendTables(frames, codes, gap) {
  const m = needM("sendTables"), j = JSON.parse(m.UTF8ToString(m._lizw_send_tables(frames, codes, gap)));
  if (j.why) return { why: j.why };
  const u32 = ([p, n]) => m.HEAPU32.slice(p >> 2, (p >> 2) + n);
  for (const k of ["rows", "uv", "su", "g", "taps", "pu", "anch", "tab"]) j[k] = u32(j[k]);
  j.tw = m.HEAPF32.slice(j.tw[0] >> 2, (j.tw[0] >> 2) + j.tw[1]);
  return j;
}

export function bundle(entries) {
  const m = needM("bundle"), b = m._liz_bundle_new(), q = m._malloc(24);
  try {
    for (const e of entries) {
      const len = m.lengthBytesUTF8(e.path) + 1, p = m._malloc(len);
      m.stringToUTF8(e.path, p, len);
      const k = m._liz_bundle_add(b, p, e.dir ? 1 : 0, BigInt(e.dir ? 0 : e.blob.size), e.mtime ?? NaN);
      m._free(p);
      if (k < 0) throw lastError();
    }
    if (m._liz_bundle_make(b, Date.now() / 1000, q) < 0) throw lastError();
    const size = u64(m, q), single = m.HEAP32[(q >> 2) + 2], files = m.HEAP32[(q >> 2) + 3], count = m.HEAP32[(q >> 2) + 4];
    const name = m.UTF8ToString(m._liz_bundle_name(b));
    if (single >= 0) return { name, size, files, bundled: false, blob: entries[single].blob };
    const parts = [];
    for (let e = 0; e < count; e++) {
      const h = m._liz_bundle_entry_get(b, e, q), item = m.HEAP32[(q >> 2) + 2], pad = m.HEAP32[(q >> 2) + 3], len = m.HEAP32[(q >> 2) + 4];
      parts.push(m.HEAPU8.slice(h, h + len));
      if (item >= 0) parts.push(entries[item].blob);
      if (pad) parts.push(new Uint8Array(pad));
    }
    parts.push(new Uint8Array(F.TAR_END));
    const blob = new Blob(parts);
    if (blob.size !== size) throw new Error(`bundle: ${blob.size} bytes laid out where the C counted ${size} (a file's size moved?)`);
    return { name, size, files, bundled: true, blob };
  } finally {
    m._free(q);
    m._liz_bundle_free(b);
  }
}
// ai: Where the camera's axis falls in the next image decoded (src/lizard_phy.h lizard_set_axis): [x, y] image px, or null
// ai: for the image's centre. Every decode sets it, so one frame's axis never stays for the next.
const setAxis = (axis) => {
  M._lizard_set_axis?.(axis ? axis[0] : NaN, axis ? axis[1] : NaN);
};

// Stage times since the last call, ms, summed over the decodes in between (slots: PROF_* in src/internal.h).
const STAGES = { luma: [0], grey: [1], finder: [2], mesh: [3], sample: [4], demap: [5, 7], fft: [6], ldpc: [8] };
export function prof() {
  const out = {};
  for (const [name, slots] of Object.entries(STAGES)) out[name] = slots.reduce((t, i) => t + M._ob_prof(i), 0);
  M._ob_prof_reset();
  return out;
}

// Where the heap break sits now. ALLOW_MEMORY_GROWTH only ever moves it up, and a growth copies the whole heap
// inside whichever decode asked for it, so a step here is a stall some decode has already been charged for.
export const heapTop = () => (M ? M._ob_heap_top() : 0);

// A camera frame's RGBA goes into wasm a strip at a time and comes out as luma there (vectorized). The heap then
// holds one byte a pixel and one strip, not four bytes a pixel: 4.4 MB less per decoder at 1080 x 1080.
const STRIP = 1 << 16;
let pStrip = 0;
// ai: The pilots the last decode read (src/lizard_phy.h lizard_pilot): { r, sd, r2, sd2, subch }, r of the even sub-channels
// ai: (bit 0 of the painted count: it flips picture to picture) and r2 of the odd (bit 1: every second picture) with
// ai: their standard errors and the sub-channels read, or null where none were read or the build predates them (OB_BUILD).
let pPilot = 0;
function pilotOf(get) {
  if (!get) return null;
  if (!pPilot) pPilot = M._malloc(16);
  const k = get(pPilot), o = pPilot >> 2;
  return k ? { r: M.HEAPF32[o], sd: M.HEAPF32[o + 2], r2: M.HEAPF32[o + 1], sd2: M.HEAPF32[o + 3], subch: k } : null;
}
function lumaOf(rgba, n) {
  pStrip ||= M._malloc(4 * STRIP);
  let p = 0;
  for (let off = 0; off < n; off += STRIP) {
    const c = Math.min(STRIP, n - off);
    M.HEAPU8.set(rgba.subarray(4 * off, 4 * (off + c)), pStrip);   // M.HEAPU8 afresh every time: the heap may have grown
    p = M._ob_luma_strip(pStrip, c, off, n);
  }
  return p;
}

// The test stream (src/xfer.h stream_fill): BLAKE3 of the block id (SHAKE256 until 2026-11-15). Both ends derive the same bytes from
// the id alone, so a receiver can check any block it decodes without knowing which frame it came
// from. It runs once per decoded block on the phone, so it lives in wasm, beside the transfer's own BLAKE3.
let pStream = 0, streamCap = 0;
export function streamBlock(id, len) {
  if (len > streamCap) { if (pStream) M._free(pStream); pStream = M._malloc(len); streamCap = len; }
  M._stream_fill_of(id, pStream, len);
  return M.HEAPU8.subarray(pStream, pStream + len);   // afresh every call: the heap may have grown
}
// ai: true where bytes are the test stream's for id (src/xfer.h stream_matches, 2026-11-15): compared as the stream is
// ai: made, 64 bytes at a time, so a file's block costs one BLAKE3 compression where streamBlock and a compare cost eight
let pMatch = 0, matchCap = 0;
export function streamMatches(id, bytes) {
  if (bytes.length > matchCap) { if (pMatch) M._free(pMatch); pMatch = M._malloc(bytes.length); matchCap = bytes.length; }
  M.HEAPU8.set(bytes, pMatch);
  return M._stream_matches_of(id, pMatch, bytes.length) === 1;
}
// ai: A frame's T blocks from its ids, laid out as the codec takes them (BLOCK bytes each): each its 12-byte id
// ai: (src/xfer.h: the bare id, then toi: a number, every block's, or toi(id), a sender's toiFor) and its payload,
// ai: payload(id, out) its PAYLOAD bytes, the test stream's (streamBlock) unless given. ids: the first of a run of T, or
// ai: the T ids (a Float64Array: a bare id is 40 bits). Into out, or a new buffer; returned.
export function frameBlocks(ids, T, { toi = 1, payload = null } = {}, out = new Uint8Array(T * BLOCK)) {
  for (let t = 0; t < T; t++) {
    const id = typeof ids === "number" ? ids + t : ids[t], o = t * BLOCK;
    idPut(out, o, id, typeof toi === "number" ? toi : toi(id));
    if (payload) payload(id, out.subarray(o + ID_BYTES, o + BLOCK));
    else out.set(streamBlock(id, PAYLOAD), o + ID_BYTES);
  }
  return out;
}
// ai: A receiver's judge of a frame's verified blocks from the light alone (core/rx/xfer_rx_core.h XferJudge's rule, the
// ai: engine's): the test stream's payload is a function of its id, so a frame is the test stream's when one of its
// ai: verified data blocks carries its id's bytes (a file's block does so with probability 2^-3752); every other verified
// ai: data block of that frame is then bad (the CRC let a wrong block through). A frame with none is a file's, or a test
// ai: frame whose every verified block is wrong, the one case not counted: the CRC alone judges it. frame(ok, blocks): ok[k]
// ai: set for each verified block k, at k * (payload + ID_BYTES). Returns got, the frame's every block not judged bad,
// ai: control blocks (a transfer's session header) included, as { id (bare), toi, bytes }; seen (got's count), bad; test,
// ai: whether the frame was judged the test stream's; judged, its data blocks held to the stream. Nothing kept from
// ai: frame to frame: which blocks are new is the caller's to say.
export function blockJudge(payload = PAYLOAD) {
  const B = payload + ID_BYTES;
  return {
    frame(ok, blocks) {
      let test = false, bad = 0;
      const got = [], data = [];
      for (let k = 0; k < ok.length; k++) {
        if (!ok[k]) continue;
        const o = k * B, id = idGet(blocks, o), toi = toiGet(blocks, o), bytes = blocks.slice(o + ID_BYTES, o + B);
        if (isControlId(id)) { got.push({ id, toi, bytes }); continue; }
        const same = streamMatches(id, bytes);
        if (same) test = true;
        data.push({ id, toi, bytes, same });
      }
      for (const d of data) if (test && !d.same) bad++; else got.push({ id: d.id, toi: d.toi, bytes: d.bytes });
      return { got, seen: got.length, bad, test, judged: test ? data.length : 0 };
    },
  };
}

// ai: A receiver told nothing (src/lizard_phy.h lizard_acquire_ring, src/wasm.c lizard_any_rx): it registers against the
// ai: rings (src/lizard_phy.h LIZARD_RING), reads the word there, and finishes the frame at the picture the word names, in whichever ring it was
// ai: painted (any ring may carry any picture). nmax: the largest picture it decodes, the ladder's largest unless given
// ai: (PICTURE_SIZES' last, 1728; a frame whose word names a larger picture is
// ai: found and its word read, but not finished). Its codecs are the module's own, apart from Lizard's, and replaced by
// ai: the next LizardAny.
export class LizardAny {
  constructor(nmax = PICTURE_SIZES.at(-1)) {
    this.blockBytes = M._lizard_any_setup(nmax);
    if (this.blockBytes < 0) throw new Error(`lizard any to n = ${nmax} rejected`);
    this.nmax = nmax;
    this.maxBlocks = M._lizard_any_max_blocks();
    this.pBlocks = M._malloc(this.maxBlocks * this.blockBytes); this.pOk = M._malloc(this.maxBlocks);
    this.pImg = 0; this.imgCap = 0;
  }
  // ai: A frame whose own word does not read is not decoded; nothing carries from frame to frame. Returns n (blocks
  // ai: decoded), ring (the ring that registered, 0 to 2, or -1), pictureN (the picture finished, 0 for none), fmt (the
  // ai: word this frame read, or null), builds (pictures built since the setup), ok and blocks (as many as the finished version's own codec carries,
  // ai: its rate profile's blocks), pilot (what the pilots read: { r, sd, r2, sd2, subch }, or null). rgba: img is a
  // ai: canvas's RGBA, made luma in wasm as Lizard.decode does.
  decode(img, iw, ih, { gamma = 1, rgba = false, axis = null } = {}) {
    setAxis(axis);
    let pLuma;
    if (rgba) pLuma = lumaOf(img, iw * ih);
    else { if (img.length > this.imgCap) { if (this.pImg) M._free(this.pImg); this.pImg = M._malloc(img.length); this.imgCap = img.length; } M.HEAPU8.set(img, this.pImg); pLuma = this.pImg; }
    const n = M._lizard_any_rx(pLuma, iw, ih, gamma, this.pBlocks, this.pOk), r = M._ob_last();
    const T = M._lizard_any_blocks();
    return { n, ring: M._lizard_any_which(), pictureN: M._lizard_any_n(), builds: M._lizard_any_builds?.() ?? 0, found: M.HEAP32[r >> 2],
      quad: Array.from({ length: 8 }, (_, k) => M.HEAPF32[(r + 8 + 4 * k) >> 2]),
      fmt: Lizard.fmtOf(M._lizard_any_fmt()), ok: M.HEAPU8.slice(this.pOk, this.pOk + T), blocks: M.HEAPU8.slice(this.pBlocks, this.pBlocks + T * this.blockBytes),
      msDetect: M.HEAPF32[(r + 52) >> 2], pilot: pilotOf(M._lizard_any_pilot_get) };
  }
  // ai: This object's heap buffers; the codecs are the module's, replaced by the next LizardAny.
  free() { for (const k of ["pBlocks", "pOk", "pImg"]) { if (this[k]) M._free(this[k]); this[k] = 0; } this.imgCap = 0; }
}

// The picture's codec (src/lizard_phy.c). mode: 1 (src/lizard_phy.h LIZARD_LDPC), the only code there is.
export class Lizard {
  // tiers: [[rate, blocks], ...] from the lowest frequencies outwards, in place of subch and rate: runs of blocks at
  // different code rates, every block with the same payload, so one at a lower rate takes more slots (src/lizard_phy.h
  // lizard_block_slots), in the fewest sub-channels that hold them.
  // span: modules across the picture, 0 for the default ring (src/lizard_phy.h LIZARD_RING_DEFAULT), 2 B for ring B (any other
  // span is refused).
  // bitmap: how a block's bits lie on its coefficients, src/lizard_phy.h LIZARD_BITMAP (the only map): left out, or that
  // number, which a spec may name; any other is refused. The border is always LIZARD's (ring, marks, band).
  constructor(n, subch, mode, { span = 0, tiers = null, bitmap } = {}) {
    if (mode !== 1) throw new Error(`lizard: mode ${mode}: 1 (soft LDPC) is the only code`);
    if (tiers) {
      // ai: six tiers a setup (src/lizard_phy.h LIZARD_TIERS), two numbers each (rate, blocks), after n and span
      if (tiers.length > TIERS) throw new Error(`lizard: ${tiers.length} tiers, a setup takes ${TIERS}`);
      const a = [...tiers, ...Array(TIERS).fill([0, 0])].slice(0, TIERS).flatMap(([r, b]) => [r, b]);
      this.blockBytes = M._lizard_setup_tiers(n, span, ...a);
    }
    else this.blockBytes = M._lizard_setup(n, subch, span);
    if (this.blockBytes < 0) throw new Error(`lizard ${n}/${tiers ? JSON.stringify(tiers) : subch}/${mode} rejected`);
    this.bitmap = M._lizard_bitmap_get();
    if (bitmap !== undefined && bitmap !== this.bitmap) throw new Error(`bit map ${bitmap} rejected: the codec's is ${this.bitmap}`);
    this.subch = M._lizard_subch();
    this.blocks = M._lizard_blocks(); this.side = M._lizard_side(); this.cell = M._lizard_cell();   // samples a module
    this.quiet = M._lizard_quiet();   // the margin the codec paints, modules (src/lizard_phy.h LIZARD_QUIET)
    // ai: the buffers hold the most blocks any layout of this codec holds (a decoded frame's word chooses its own)
    this.blocksMax = M._lizard_blocks_max();
    this.pBlocks = M._malloc(this.blocksMax * this.blockBytes); this.pOk = M._malloc(this.blocksMax);
    this.pDrive = M._malloc(4 * this.side * this.side); this.pImg = 0; this.imgCap = 0;
  }
  // A frame straight to the pixels a page paints (src/lizard_phy.h lizard_paint_rgba): RGBA, the codec's margin round it. The
  // view is into the wasm heap and good until the next call; a caller that keeps it copies it. ai: ink and paper
  // (0xRRGGBB, the code's colours; src/wasm.c lizard_tx_rgba): the grey along the line between them; black and white the grey.
  encodeRGBA(blocks, ink = 0x000000, paper = 0xFFFFFF) {
    this.fits(blocks);
    const W = this.side + 2 * this.quiet * this.cell, bytes = 4 * W * W;
    if (this.rgbaCap !== bytes) {
      if (this.pRGBA) M._free(this.pRGBA);
      this.pRGBA = M._malloc(bytes); this.rgbaCap = bytes;
      if (!this.pRGBA) { this.rgbaCap = 0; throw new Error("frame pixels: out of wasm memory"); }
    }
    M.HEAPU8.set(blocks, this.pBlocks);
    M._lizard_tx_rgba(this.pBlocks, this.pDrive, this.pRGBA, ink >>> 0, paper >>> 0);
    return { w: W, rgba: M.HEAPU8.subarray(this.pRGBA, this.pRGBA + bytes) };
  }
  // ai: The resampler encodeRGBA paints the picture with (src/lizard_phy.h lizard_resample_geom), for the lab (the web's GPU
  // ai: encoder takes the C's taps whole, sendTables): q pixels across the picture and its guard interval from drive pixel o on either axis (the
  // ai: drive is px a side, the RGBA quiet * cell more round it), i0[x] the first of the six picture samples pixel x
  // ai: reads (unwrapped: mod n) and w[6 x + t] their weights, both passes alike. Copies, good after the next setup.
  resampleGeom() {
    const p = M._malloc(24);
    try {
      if (M._lizard_rs_geom(p)) throw new Error("lizard_rs_geom: no resampler tables");
      const g = M.HEAP32.slice(p >> 2, (p >> 2) + 6), q = g[0];
      return { q, o: g[1], n: g[2], px: g[3], i0: M.HEAP32.slice(g[4] >> 2, (g[4] >> 2) + q), w: M.HEAPF32.slice(g[5] >> 2, (g[5] >> 2) + 6 * q) };
    } finally { M._free(p); }
  }
  // ai: The anchors' geometry in this configuration's symbol (src/lizard_phy.h lizard_anchor_geom, SPEC 6.13), in modules: a
  // ai: square's side, the ring's grid k (3, 5, 7) and seven first modules along either axis (the drive's: the RGBA adds
  // ai: quiet * cell), the ring's k first and the last repeated past them, so a painter testing seven runs paints the
  // ai: same square again.
  anchorGeom() {
    const p = M._malloc(32);
    try {
      const k = M._lizard_anchor_geom_get(p);
      if (!(k >= 3 && k <= 7)) throw new Error("lizard_anchor_geom: no setup");
      const g = M.HEAP32.slice(p >> 2, (p >> 2) + 8);
      return { side: g[0], k, m0: Array.from(g.slice(1)) };
    } finally { M._free(p); }
  }
  // Every buffer this object took from the wasm heap. One replaced without this leaves them there for the worker's
  // life: the heap never shrinks, and a receiver builds a new one on every config. The codec's own workspace
  // belongs to the module and is reused.
  free() {
    const out = (p) => { if (typeof p === "number") { if (p) M._free(p); } else if (p && typeof p === "object") Object.values(p).forEach(out); };
    for (const k of Object.keys(this)) if (/^p[A-Z]/.test(k)) { out(this[k]); this[k] = 0; }
    this.gridN = 0; this.imgCap = 0; this.rgbaCap = 0;
  }
  // ai: A frame's blocks are exactly blocks x blockBytes: the heap holds that many at pBlocks, and a longer array would
  // ai: be written over whatever follows it (2026-09-29, with the sender's GPU encoder).
  fits(blocks) {
    if (blocks.length !== this.blocks * this.blockBytes) throw new Error(`a frame is ${this.blocks} blocks of ${this.blockBytes} B, not ${blocks.length} B`);
  }
  encode(blocks) {
    this.fits(blocks);
    M.HEAPU8.set(blocks, this.pBlocks);
    M._lizard_tx(this.pBlocks, this.pDrive);
    return M.HEAPF32.slice(this.pDrive >> 2, (this.pDrive >> 2) + this.side * this.side);
  }
  // The word the last decode read out of the symbol's band, or null where it read none. This is all a receiver
  // that was told nothing goes on: the version and the layout's counts (sim/ob.mjs layoutOf), and the sender's
  // clock (fps, 0 a still; delay, its places' largest).
  // ai: The C's ob_fmt_t (src/fmt.h): the version, the six counts (TIER_RATES' order), fps and delay.
  static fmtOf(p) {
    if (!p) return null;
    const i = p >> 2;
    return { version: M.HEAP32[i], count: Array.from(M.HEAP32.subarray(i + 1, i + 1 + TIERS)), fps: M.HEAP32[i + 1 + TIERS], delay: M.HEAP32[i + 2 + TIERS] };
  }
  // ai: The sender's clock the next encode's word states (src/lizard_phy.h lizard_clock): fps 0 to 240 (0 a still),
  // ai: delay 1 to 30; 60 and 1 until set.
  setClock(fps, delay = 1) { if (M._lizard_clock_set(fps, delay)) throw new Error(`clock ${fps}/${delay}: fps 0 to 240, delay 1 to 30`); }
  // ai: The frame's layout the next encode paints (src/lizard_phy.h lizard_layout): [6/7, 3/4, 2/3, 1/2] blocks, the rest
  // ai: padded; `blocks` then the frame's.
  setLayout(k) { if (k.length === TIERS - 2) k = [0, 0, ...k]; if (k.length !== TIERS || M._lizard_layout_set(...k)) throw new Error(`layout ${k.join("/")}: no frame of ${this.subch} sub-channels`); this.blocks = M._lizard_blocks(); }
  // ai: The painted picture's count, 0 to 3 (the sender's count of painted pictures mod 4), which the next encode puts
  // ai: into the count pilots, bit 0 in the even sub-channels and bit 1 in the odd (src/lizard_phy.h lizard_parity;
  // ai: SPEC 7.3). 0 paints what every sender did before the pilots.
  setParity(c) { if (!M._lizard_parity_set || M._lizard_parity_set(c)) throw new Error(`count ${c}: 0 to 3, on a build with the signed pilots`); }
  // Measurement hooks: after measure(true), sent() is the bit pair (+1 / -1 per axis) the last encode put on every
  // coefficient and read() the coefficient the last decode found there, in order of frequency, 320 to a sub-channel.
  measure(on) { if (M._lizard_dbg(on ? 1 : 0)) throw new Error("lizard debug buffers"); }
  sent() { const p = M._lizard_dbg_sym(); return new Int8Array(M.HEAPU8.buffer, p, 2 * 320 * this.subch).slice(); }
  // Per block of the last decode: LDPC iterations (-1 never converged, -2 declined, 0 not tried) and the estimate made before decoding.
  // ai: the grid's shift the last decode read off the pilots and turned back, samples along u and v ([0, 0] where
  // ai: none was taken); read() holds the coefficients before that turn (2026-10-07, scripts/exp/rate_tiers.mjs)
  align() { this.pAlign ??= M._malloc(8); if (!M._lizard_align_get || !M._lizard_align_get(this.pAlign)) return [0, 0]; return Array.from(M.HEAPF32.subarray(this.pAlign >> 2, (this.pAlign >> 2) + 2)); }
  blockStats() { const pi = M._lizard_blk_its(), pe = M._lizard_blk_est() >> 2; return { its: Array.from(new Int8Array(M.HEAPU8.buffer, pi, this.blocks)), est: Array.from(M.HEAPF32.subarray(pe, pe + this.blocks)) }; }
  read() { const p = M._lizard_dbg_coef() >> 2; return M.HEAPF32.slice(p, p + 2 * 320 * this.subch); }
  decode(img, iw, ih, { gamma = 1, rgba = false, axis = null } = {}) {
    setAxis(axis);
    let pLuma = 0;
    if (rgba) pLuma = lumaOf(img, iw * ih);
    else { if (img.length > this.imgCap) { if (this.pImg) M._free(this.pImg); this.pImg = M._malloc(img.length); this.imgCap = img.length; } M.HEAPU8.set(img, this.pImg); pLuma = this.pImg; }
    const n = M._lizard_rx(pLuma, iw, ih, gamma, this.pBlocks, this.pOk), r = M._ob_last();
    // quad: the lattice corners the frame finder settled on, TL TR BR BL in image pixels (src/ob.h ob_result_t). A
    // locate pass needs it to know what to crop to.
    return { n, found: M.HEAP32[r >> 2], quad: Array.from({ length: 8 }, (_, k) => M.HEAPF32[(r + 8 + 4 * k) >> 2]),
      fmt: Lizard.fmtOf(M._lizard_fmt_rx_ptr()), ok: M.HEAPU8.slice(this.pOk, this.pOk + (this.blocks = M._lizard_blocks())), blocks: M.HEAPU8.slice(this.pBlocks, this.pBlocks + this.blocks * this.blockBytes),
      // mark: the best corner mark the finder saw, x, y and module size (src/ob.h), or null.
      mark: markOf(r), ...msOf(r),
      // ai: pilot: what the pilots read (src/lizard_phy.h lizard_pilot), { r, sd, r2, sd2, subch: the sub-channels read }, or null
      pilot: pilotOf(M._lizard_pilot_get) };
  }
  // The same decode in two halves (src/lizard_phy.h), for a caller that samples somewhere it has to wait for.
  // rxAcquire registers and hands back everything the sampler reads; rxFinish takes the grid up again. Between
  // the two this object holds one frame, so a caller with several in flight needs one Lizard each, which is what
  // the receiver's pool of workers already gives it.
  //
  // The image buffer must stay put until rxFinish: src/lizard_phy.c holds a pointer to it, not a copy. Since it is
  // this object's own pImg, the only way to break that is to call rxAcquire twice.
  rxAcquire(img, iw, ih, { gamma = 1, rgba = false, axis = null } = {}) {
    setAxis(axis);
    let pLuma = 0;
    if (rgba) pLuma = lumaOf(img, iw * ih);
    else { if (img.length > this.imgCap) { if (this.pImg) M._free(this.pImg); this.pImg = M._malloc(img.length); this.imgCap = img.length; } M.HEAPU8.set(img, this.pImg); pLuma = this.pImg; }
    this.pDims ??= M._malloc(16);
    this.pState ??= M._malloc(4 * Lizard.STATE);
    if (!M._lizard_rx_acquire(pLuma, iw, ih, gamma, this.pDims, this.pState)) return null;
    const d = M.HEAP32.subarray(this.pDims >> 2, (this.pDims >> 2) + 4), nx = d[0], ny = d[1], n = d[2];
    const st = M.HEAPF32.subarray(this.pState >> 2, (this.pState >> 2) + Lizard.STATE);
    let k = 0;
    const take = (q) => st.slice(k, k += q);
    const H = take(9), g0 = st[k++], step = st[k++];
    return { n, nx, ny, iw, ih, H, g0, step, nodeX: take(nx), nodeY: take(ny), nodeD: take(2 * nx * ny), lut: take(256) };
  }
  // ai: The registration with NOTHING of the frame copied in: the C registers on this object's own buffer, whatever it
  // ai: holds, so the nodes and the word it reads there mean nothing. It is a placeholder for a caller that hands
  // ai: rxFinish its own grid (gridView), the one thing rxFinish then reads. The buffer is this object's, never a null,
  // ai: so those reads land in its own memory and not at address zero.
  rxAcquireQuadNoImage(iw, ih, quad, orient = 0, score = 1, { gamma = 1 } = {}) {
    const n = iw * ih;
    if (n > this.imgCap) { if (this.pImg) M._free(this.pImg); this.pImg = M._malloc(n); this.imgCap = n; }
    this.pDims ??= M._malloc(16);
    this.pState ??= M._malloc(4 * Lizard.STATE);
    this.pQuad ??= M._malloc(32);
    M.HEAPF32.set(quad, this.pQuad >> 2);   // a raw export takes a pointer; an Array coerces to 0 and the C runs its own finder
    if (!M._lizard_rx_acquire_quad(this.pImg, iw, ih, gamma, this.pQuad, orient, score, this.pDims, this.pState)) return null;
    const d = M.HEAP32.subarray(this.pDims >> 2, (this.pDims >> 2) + 4), nx = d[0], ny = d[1], nn = d[2];
    const st = M.HEAPF32.subarray(this.pState >> 2, (this.pState >> 2) + Lizard.STATE);
    let k = 0;
    const take = (q) => st.slice(k, k += q);
    const H = take(9), g0 = st[k++], step = st[k++];
    return { n: nn, nx, ny, iw, ih, H, g0, step, nodeX: take(nx), nodeY: take(ny), nodeD: take(2 * nx * ny), lut: take(256) };
  }
  // The same registration from a quad found somewhere else.
  // The image is still needed: ob_acquire_quad reads the border for the track score, refines the corner nodes
  // and fills the mesh, so a GPU finder removes the SEARCH from the CPU and not the pixels.
  rxAcquireQuad(img, iw, ih, quad, orient = 0, score = 1, { gamma = 1, rgba = false, axis = null } = {}) {
    setAxis(axis);
    let pLuma = 0;
    if (rgba) pLuma = lumaOf(img, iw * ih);
    else { if (img.length > this.imgCap) { if (this.pImg) M._free(this.pImg); this.pImg = M._malloc(img.length); this.imgCap = img.length; } M.HEAPU8.set(img, this.pImg); pLuma = this.pImg; }
    this.pDims ??= M._malloc(16);
    this.pState ??= M._malloc(4 * Lizard.STATE);
    this.pQuad ??= M._malloc(32);
    M.HEAPF32.set(quad, this.pQuad >> 2);
    if (!M._lizard_rx_acquire_quad(pLuma, iw, ih, gamma, this.pQuad, orient, score, this.pDims, this.pState)) return null;
    const d = M.HEAP32.subarray(this.pDims >> 2, (this.pDims >> 2) + 4), nx = d[0], ny = d[1], n = d[2];
    const st = M.HEAPF32.subarray(this.pState >> 2, (this.pState >> 2) + Lizard.STATE);
    let k = 0;
    const take = (q) => st.slice(k, k += q);
    const H = take(9), g0 = st[k++], step = st[k++];
    return { n, nx, ny, iw, ih, H, g0, step, nodeX: take(nx), nodeY: take(ny), nodeD: take(2 * nx * ny), lut: take(256) };
  }
  // Where the sampled grid has to land, as a view on this object's heap. Handing the sampler this instead of a
  // fresh array is one 4 MB copy a frame saved, which at n = 1024 is most of what sampling elsewhere gains.
  gridView(n) {
    if (!this.pGrid || this.gridN !== n) {
      if (this.pGrid) M._free(this.pGrid);
      // A growth build returns 0 when the heap cannot grow, and a grid written from 0 would land on static data.
      this.pGrid = M._malloc(4 * n * n); this.gridN = n;
      if (!this.pGrid) { this.gridN = 0; throw new Error("grid: out of wasm memory"); }
    }
    return M.HEAPF32.subarray(this.pGrid >> 2, (this.pGrid >> 2) + n * n);
  }
  // What a GPU chain has to allocate for, the detrend basis it needs, and the coefficient table it indexes
  // the spectrum with (src/lizard_phy.c). All fixed for a transfer, so a caller reads them once.
  shape() {
    this.pShape ??= M._malloc(24);
    M._lizard_shape(this.pShape);
    const d = M.HEAP32.subarray(this.pShape >> 2, (this.pShape >> 2) + 6);
    return { n: d[0], bw: d[1], vblocks: d[2], subch: d[3], blocks: d[4], npos: d[5] };
  }
  tables() {
    const n = this.shape().n;
    this.pTab ??= M._malloc(4 * (6 * n + 2));
    M._lizard_tables_out(this.pTab);
    return M.HEAPF32.slice(this.pTab >> 2, (this.pTab >> 2) + 6 * n + 2);
  }
  posTable() {
    const { subch } = this.shape();
    return new Uint32Array(M.HEAP32.buffer, M._lizard_pos_ptr(), subch * 320).slice();
  }
  // Where the soft values have to land, as a view on this object's heap, and the decode finished from them.
  llrView() {
    const { subch } = this.shape();
    this.pLlr ??= M._malloc(subch * 320 * 2);
    this.pEst ??= M._malloc(subch * 4);
    return M.HEAPU8.subarray(this.pLlr, this.pLlr + subch * 320 * 2);
  }
  // est: one information estimate per sub-channel, which the decline gate reads. The GPU sends a2 and nv home
  // and the caller finishes it, so that arithmetic stays the C's.
  rxLdpc(est) {
    M.HEAPF32.set(est, this.pEst >> 2);
    const n = M._lizard_rx_ldpc(this.pLlr, this.pEst, this.pBlocks, this.pOk), r = M._ob_last();
    return { n, found: M.HEAP32[r >> 2], quad: Array.from({ length: 8 }, (_, k) => M.HEAPF32[(r + 8 + 4 * k) >> 2]),
      fmt: Lizard.fmtOf(M._lizard_fmt_rx_ptr()), ok: M.HEAPU8.slice(this.pOk, this.pOk + (this.blocks = M._lizard_blocks())), blocks: M.HEAPU8.slice(this.pBlocks, this.pBlocks + this.blocks * this.blockBytes),
      mark: markOf(r), ...msOf(r) };
  }
  // The code's own shape and its layered schedule, as an LDPC kernel allocates against it (the native hosts' core/dec/codes.h), plus which
  // slots each block owns (first, count: its first slot of the frame and its slots). Read once a configuration, not
  // once a frame.
  ldpcCode() {
    const pD = M._malloc(4 * 16);
    // lay = 0 asks for the dimensions only: ldpc_tables returns early on a null lay and writes nothing through
    // it. Passing a small buffer here instead smashes the heap, because the full schedule is mb + 1 + 2 * slots
    // ints and the function has no length to check against. That cost an afternoon: the corruption does not
    // fault, it just makes every later decode return nothing, which reads exactly like a bad capture.
    M._lizard_ldpc_tables(0, pD, 0);
    const d = M.HEAP32.subarray(pD >> 2, (pD >> 2) + 12);
    // ai: np the bits never sent (the 6/7 code's last 128 of the data, its known zeros, since 2026-11-01; core/dec/codes.h sentBit), nt = n - np the bits a block's slots carry
    const code = { n: d[0], k: d[1], m: d[2], z: d[3], zp: d[4], mb: d[5], kb: d[6], norm: d[7],
      slotsMax: d[8], slotsTotal: d[9], slots: d[10], np: d[11], nt: d[0] - d[11] };
    const pLay = M._malloc(4 * (code.mb + 1 + 2 * code.slots));
    M._lizard_ldpc_tables(0, pD, pLay);
    code.lay = M.HEAP32.slice(pLay >> 2, (pLay >> 2) + code.mb + 1 + 2 * code.slots);
    const pFirst = M._malloc(4 * this.blocks), pCount = M._malloc(4 * this.blocks);
    M._lizard_block_runs(pFirst, pCount);
    const first = M.HEAP32.slice(pFirst >> 2, (pFirst >> 2) + this.blocks);
    const count = M.HEAP32.slice(pCount >> 2, (pCount >> 2) + this.blocks);
    for (const q of [pD, pLay, pFirst, pCount]) M._free(q);
    return { code, first, count };
  }
  // ai: The soft word values the last decode or rxAcquire read off the band (src/lizard_phy.h lizard_fmt_soft): { cells, q }
  // ai: with q 4 x cells long, side * cells + cell, > 0 dark; null where the read stopped at its contrast floor.
  fmtSoft() {
    this.pFmtS ??= M._malloc(4 * 4096);
    const cells = M._lizard_fmt_soft_out(this.pFmtS);
    return cells ? { cells, q: M.HEAPF32.slice(this.pFmtS >> 2, (this.pFmtS >> 2) + 4 * cells) } : null;
  }
  // ai: the word the last decode or fmtCheck took ({ version, count }), or null
  fmtRx() { return Lizard.fmtOf(M._lizard_fmt_rx_ptr()); }
  // The format word from soft values read on the device, [ok, q0..]: feeds fmtOf and nothing in the decode.
  fmtCheck(q) {
    this.pFmtQ ??= M._malloc(4 * 4096);
    M.HEAPF32.set(q, this.pFmtQ >> 2);
    return M._lizard_fmt_check_out(this.pFmtQ);
  }
  rxFinish() {
    const n = M._lizard_rx_finish(this.pGrid ?? 0, this.pBlocks, this.pOk), r = M._ob_last();
    return { n, found: M.HEAP32[r >> 2], quad: Array.from({ length: 8 }, (_, k) => M.HEAPF32[(r + 8 + 4 * k) >> 2]),
      fmt: Lizard.fmtOf(M._lizard_fmt_rx_ptr()), ok: M.HEAPU8.slice(this.pOk, this.pOk + (this.blocks = M._lizard_blocks())), blocks: M.HEAPU8.slice(this.pBlocks, this.pBlocks + this.blocks * this.blockBytes),
      mark: markOf(r), ...msOf(r) };
  }
}
// ai: What ob_last holds (src/ob.h ob_result_t, its fields' offsets): the finder's best corner mark, and the stage times.
const markOf = (r) => { const m = [64, 68, 72].map((o) => M.HEAPF32[(r + o) >> 2]); return m[2] > 0 ? m : null; };
const msOf = (r) => ({ msDetect: M.HEAPF32[(r + 52) >> 2], msSample: M.HEAPF32[(r + 56) >> 2], msDecode: M.HEAPF32[(r + 60) >> 2] });
// What ob_test_sample and lizard_rx_acquire write: H, g0, step, the mesh nodes (OB_MAX_NODES = 40 each way) and
// their shifts, the decoder's gamma table, and one trailing ms the test hook uses.
Lizard.STATE = 9 + 2 + 2 * 40 + 2 * 40 * 40 + 256 + 1;
