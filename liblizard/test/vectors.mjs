// ai: The SPEC.md conformance vectors (4.7 the track, 4.9 one corner, 5.2 and 5.3 through the painted cells, 6.12 P2 to P4,
// ai: 7.4, 7.10, 7.10) against one build,
// ai: plus digests over the ladder (layout cells at five rates, the drive, the coefficient order) to diff between two
// ai: builds of today's interface (lizard_setup's three arguments, n, subch and span, since 2026-11-06).
//   node test/vectors.mjs [path/to/ob.mjs]      from liblizard/, about 20 s; default build/ob.mjs, the codec's module
import { createHash } from "node:crypto";
import { resolve } from "node:path";

const path = process.argv[2] ?? "build/ob.mjs";
const M = await (await import(resolve(path))).default();
// ai: a block and its payload, bytes (src/xfer.h XFER_BLOCK, XFER_PAYLOAD)
const BLOCK = 376, PAYLOAD = BLOCK - 12;
const sha = (u8) => createHash("sha256").update(u8).digest("hex");
const hex = (u8) => Buffer.from(u8).toString("hex");
let fails = 0;
const want = (name, got, exp) => { const ok = got === exp; if (!ok) fails++; console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${got}${ok ? "" : `  (SPEC ${exp})`}`); };

// ai: span 2B names ring B, 0 the default ring (the 128 since 2026-10-01). SPEC 6.12's vectors and the ladder's digests
// ai: are the 64 ring's, so it is named: span 128.
const setup = (n, subch, span = 128) => M._lizard_setup(n, subch, span);
// ai: The tree's ladder (2^k and 3 x 2^k since 2026-09-27, 1152 and 1280 since 2026-10-29): a build from before it
// ai: cannot build the sizes added since.
// ai: the border's depths (src/layout.h through the build): the band's rows the two inside OB_THIN, the reserve and the
// ai: picture's first depth OB_MARGIN
const { N_FOR: nFor, VERSIONS, OB_MARGIN, OB_THIN } = await import(resolve("sim/ob.mjs"));
const TD = OB_THIN - 2;
console.log(`${path}: lizard_setup takes ${M._lizard_setup.length} arguments`);

// ai: (int)(v * 255 + 0.5) clamped, in float32 as lizard_paint_rgba's scalar path does it (SPEC 6.8, Painting).
const grey = (v) => { const t = Math.fround(Math.fround(v * 255) + 0.5); const i = Math.trunc(t); return i < 0 ? 0 : i > 255 ? 255 : i; };

// ai: again = false encodes on the codec already set up, whose block bytes the ladder loop holds.
let blockBytes = 0;
function encode(n, subch, fill, again = true, span = 128) {
  const B = again ? setup(n, subch, span) : blockBytes;
  if (B < 0) throw new Error(`setup ${n}/${subch} refused`);
  const T = M._lizard_blocks(), side = M._lizard_side();
  if (M._lizard_dbg(1)) throw new Error("dbg");
  const pB = M._malloc(T * B), pD = M._malloc(4 * side * side);
  const blocks = new Uint8Array(T * B);
  fill(blocks, B, T);
  M.HEAPU8.set(blocks, pB);
  M._lizard_tx(pB, pD);
  const drive = M.HEAPF32.slice(pD >> 2, (pD >> 2) + side * side);
  const sym = new Int8Array(M.HEAPU8.buffer, M._lizard_dbg_sym(), 2 * 322 * subch).slice();   // ai: LIZARD_SUB 322 coefficients a sub-channel
  M._lizard_dbg(0); M._free(pB); M._free(pD);
  return { B, T, side, drive, slots: Uint8Array.from(sym, (s) => (s < 0 ? 1 : 0)) };
}
const pack = (bits) => { const o = new Uint8Array(Math.ceil(bits.length / 8)); bits.forEach((b, i) => { if (b) o[i >> 3] |= 0x80 >> (i & 7); }); return o; };
const greyRow = (e, y, x0, k) => Array.from({ length: k }, (_, i) => grey(e.drive[y * e.side + x0 + i])).join(" ");
const greySquare = (e, a, b) => { const o = new Uint8Array((b - a) * (b - a)); let q = 0; for (let y = a; y < b; y++) for (let x = a; x < b; x++) o[q++] = grey(e.drive[y * e.side + x]); return o; };

// ai: A symbol's cell map (SPEC 4.1: S x S modules, src/layout.h CELL_* a module, CELL_WORD on the word's cells) for
// ai: subch sub-channels in ring B at a layout (null the default senders'; the six counts, or the four QPSK ones, through _lizard_layout_set) and a
// ai: clock [fps, delay] (_lizard_clock_set).
// ai: version 4's layout in the word vectors (4.9, 5.2, 5.3): the default senders' until 2026-11-27 evening (8-PSK 2/3 x 5,
// ai: 6/7 x 2, 3/4 x 3, 1/2 x 1), pinned when the default became QPSK alone, as test/fmt_test.c's VEC states it
const V4 = [0, 5, 2, 3, 0, 1];
function cellMap(subch, B, layout = null, clock = [60, 1]) {
  if (setup(nFor(subch), subch, 2 * B) < 0) throw new Error(`setup ${subch} sub-channels, ring ${B}`);
  if (layout && M._lizard_layout_set(...(layout.length === 4 ? [0, 0, ...layout] : layout))) throw new Error(`layout ${layout}`);
  if (M._lizard_clock_set(...clock)) throw new Error(`clock ${clock}`);
  const pDims = M._malloc(24);
  M._ob_test_mesh_tables_out(pDims, 0, 0, 0, 0);
  const d = M.HEAP32.slice(pDims >> 2, (pDims >> 2) + 5), S = d[2];
  const pX = M._malloc(4 * d[0]), pY = M._malloc(4 * d[1]), pK = M._malloc(S * S), pMark = M._malloc(4 * d[0] * d[1]);
  M._ob_test_mesh_tables_out(pDims, pX, pY, pK, pMark);
  const kind = M.HEAPU8.slice(pK, pK + S * S);
  [pDims, pX, pY, pK, pMark].forEach((p) => M._free(p));
  return { S, kind };
}
// ai: module t of side s's band at its outer row, depth TD (6; 5 before 2026-11-28) (0 top, 1 right, 2 bottom, 3 left; t
// ai: counted as 4.1 counts a side's modules)
const bandAt = (S, s, t) => [[t, TD], [S - 1 - TD, t], [t, S - 1 - TD], [TD, t]][s];
// ai: each side's word cells in order, dark = 1 (a cell two modules along the band)
function wordCells({ S, kind }) {
  const sides = [];
  for (let s = 0; s < 4; s++) {
    const bits = [];
    for (let t = 0; t < S; t++) { const [x, y] = bandAt(S, s, t), k = kind[y * S + x]; if (k & 8) { bits.push((k & 3) === 2 ? 1 : 0); t++; } }
    sides.push(bits);
  }
  return sides;
}
const nibbles = (bits) => bits.join("").match(/.{1,4}/g).join(" ");

// ai: 4.7, the timing track: the hash's four steps for side 0's pair 0, cells 0 to 15 of each side by the hash, and every
// ai: track cell of 64 sub-channels (version 4) painted in each ring held to the hash (a band cell from module OB_MARGIN, 16, of its side, OB_THIN_RESERVE,
// ai: two modules a cell, the word's cells skipped, track cell j the j-th of the rest).
{
  const steps = (s, p) => {
    const v1 = (Math.imul(Math.imul(s, 4099) + p, 2654435761) + 40503) >>> 0, v2 = (v1 ^ (v1 >>> 15)) >>> 0;
    const v3 = Math.imul(v2, 2246822519) >>> 0, v4 = (v3 ^ (v3 >>> 13)) >>> 0;
    return [v1, v2, v3, v4];
  };
  const dark = (s, j) => (steps(s, j >> 1)[3] ^ j) & 1;
  want("4.7 side 0 pair 0, v at each step", steps(0, 0).map((v) => v.toString(16).padStart(8, "0")).join(" "), "00009e37 00009e36 c6b2271a c6b4128b");
  ["1010 1010 1001 1010", "1010 0110 1010 0110", "0101 0110 1010 0101", "0110 1001 0101 0110"].forEach((exp, s) =>
    want(`4.7 side ${s} track cells 0..15`, nibbles(Array.from({ length: 16 }, (_, j) => dark(s, j))), exp));
  for (const B of [64, 128, 256]) {
    const L = cellMap(64, B);
    let n = 0, off = 0;
    for (let s = 0; s < 4; s++) {
      let j = 0;
      for (let t = OB_MARGIN; t < L.S - OB_MARGIN; t += 2) {
        const [x, y] = bandAt(L.S, s, t), k = L.kind[y * L.S + x];
        if (k & 8) continue;
        if (((k & 3) === 2 ? 1 : 0) !== dark(s, j)) off++;
        n++; j++;
      }
    }
    want(`4.7 ring ${B}: painted track cells unlike the hash`, `${off} of ${n}`, `0 of ${2 * B}`);
  }
}

// ai: 4.9, one corner: 64 sub-channels (version 4) in the 64 ring at the counts 0/5/2/3/0/1 (the default senders' until
// ai: 2026-11-27 evening, pinned since), 60 a second, delay 1. The top-left
// ai: corner, modules x 0 to 37 and y 0 to 17, and the band's outer row along each side, drawn from the cell map: W / w a
// ai: word cell dark / light; T / t a track cell (the band, depth TD or TD + 1, from module OB_MARGIN to S - OB_MARGIN - 1); # / .
// ai: any other dark / light module; g a guard module (a picture cell short of OB_MARGIN: depth 13 to 15, LIZARD_CP), P
// ai: the picture (depth OB_MARGIN on).
{
  const L = cellMap(64, 64, V4), S = L.S;
  const rows = [TD, TD + 1, S - 2 - TD, S - 1 - TD], band = (x, y) => (rows.includes(y) && x >= OB_MARGIN && x < S - OB_MARGIN) || (rows.includes(x) && y >= OB_MARGIN && y < S - OB_MARGIN);
  const ch = (x, y) => {
    const k = L.kind[y * S + x], d = Math.min(x, y, S - 1 - x, S - 1 - y);
    if (k & 8) return (k & 3) === 2 ? "W" : "w";
    if ((k & 3) === 2) return band(x, y) ? "T" : "#";
    if ((k & 3) === 1) return band(x, y) ? "t" : ".";
    return d >= OB_MARGIN ? "P" : "g";
  };
  const corner = Array.from({ length: 18 }, (_, y) => Array.from({ length: 38 }, (_, x) => ch(x, y)).join(""));
  want("4.9 corner, x 0..37, y 0..17", corner.join("|"), [
    "......................................",
    "......................................",
    "..####################################",
    "..####################################",
    "..##..................................",
    "..##..................................",
    "..##..######....TTttTTttwwwwwwwwTTttTT",
    "..##..######....TTttTTttwwwwwwwwTTttTT",
    "..##..######..........................",
    "..##..######..........................",
    "..##..######..........................",
    "..##..######..........................",
    "..##..................................",
    "..##.........ggggggggggggggggggggggggg",
    "..##.........ggggggggggggggggggggggggg",
    "..##.........ggggggggggggggggggggggggg",
    "..##..tt.....gggPPPPPPPPPPPPPPPPPPPPPP",
    "..##..tt.....gggPPPPPPPPPPPPPPPPPPPPPP",
  ].join("|"));
  [
    "..##..######....TTttTTttwwwwwwwwTTttTTttwwwwwwwwTTttttTTWWwwWWWWTTttTTttwwwwWWWWTTttttTTWWWWwwwwTTttttTTWWwwWWwwttTTttTTWWWWWWWWttTTTTttWWwwWWWW....######..##..",
    "..##..######....TTttTTttwwwwwwwwttTTTTttwwwwwwwwTTttTTttwwwwWWwwttTTTTttWWWWwwwwTTttttTTwwwwwwWWttTTttTTWWwwWWwwttTTTTttwwWWwwwwTTttttTTWWWWwwWW....######..##..",
    "..##..######....ttTTttTTwwwwWWWWttTTTTttWWWWWWwwTTttTTttWWwwWWwwttTTttTTwwWWwwwwTTttTTttwwWWWWwwttTTTTttwwWWWWwwttTTttTTwwwwWWWWttTTttTTWWWWWWww....######..##..",
    "..##..######....ttTTTTttwwwwWWwwTTttttTTwwwwWWWWttTTttTTwwwwwwWWttTTTTttWWWWwwwwttTTTTttwwwwwwwwTTttTTttwwWWWWWWttTTTTttwwwwwwwwttTTTTttWWwwwwww....######..##..",
  ].forEach((exp, s) => want(`4.9 band at depth ${TD}, side ${s}`, Array.from({ length: S }, (_, t) => ch(...bandAt(S, s, t))).join(""), exp));
}

// ai: 5.3, the placement: 5.2's fourth and fifth vectors (64 sub-channels at the counts 0/5/2/3/0/1, 60 a second, delay
// ai: 1, in the 64 and the 128 ring), each side's word cells in order.
for (const [B, exp] of [
  [64, ["0000 0000 1011 0011 1100 1010 1111 1011", "0000 0000 0010 1100 0001 1010 0100 1101", "0011 1110 1010 0100 0110 0110 0011 1110", "0010 0011 0001 1100 0000 0111 0000 1000"]],
  [128, ["0000 0000 1011 0011 1111 0111 0100 1001 1001 0010 1101 1000 0011 1010 1100 0010", "0000 0000 0010 1100 0011 0000 1110 0101 0011 1000 1001 0111 0001 1100 1111 0001",
    "0011 1110 1000 1000 0000 0101 0101 0111 1010 1011 0101 0001 0111 1101 1111 1000", "0010 0011 1011 0110 0110 1010 0010 0010 1111 1001 0010 0001 0101 0110 0110 1100"]],
]) wordCells(cellMap(64, B, V4)).forEach((bits, s) => want(`5.3 ring ${B} side ${s} word cells`, nibbles(bits), exp[s]));

// ai: 5.2's words, each symbol painted in the ring named, the word read back out of the layout's cells: word cell c
// ai: of side s is the c-th CELL_WORD cell along the band (depth TD), dark = 1, and shows bit 7 - c mod 8 of byte
// ai: 4 floor(c / 8) + s (5.3).
{
  // ai: [subch, ring, layout (null the default senders'; the six counts through _lizard_layout_set), the clock
  // ai: [fps, delay] (60 and 1 the codec's until set, _lizard_clock_set), the painted codeword (the mask on)], the words of
  // ai: test/fmt_test.c's VEC (the C's own; the 24-column block's six tiers since 2026-11-27, RS(n, 6) under the mask, versions to 72);
  // ai: since 2026-11-26 RS(n, 5) under the mask, no magic; from 2026-11-23 the 40 bits the index alone behind the magic 0x4C,
  // ai: RS(n, 6) (a 35-bit index and its CRC-5, the 3/4 filling, from 2026-11-22; the 32-bit static word and RS(n, 5)
  // ai: before)
  for (const [subch, B, layout, clock, exp] of [
    [512, 64, [0, 0, 32, 22, 12, 11], [60, 1], "0031de15e5474b53e4f360385840978b"],
    [1024, 64, [0, 0, 73, 41, 21, 21], [60, 1], "0bbbd2ed196789b68f22bcab54982b98"],
    [576, 64, [0, 0, 43, 22, 11, 12], [60, 4], "0063fb2dcd7da14ecd296727814634b6"],
    [64, 64, V4, [60, 1], "00003e23b32ca41cca1a6607fb4d3e08"],
    [64, 128, V4, [60, 1], "00003e23b32c88b6f730056a49e557229238abf9d89751213a1c7d56c2f1f86c"],
    [256, 256, [0, 17, 6, 10, 4, 5], [30, 2], "0000db289504f36bb294daad5addf2190b1fdd5d948c7cd6964b09ec84697dfbde97da3b4110131379a40da7e30fd4663ff4a9d298043a3b8a2a0cef83ec7522"],
    [1152, 64, [0, 0, 120, 0, 0, 50], [240, 30], "17a077a7d6a89323eb409cffeaf1d9a8"],
    [16, 64, [1, 0, 1, 1, 0, 0], [30, 2], "00003e005837c7e06d912f82efc9fbf1"],
    [1152, 128, [288, 0, 0, 0, 0, 0], [0, 1], "19a52f110b8a390d9dd8b662d66ec2efebf53ab1e4ca17e94938ebd3b9cce208"],
  ]) {
    const sides = wordCells(cellMap(subch, B, layout, clock));
    const cw = new Uint8Array(exp.length / 2);
    for (let k = 0; k < cw.length; k++) for (let b = 0; b < 8; b++) cw[k] |= (sides[k % 4][8 * Math.floor(k / 4) + b] ?? 0) << (7 - b);
    want(`5.2 ${subch} sub-channels, ring ${B}${layout ? ` layout ${layout}` : ""} clock ${clock} (${sides[0].length} word cells a side)`, hex(cw), exp);
  }
}
// ai: 6.12 P2, 64 sub-channels (version 4), every payload byte zero: n 384 in the 128 ring: side 576, pxm 2, the picture resampled by 4/3
// ai: from pixel 32, the resampled square [26, 550) (modules 13 to 274: the picture and its 3-module guard,
// ai: LIZARD_CP = 3), the anchors (SPEC 6.13) 5 x 5 of 6 modules from modules 39, 90, 141, 192, 243 (7 x 7 of 4 until
// ai: 2026-11-09). On the border of 2026-11-28 every picture vector here is the one before it a module further in
// ai: (side 572, the picture from pixel 30 and its square [24, 548) on the border of 15): the picture, guard and anchors
// ai: byte for byte, the border alone moved.
// ai: (32 sub-channels at n 256 in the 64 ring until 2026-11-01, 16 sub-channels until 2026-10-31.)
{
  const e = encode(384, 64, () => {}, true, 256);
  want("P2 slot bits sha256", sha(e.slots), "39d4954fbe9a72623fe05f9c6d3c1cedb9a662d23165b1e2b4f4fec9c87125d5");
  want("P2 packed first 16", hex(pack(e.slots).subarray(0, 16)), "01003e000fbc43e2faffffde808c1807");
  want("P2 drive side", String(e.side), "576");
  want("P2 drive row 32 cols 32..35", Array.from(e.drive.subarray(32 * 576 + 32, 32 * 576 + 36), (v) => v.toFixed(7)).join(", "), "0.7240761, 0.8344430, 0.9512076, 1.0000000");
  want("P2 grey row 32 cols 32..47", greyRow(e, 32, 32, 16), "185 213 243 255 255 181 116 140 215 254 223 157 113 129 178 199");
  want("P2 grey row 347 cols 347..362", greyRow(e, 347, 347, 16), "134 44 59 144 191 173 144 149 157 119 53 30 80 154 198 215");
  want("P2 grey row 83 cols 76..91 (anchor 0, 0)", greyRow(e, 83, 76, 16), "125 144 255 255 0 0 0 255 255 0 0 0 255 255 26 9");
  const sq = greySquare(e, 26, 550);
  want("P2 square sha256", sha(sq), "775a1f194bb5ca4ae4e422e7e82e9b72fefba49f34c58e1fad9eb672b5f93e9f");
  want("P2 square zeros / 255s", `${sq.filter((v) => v === 0).length} / ${sq.filter((v) => v === 255).length}`, "5973 / 6568");
  // ai: (2026-11-18: the border's word moved with its 32 bits, version, counts and CRC-4; 9c086111... with a rate code that
  // ai: day, 8dd1f3c8... the RS(n, 5) word before)
  want("P2 whole drive sha256", sha(greySquare(e, 0, 576)), "9a9d53b583287f134a95de8670f4fe0e067b4332f0de0747c632af2ecb694c2b");   // ai: (7d5ee1d2... on the border of 15 before 2026-11-28)
}
// ai: 6.12 P3, 64 sub-channels (version 4), every payload byte zero: n 384 in the 64 ring, side 480, pxm 3 (a copy), the picture
// ai: from pixel 48, the resampled square [39, 441), the anchors (SPEC 6.13) 3 x 3 of 4 modules from modules 35, 78,
// ai: 121 (7 x 7 of 2 until 2026-11-09; side 474, pixel 45, [36, 438) and 34, 77, 120 on the border of 15).
{
  const e = encode(nFor(64), 64, () => {});
  want("P3 slot bits sha256", sha(e.slots), "39d4954fbe9a72623fe05f9c6d3c1cedb9a662d23165b1e2b4f4fec9c87125d5");
  want("P3 packed first 16 (P2's)", hex(pack(e.slots).subarray(0, 16)), "01003e000fbc43e2faffffde808c1807");
  want("P3 drive side", String(e.side), "480");
  want("P3 grey row 48 cols 48..63", greyRow(e, 48, 48, 16), "186 231 255 247 137 135 236 255 173 115 151 186 151 101 107 143");
  want("P3 grey row 110 cols 103..118 (anchor 0, 0)", greyRow(e, 110, 103, 16), "117 156 255 255 0 0 0 255 255 0 0 0 255 255 204 91");
  want("P3 square sha256", sha(greySquare(e, 39, 441)), "b4d90ff9edc29115b7121b50a42d63573ada123b8e13093c8c71133d39769dfc");
  want("P3 whole drive sha256", sha(greySquare(e, 0, 480)), "d7e147cb618f2ba3c0997939ef4f561d1b66e337843f51087820e4ad25ba2c87");   // ai: (fc34b3b6... on the border of 15 before 2026-11-28; 0472f801... with a rate code 2026-11-18, 6e1dd56c... before)
}
// ai: 6.12 P4, 64 sub-channels (version 4), every payload byte zero: n 384 in the 256 ring, side 544, pxm 1, the picture resampled by 4/3
// ai: into 512 pixels from pixel 16 (P2's picture pixels but where the anchors differ), the resampled square [13, 531),
// ai: the anchors (SPEC 6.13) 7 x 7 of 8 modules from modules 49, 122, 195, 268, 341, 414, 487, the word RS(64, 6) (side
// ai: 542, pixel 15, [12, 530) and 48 to 486 on the border of 15).
{
  const e = encode(384, 64, () => {}, true, 512);
  const g = M._malloc(32); M._lizard_anchor_geom_get(g);
  want("P4 anchors: side, first modules", Array.from(M.HEAP32.subarray(g >> 2, (g >> 2) + 8)).join(" "), "8 49 122 195 268 341 414 487");
  M._free(g);
  want("P4 slot bits sha256 (P3's)", sha(e.slots), "39d4954fbe9a72623fe05f9c6d3c1cedb9a662d23165b1e2b4f4fec9c87125d5");
  want("P4 drive side", String(e.side), "544");
  want("P4 drive row 16 cols 16..19 (P2's at 32, 32)", Array.from(e.drive.subarray(16 * 544 + 16, 16 * 544 + 20), (v) => v.toFixed(7)).join(", "), "0.7240761, 0.8344430, 0.9512076, 1.0000000");
  want("P4 grey row 16 cols 16..31", greyRow(e, 16, 16, 16), "185 213 243 255 255 181 116 140 215 254 223 157 113 129 178 199");
  want("P4 grey row 301 cols 301..316", greyRow(e, 301, 301, 16), "127 157 153 161 219 255 255 255 198 130 77 30 3 36 123 200");
  want("P4 grey row 52 cols 47..58 (anchor 0, 0)", greyRow(e, 52, 47, 12), "223 137 255 255 0 255 255 0 255 255 214 207");
  const sq = greySquare(e, 13, 531);
  want("P4 square sha256", sha(sq), "3664c813fb0280629663f993dcf857b94f03cec0345d7da76b9231f9c4f2d674");
  want("P4 square zeros / 255s", `${sq.filter((v) => v === 0).length} / ${sq.filter((v) => v === 255).length}`, "4985 / 6944");
  want("P4 whole drive sha256", sha(greySquare(e, 0, 544)), "b1ab8063194dd23b85fa492bbb49e39a623fbfdb2bd95bef4b3d0ad2db12abd6");   // ai: (642afaef... on the border of 15 before 2026-11-28)
}
// ai: 7.4, 64 sub-channels, version 4 (6/7 x 5, 3/4 x 3, 2/3 x 1 and 1/2 x 1 from data slots 0, 3,584, 7,168, 10,752,
// ai: 14,336, 17,920, 22,016, 26,112, 30,208 and 34,816 to the frame's 40,960: the default senders' since 2026-11-27,
// ai: QPSK alone that evening (the 8-PSK 2/3 x 5 first before), the 24-column block, an exact fill, no padding; in every sub-channel coefficient 0 the count pilot and
// ai: 160 the reference, the blocks over the other 320 in order (318 of 320 before the 644-slot sub-channel, 2026-11-27);
// ai: the pilots apart from the blocks since 2026-11-21; 32 sub-channels until 2026-11-01, 16 sub-channels until
// ai: 2026-10-31), block b = id b LE32 then byte j = j mod 256: each block's CRC-64 and its first 128 data slots (an
// ai: 8-PSK block's as the measure hook gives them, each axis's sign), the first two sub-channels' four pilot slots at
// ai: counts 0 and 3, and every frame slot packed.
{
  // ai: data slot ds's frame slot: sub-channel j's data coefficient r is its coefficient 1 + r below the reference, 2 + r
  // ai: past it (src/lizard_phy.c pb_fcoef), LIZARD_SUB 322 coefficients a sub-channel
  const SUB = 322, DSUB = 320;
  const frameSlot = (ds) => { const dc = ds >>> 1, j = Math.floor(dc / DSUB), r = dc - DSUB * j; return 2 * (SUB * j + (r < 159 ? 1 + r : 2 + r)) + (ds & 1); };
  const fill = (blocks, B, T) => { for (let b = 0; b < T; b++) { blocks[b * B] = b; for (let j = 0; j < B - 4; j++) blocks[b * B + 4 + j] = j & 255; } };
  const e = encode(384, 64, fill);
  M._lizard_parity_set(3);
  const e3 = encode(384, 64, fill, false);
  M._lizard_parity_set(0);
  const data = (x, from, n) => Uint8Array.from({ length: n }, (_, i) => x.slots[frameSlot(from + i)]);
  const pilots = (x) => [0, 1].map((j) => [0, 160].map((c) => `${x.slots[2 * (SUB * j + c)]}${x.slots[2 * (SUB * j + c) + 1]}`).join(" ")).join(" | ");
  const blk = (b) => { const u = new Uint8Array(BLOCK); u[0] = b; for (let j = 0; j < BLOCK - 4; j++) u[4 + j] = j & 255; return u; };
  const WANT = [
    { at: 0, crc: "0xC10AE17FCBDDECE7", head: "1f72954531e2b74320012846272a0144" }, { at: 3584, crc: "0x987A53D0E548735F", head: "d07a42103cd81c1db7d220dfc1994fb5" }, { at: 7168, crc: "0x73EB842196F6D397", head: "27839c2199a01c0b4fd7b33eacd2c6bd" }, { at: 10752, crc: "0x2A9B368EB8634C2F", head: "8f77fc444038e3d4098dcc66057e5915" },
    { at: 14336, crc: "0x24905AAB8BEE3408", head: "0d345df0265edac2c2ad493a65b76de2" }, { at: 17920, crc: "0x7DE0E804A57BABB0", head: "44269d5fa0205af63b6e8427882b99fc" }, { at: 22016, crc: "0x96713FF5D6C50B78", head: "c70a32fa9bdf566f5466253fb5bbb276" }, { at: 26112, crc: "0xCF018D5AF85094C0", head: "94dd2ce99364f201d200c3ba53435435" },
    { at: 30208, crc: "0x8A67E7BFB1DFFB36", head: "75e2fbf95fa43c1a3bbe27649d9ffb04" }, { at: 34816, crc: "0xD31755109F4A648E", head: "532b7141371c062ea8fe60c50b4957ed" },
  ];
  want("7.4 blocks", `${e.T}`, `${WANT.length}`);
  WANT.forEach((w, b) => {
    const p = M._malloc(BLOCK + 8); M.HEAPU8.set(blk(b), p);
    M._ob_test_crc_hash(p, BLOCK, p + BLOCK);
    want(`7.4 block ${b} CRC-64`, "0x" + hex(M.HEAPU8.subarray(p + BLOCK, p + BLOCK + 8)).toUpperCase(), w.crc);
    M._free(p);
    want(`7.4 block ${b} data slots 0..127 (data slots ${w.at}..)`, hex(pack(data(e, w.at, 128))), w.head);
  });
  want("7.4 pilots of sub-channels 0 and 1 (count x y, reference x y) at count 0", pilots(e), "00 11 | 01 11");
  want("7.4 pilots of sub-channels 0 and 1 (count x y, reference x y) at count 3", pilots(e3), "11 11 | 10 11");
  want("7.4 frame slots packed sha256", sha(pack(e.slots)), "97cf3be7543b3208a32a02ee32c479cd6762f61830f93c3b22e739d884bffcb0");
}
// ai: 7.10 and 7.11, the transfer: each of 7.10's files (byte i = i mod 251) a send of its own under its description's TOI,
// ai: its session header under 0x5E55105A17C0 + its index: the TOI, the description's bytes, SHA-256 of the 460-byte
// ai: session header, the values made source block by source block combining to the root and not with a bit of the last changed;
// ai: BLAKE3's 1 KiB chunks' chaining values; 7.11's key rule on vector.bin's description; the packed form; names cut; the ids.
{
  const put = (b) => { const p = M._malloc(Math.max(1, b.length)); M.HEAPU8.set(b, p); return p; };
  const enc = new TextEncoder(), SESSION0 = 0x5e55105a17c0, toiHex = (t) => "0x" + t.toString(16).toUpperCase().padStart(12, "0");
  const file = (n) => Uint8Array.from({ length: n }, (_, i) => i % 251);
  const cvOf = (bytes, c, k) => { const p = put(bytes), o = M._malloc(32); M._xfer_sb_cv(p, bytes.length, c, k, o); const v = M.HEAPU8.slice(o, o + 32); M._free(p); M._free(o); return v; };
  const rootOf = (f, k) => {
    const C = f.length ? Math.ceil(f.length / 2 ** k) : 0, cvs = new Uint8Array(32 * C), o = M._malloc(32);
    for (let c = 0; c < C; c++) cvs.set(cvOf(f.subarray(c * 2 ** k, Math.min(f.length, (c + 1) * 2 ** k)), c, k), 32 * c);
    if (C >= 2) { const pc = put(cvs); M._xfer_root(pc, C, o); M._free(pc); } else { const pf = put(f); M._xfer_b3_hash(pf, f.length, o); M._free(pf); }
    const root = M.HEAPU8.slice(o, o + 32); M._free(o);
    return { root, cvs, C };
  };
  const toiOf = (d) => { const p = put(d), t = M._xfer_toi_of_wasm(p, d.length); M._free(p); return t; };
  const describe = (len, k, root, name = "", compression = 0) => {
    const pr = put(root), nm = enc.encode(name), pn = put(nm), out = M._malloc(1024), n = M._xfer_desc_write_of(out, len, k, pr, pn, nm.length, compression);
    const d = n < 0 ? new Uint8Array(0) : M.HEAPU8.slice(out, out + n); [pr, pn, out].forEach((p) => M._free(p));
    return d;
  };
  const header = (d) => { const pd = put(d), ph = M._malloc(PAYLOAD); M._xfer_session_write_of(ph, pd, d.length); const h = M.HEAPU8.slice(ph, ph + PAYLOAD); [pd, ph].forEach((p) => M._free(p)); return h; };
  // ai: xfer_desc_read under a session's TOI: "refused", else its critical flag, compression and derived TOI
  const read = (d, self) => {
    const pd = put(d), sc = M._malloc(44), r = M._xfer_desc_parse(pd, d.length, self, sc, 0, 0), v = new Int32Array(M.HEAPU8.buffer, sc, 11).slice(); [pd, sc].forEach((p) => M._free(p));
    return r ? "refused" : `critical ${v[8]} compression ${v[7]} toi ${toiHex((v[10] >>> 0) * 2 ** 32 + (v[9] >>> 0))}`;
  };
  const W = {
    0: ["0x8D3F19D8EFAE", "a303160400055820af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "484abd9c209301791b440a91cd2194a752bedc683765cf481100cfd1a82fb5ae"],
    1025: ["0xA1BA9CEE1449", "a3030b04190401055820d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444", "ab666b761779fc58e997c1e7b71fb62cc1086fe9f1de7aef328805b876a528a2"],
    8193: ["0x773AC31C842D", "a3030a04192001055820bab6c09cb8ce8cf459261398d2e7aef35700bf488116ceb94a36d0f5f1b7bc3b", "776cf212724d82f2ef391daa316635f3ac166f61906ac2e83069be858417d03f"],
    31744: ["0x8718B45605A9", "a4030a04197c0005582062b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47066a766563746f722e62696e", "63039f94cf9a0e153ac743df779f02c1864dc09697fb84c7ffb13483c7cca067"],
    102400: ["0xC84630CA74E7", "a3030a041a00019000055820bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085", "da8161432dd817a32b19379a5dd551085b74c912028177ef6aa804d121894977"],
  };
  [[0, 22], [1025, 11], [8193, 10], [31744, 10, "vector.bin"], [102400, 10]].forEach(([len, k, name], i) => {
    const { root, cvs, C } = rootOf(file(len), k), d = describe(len, k, root, name ?? "");
    want(`7.10 ${len} B TOI`, toiHex(toiOf(d)), W[len][0]);
    want(`7.10 ${len} B description`, hex(d), W[len][1]);
    want(`7.10 ${len} B session header sha256`, sha(header(d)), W[len][2]);
    want(`7.10 ${len} B description read under ${toiHex(SESSION0 + i)}`, read(d, SESSION0 + i), `critical 0 compression 0 toi ${W[len][0]}`);
    if (C < 2) return;
    if (k === 10) want(`7.10 ${len} B source block 1's chaining value`, hex(cvs.subarray(32, 64)), "5b1f23b8390368a2c15095910389d1b716eb52a6dfd34d0aa66a22a21b761ca7");
    const pc = put(cvs), pr = put(root), ok = M._xfer_root_check(pc, C, pr) === 0;
    M.HEAPU8[pc + 32 * (C - 1)] ^= 1;
    const wrong = M._xfer_root_check(pc, C, pr) === 0; [pc, pr].forEach((p) => M._free(p));
    want(`7.10 ${len} B values combine to the root, not with a bit of the last changed`, `${ok} ${wrong}`, "true false");
  });
  const f = file(31744);
  want("7.10 chunk 0's chaining value", hex(cvOf(f.subarray(0, 1024), 0, 10)), "5c9e654411e393d1f4bec710ccd5bc5669ab177d610a0eb691fcfee92fb4e8b1");
  want("7.10 chunk 30 of the 31,744-byte file", hex(cvOf(f.subarray(30720, 31744), 30, 10)), "a6b76fabdd73c356e0a57cd84e53c562b819b21f140425029385c1574fe985f7");
  want("7.10 chunk 8 of the 8,193-byte file", hex(cvOf(file(8193).subarray(8192), 8, 10)), "0c89b23aaf0f396fe25995d42f7d6f3c7b1e18b59d9c778b06688325f44016de");
  // ai: 7.10's ids: the bare id in bytes 0 to 4, the TOI in 5 to 10, byte 11 reserved; the kind by the bare id
  for (const [toi, sbn, esi, bytes, kind] of [[1, 0, 0, "000000000001000000000000", 0], [1, 1, 5, "050000010001000000000000", 0], [1, 65534, 16777215, "fffffffeff01000000000000", 0],
    [1, 65535, 0, "000000ffff01000000000000", 1], [1, 65535, 1, "010000ffff01000000000000", -1], [0xc0c18f62683c, 1, 5, "05000001003c68628fc1c000", 0],
    [0xc0c18f62683c, 0, 31, "1f000000003c68628fc1c000", 0], [0x5e55105a17c3, 65535, 0, "000000ffffc3175a10555e00", 1]]) {
    const bare = M._xfer_id_of(sbn, esi), b = Buffer.alloc(12); b.writeUIntLE(bare, 0, 5); b.writeUIntLE(toi, 5, 6);
    want(`7.10 id TOI ${toiHex(toi)} SBN ${sbn} ESI ${esi}`, `${hex(b)} ${M._xfer_kind_of(bare)}`, `${bytes} ${kind}`);
  }
  // ai: 7.11: vector.bin's description under its session's TOI and under its own as the session's; a pair after its last
  const v = describe(31744, 10, rootOf(f, 10).root, "vector.bin"), S = SESSION0 + 3;
  want("7.11 vector.bin under its own TOI as the session's", read(v, 0x8718b45605a9), "refused");
  // ai: the sender's name (-2, "LIZARD") no part of the TOI: vector.bin's own; -2 not a text string refused; -3 an unknown elective
  for (const [label, pair, exp] of [["2: true", [0x02, 0xf5], "critical 1 compression 0 toi 0x98268C57FDBE"], ["-3: true", [0x22, 0xf5], "critical 0 compression 0 toi 0x16EC287108A2"],
    ["-1: 7", [0x20, 0x07], "critical 0 compression 7 toi 0x60084FCC7AB6"], ["-1: true", [0x20, 0xf5], "refused"], ["3: 10 again", [0x03, 0x0a], "refused"],
    ['-2: "LIZARD"', [0x21, 0x66, 0x4c, 0x49, 0x5a, 0x41, 0x52, 0x44], "critical 0 compression 0 toi 0x8718B45605A9"], ["-2: true", [0x21, 0xf5], "refused"]]) {
    const x = new Uint8Array(v.length + pair.length); x.set(v); x[0]++; x.set(pair, v.length);
    want(`7.11 vector.bin with {${label}} after its last`, read(x, S), exp);
  }
  const z = describe(31744, 10, rootOf(f, 10).root, "vector.bin.zst", 1);
  want("7.11 vector.bin.zst's description", `${z.length} ${hex(z.subarray(z.length - 17))}`, "60 6e766563746f722e62696e2e7a73742001");
  want("7.11 vector.bin.zst's session header sha256", sha(header(z)), "4f5da1fb1700dc5fdbef183138f7623790c742f3f2d9856cd7e676aacee27976");
  for (const [nm, exp] of [["a".repeat(296) + ".pdf", "a".repeat(251) + ".pdf"], ["c".repeat(292) + ".tar.zst", "c".repeat(247) + ".tar.zst"], ["b".repeat(300), "b".repeat(255)]]) {
    const b = enc.encode(nm), p = put(b), o = M._malloc(255), n = M._xfer_name_cut_of(p, b.length, o), got = Buffer.from(M.HEAPU8.slice(o, o + n)).toString(); [p, o].forEach((q) => M._free(q));
    want(`7.11 a ${b.length}-byte name (${nm.slice(-8)}) cut`, got === exp ? `${n} B as the SPEC` : got, `${exp.length} B as the SPEC`);
  }
}

// ai: The whole ladder, to diff between builds: every format's cell map (word cells included), its drive on a fixed
// ai: payload, and its coefficient order.
{
  const cells = createHash("sha256"), drives = createHash("sha256"), order = createHash("sha256");
  const pDims = M._malloc(24), pX = M._malloc(4 * 64), pY = M._malloc(4 * 64), pMark = M._malloc(4 * 64 * 64);
  for (const subch of VERSIONS) {
    const n = nFor(subch);
    if ((blockBytes = setup(n, subch)) < 0) throw new Error(`setup ${n}/${subch}`);
    {
      M._ob_test_mesh_tables_out(pDims, 0, 0, 0, 0);
      const d = M.HEAP32.subarray(pDims >> 2, (pDims >> 2) + 5), w = d[2], h = d[3];
      const pK = M._malloc(w * h);
      M._ob_test_mesh_tables_out(pDims, pX, pY, pK, pMark);
      // ai: nx, ny, w, h, corner (the layout's thin flag, always 1, sat before the corner until 2026-10-25)
      const dd = Array.from(M.HEAP32.subarray(pDims >> 2, (pDims >> 2) + 5));
      cells.update(JSON.stringify([subch, dd])).update(M.HEAPU8.subarray(pK, pK + w * h))
        .update(M.HEAPU8.subarray(pX, pX + 4 * dd[0])).update(M.HEAPU8.subarray(pY, pY + 4 * dd[1])).update(M.HEAPU8.subarray(pMark, pMark + 4 * dd[0] * dd[1]));
      M._free(pK);
    }
    const e = encode(n, subch, (blocks) => { for (let k = 0; k < blocks.length; k++) blocks[k] = (k * 37 + subch) & 255; }, false);
    drives.update(new Uint8Array(e.drive.buffer));
    const pp = M._lizard_pos_ptr();
    order.update(M.HEAPU8.subarray(pp, pp + 4 * 322 * subch));   // ai: LIZARD_SUB 322 coefficients a sub-channel
  }
  console.log(`ladder cells ${cells.digest("hex").slice(0, 16)}  drives ${drives.digest("hex").slice(0, 16)}  order ${order.digest("hex").slice(0, 16)}`);
}
console.log(fails ? `${fails} FAILED` : "all SPEC vectors ok");
process.exit(fails ? 1 : 0);
