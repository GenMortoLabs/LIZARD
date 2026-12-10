// The format word: the one thing in the border that carries information, and the only thing a receiver cannot
// derive for itself. It says WHICH FORMAT the symbol is (its version and the layout of its blocks) and its sender's clock.
//
// It carries the version because that is what precedent carries. QR's format word is 15 bits, 5 of data (error
// level and mask) and 10 of BCH, drawn twice. Aztec's mode message is 28 bits compact, 7 of data (layers and
// codeword count) with Reed-Solomon over the rest. Neither says anything about the TRANSFER: a QR symbol's mode
// indicator and character count live in the data stream, inside the payload's own error correction. LIZARD's do
// the same. Sub-channels are 16 * version, the picture size is the smallest that holds them (sim/ob.mjs
// N_FOR), the mode is always LDPC, the code rates are the four codes at the counts the word states, and the fountain's
// header is payload.
//
// It carries the sender's clock (2026-11-22): the pictures a second it paints, a whole number 0 to 240 (0 a still
// picture: a print, or one picture with no clock), and the largest delay of its block places (Refresh: a place takes a
// new block every whole number of pictures, 1 to 30), so a receiver knows from any one frame how fast the picture
// changes and how slowly its slowest place does (fps / delay pictures a second, 8 at the top). A still states no delay
// (it has no refresh; read back as 1). No decode reads either; the phase lock measures the period itself. A whole
// number: a sender on a 59.94 Hz display states 60.
//
// Why one code over every word cell (2026-09-24). The band has W word cells a side, B / 2 in ring B: 32, 64 and
// 128 over the three rings (2B + 32 modules a side). Whole copies of an 8-byte word summed before RS spent the extra
// cells on averaging; a word as long as the band spends them on parity, RS(W / 2, 5), so a side lost to glare is
// W / 8 erasures out of W / 2 - 5 roots: two faded sides read in every ring, three in the 128 and 256 (src/fmt.c,
// test/fmt_test.c; SPEC.md 5.4).
//
// Why six data bytes and a mask (2026-11-26; five on 2026-11-27 for the exact fills of 30-column blocks, six again
// that day for the 24-column blocks' six tiers). The word is six bytes, the frame's whole configuration and the
// sender's clock, so every frame names itself, under 10, 26 and 58 roots; nothing else (a known byte would be one root of
// detection and nothing more, and a false word costs one frame's decode, its blocks failing their CRC-64, never a byte
// of a file). The codeword is XORed with OB_FMT_MASK's bytes (ob_fmt_mask: the format's
// whitening sequence, PRBS-23 from the all-ones state, its first 8 x bytes bits, most significant first) before it is
// painted and after it is read: the code is linear, so without it a band read flat (every cell one level) would be the
// all-zero codeword, a word (index 0). Under the mask a flat band reads as the mask, which is no codeword: garbage. A
// format that changes the picture is another format and masks its word with another sequence, which this decoder reads
// as garbage too (SPEC 5.5). The erasure steps end on one root (ob_fmt_decode).
//
// The 48 bits, most significant first, are the word's index alone: enumerative coding of everything the
// word states at once, configuration x 7,201 + k, the clock k 0 for a still and 1 + (fps - 1) x 30 + delay - 1 for fps 1
// to 240, so OB_FMT_CONFIGS x 7,201 values, 2^47.12 of the 48 bits (an index past the last is refused). The
// configuration is the version and the frame's six block counts, the tiers inner first: 8-PSK at the 4/5 and 2/3 codes
// (optional: a sender may paint none), then QPSK at 6/7, 3/4, 2/3 and 1/2: every layout whose blocks fill the version's
// data slots exactly (ob_fmt_layout; no padding: every block a whole number of OB_FMT_UNIT slots, and a version 20 of
// them), OB_FMT_CONFIGS of them (2^34.31). Its own index numbers them in the order of the version, then the first five
// counts in that order, each ascending, the 1/2 count the rest (ob_fmt_index). The layouts of a room of r units are
// counted by the exact tables Ek (the last k tiers' layouts filling r exactly, k 1 to 6), OB_FMT_ROOM_MAX + 1 entries
// each; the tables and the versions' sums are built once, by running sums, the first time the index is taken (fmt.c
// tables, a few us: no table is stored).
// The sender chooses the counts, as a broadcast's scheduler does (DVB-T2's and ATSC 3.0's signalling state each stream's
// blocks or cells as integers), and every receiver reads and checks them: no receiver works a layout out. No CRC and
// no magic: the word's check is the index's range and Reed-Solomon's own (the erasure steps keep one root); a false
// word costs one frame's decode, its blocks failing their CRC-64, never a byte of a file. Its history: until 2026-11-18 a
// version byte, a rate byte and two extension bytes kept at 0; that day the counts as plain fields (the version less 4
// in 6 bits, the 6/7 count in 8, the 2/3 and 1/2 in 7 each, with a CRC-4 over those 28 bits, after a rate code tried and
// dropped); from 2026-11-22 the index and the clock, a 35-bit index under a CRC-5 with the 3/4 blocks filling the rest
// of the frame (4,702,481 configurations), the clock (configuration x 241 + fps) x 30 + delay - 1 until 2026-11-23 (a
// still taking 30 delays where it has none); since 2026-11-23 every layout, the CRC's five bits spent on the fourth
// count; the magic 0x4C ahead of the 40 bits from 2026-11-15, its byte a root and the mask in its place on 2026-11-26,
// then a data byte again that day for the fifth tier (8-PSK at the 3/4 code); on 2026-11-27 the tier at the 2/3 code
// (a whole 6 units), the sub-channel 322 coefficients (640 data slots), exact fills alone and the index back in 40 bits
// (the sixth byte had numbered layouts that left slots padded); then that day the 24-column block (376 B and its CRC,
// 3,072 bits) and six tiers, 8-PSK at 4/5 innermost, in units of 512 slots, the index in 48 bits again.
//
// Why it is not an anchor count. Counting anchors was built and measured on 2026-09-21: the version as the
// number of edge marks a side, three corner marks QR-style, no word at all. It works in a good capture and it
// costs what the word never did. The marks have to be 16 modules to be detected (a 12-module edge mark has a
// 2-module core, under the detector's floor), which pushes the border from 15 to 19; and five a side blank a
// quarter of the timing track. Measured over the standard twelve cells: fill 0.3 fell from 2521 B on 16 of 16
// frames to 381 B on 8, 45 degrees lost 24%, the phone cell 18%. The version was read on 93 of 129 captures
// against the word's 99 of 99, and a miscount loses every block of the frame where a missed word loses nothing.
// A count has no error correction and no way to gain any; Reed-Solomon does.
#ifndef OB_FMT_H
#define OB_FMT_H
#include <stdint.h>

// OB_FMT_DATA: the word's data bytes, the 48-bit index. An index past the last word is refused.
// OB_FMT_VERSION_MIN, OB_FMT_VERSION_MAX: the versions a word states, 1 to 96, the version being sub-channels / 16
// (lizard_phy.h LIZARD_STEP): 16 to 1536 sub-channels. The configurations to 96, with every clock, are 2^47.12 of the 48
// bits; versions to 106 fit them, 107's would not. An enumerated word keeps no room free: what a later format would add (another
// tier multiplies a version's layouts by about its room) needs a word of its own.
// OB_FMT_SLOTS: a version's data slots, 16 sub-channels of 640 (lizard_phy.h LIZARD_STEP x 2 LIZARD_SUB, less each
// sub-channel's two pilots).
// OB_FMT_UNIT: the slots every block is a whole number of, 512 (a version 20): the 8-PSK 4/5's 5, the 8-PSK 2/3's 6,
// the 6/7 code's 7, the 3/4's 8, the 2/3's 9 and the 1/2's 12 (fmt.c refuses a code that is not); OB_FMT_ROOM_MAX the
// most a version holds (version 96's 1,920). Version 96 holds at most 384, 320, 274, 240, 213 and 160 blocks of one tier.
// OB_FMT_CONFIGS: the configurations, every version's layouts that fit (ob_fmt_layout), the index's range.
// OB_FMT_FPS_MAX: the clock's largest, 240 pictures a second (0 a still). OB_FMT_DELAY_MAX: the largest delay a word
// states, 30 pictures. OB_FMT_CLOCKS: the clocks a word states, 1 + 240 x 30: a still, then every fps 1 to 240 with
// every delay.
// OB_FMT_BYTES: the shortest word, RS(16, 6), the 64 ring's, and OB_FMT_SIDE_CELLS the cells a side it needs.
// OB_FMT_BYTES_MAX: the longest a band holds, RS(64, 6), the 256 ring's (W = 128). A wider border paints its remaining
// word cells light.
enum { OB_FMT_DATA = 6, OB_FMT_BYTES = 16, OB_FMT_BYTES_MAX = 64,
       OB_FMT_SIDE_CELLS = 32, OB_FMT_VERSION_MIN = 1, OB_FMT_VERSION_MAX = 96, OB_FMT_SLOTS = 10240,
       OB_FMT_UNIT = 512, OB_FMT_ROOM_MAX = OB_FMT_SLOTS * OB_FMT_VERSION_MAX / OB_FMT_UNIT,
       OB_FMT_FPS_MAX = 240, OB_FMT_DELAY_MAX = 30, OB_FMT_CLOCKS = 1 + OB_FMT_FPS_MAX * OB_FMT_DELAY_MAX };
#define OB_FMT_CONFIGS 21265303312ull
// ai: The six tiers in the order their blocks are packed from the frame's first slot (inner first), a word's six counts
// ai: in this order. A tier's rate (OB_TIER_RATE) names its modulation and code: an LDPC rate index (ldpc.h: 2 1/2, 3 2/3,
// ai: 4 3/4, 5 4/5, 6 6/7) for QPSK, OB_RATE_8PSK more for 8-PSK (15 and 13: 8-PSK at the 4/5 and 2/3 codes);
// ai: ob_rate_code takes the code back. OB_TIER_NAME the tiers' names in the tools and stats.
enum { OB_TIER_845 = 0, OB_TIER_823 = 1, OB_TIER_67 = 2, OB_TIER_34 = 3, OB_TIER_23 = 4, OB_TIER_12 = 5, OB_TIERS = 6, OB_RATE_8PSK = 10 };
extern const int OB_TIER_RATE[OB_TIERS];
extern const char *const OB_TIER_NAME[OB_TIERS];
static inline int ob_rate_code(int rate) { return rate % OB_RATE_8PSK; }
static inline int ob_rate_bits(int rate) { return rate >= OB_RATE_8PSK ? 3 : 2; }   // ai: sent bits a coefficient

// A word: the version and count[6], the 8-PSK 4/5, 8-PSK 2/3, 6/7, 3/4, 2/3 and 1/2 blocks; the sender's clock, fps (0 to 240, 0 a
// still) and delay (1 to 30, its places' largest; a still states none, and a word read back says 1).
typedef struct { int version, count[OB_TIERS], fps, delay; } ob_fmt_t;

// A block's slots at a tier's rate: two a coefficient, a QPSK block its code's sent bits (ldpc.h nt: 3584, 4096, 4608,
// 6144), an 8-PSK block twice its coefficients, ceil(nt / 3) (2560 at the 4/5 code, 1,280 coefficients; 3072 at the 2/3,
// 1,536); 0 for a rate with no code.
int ob_block_slots(int rate);
// 1 where a version's counts make a frame: each 0 or more, the sum of each count times its blocks' slots
// (ob_block_slots) exactly its version x OB_FMT_SLOTS data slots (no padding); 0 otherwise, or a version out of range.
int ob_fmt_layout(int version, const int count[OB_TIERS]);
// A configuration's index, 0 to OB_FMT_CONFIGS - 1 (the order above), or -1 where it makes no frame (ob_fmt_layout);
// and the configuration of an index: 0, or -1 for an index past the last.
int64_t ob_fmt_index(int version, const int count[OB_TIERS]);
int ob_fmt_config(int64_t index, int *version, int count[OB_TIERS]);
// The layouts of every version before `version` (1 to OB_FMT_VERSION_MAX + 1; OB_FMT_CONFIGS past the last): the
// index's version sums, for a reader that splits an index elsewhere (the GPU's).
uint64_t ob_fmt_before(int version);
// The last k tiers' layouts filling a room of r units exactly (OB_FMT_UNIT slots, 0 to OB_FMT_ROOM_MAX), k 1 to
// OB_TIERS: the 1/2 count alone (k 1: 1 where 12 units divide r), the 2/3 and 1/2 (2), ..., every tier (6).
uint32_t ob_fmt_room(int k, int r);
// The word's six data bytes (the 48 bits above, most significant first): 0, or -1 where it is no word (a version or
// counts that are no frame, a clock out of range).
int ob_fmt_pack(const ob_fmt_t *f, uint8_t data[OB_FMT_DATA]);
// Cells a side the word takes (every word cell, W), and the codeword's length there: RS(4 floor(W / 8), 6), so 16,
// 32 and 64 bytes in the 64, 128 and 256 rings. Taken from the layout the receiver registered, which the module count
// gives before the word is read. 0 where the side is too short to hold the shortest word.
int ob_fmt_side_cells(int side, int reserve);
int ob_fmt_bytes(int side, int reserve);
// The word as `bytes` of codeword, `bytes` being ob_fmt_bytes(side): 6 data bytes and bytes - 6 roots, the whole
// XORed with the mask (ob_fmt_mask). 0, or -1 where it is no word (ob_fmt_pack).
int ob_fmt_encode(const ob_fmt_t *f, uint8_t *cw, int bytes);
// The format's whitening sequence, PRBS-23 (x^23 + x^18 + 1 from the all-ones state), n bits, one a byte: the frame's
// slots' (lizard_phy.c, a bit a slot in pos order) and the word's mask's.
void ob_whiten_fill(uint8_t *out, int n);
// The word's mask, `bytes` of it: byte k's bit 7 - b the whitening's bit 8 k + b (bytes at most OB_FMT_BYTES_MAX).
void ob_fmt_mask(uint8_t *m, int bytes);
// Bit `cell` of frame side `edge` (0..3), as the word is laid out: byte k goes to side k % 4. 0 past the codeword.
int ob_fmt_bit(const uint8_t *cw, int bytes, int edge, int cell);
// The word read soft (2026-11-26): q, soft values, q[side * cells + i] in -0.5 .. 0.5, positive for dark. One list of
// candidates, the word that agrees best with the cells taken, then the gate; the GPU's F8 (gpu/slang/src/word.slang)
// reads the same way from its byte sets alone. The candidates: RS's own decodes of the hard read with the least
// confident bytes erased in steps (to nroots - 1), and the byte sets (RS is MDS: any six bytes give the word): the six
// most reliable bytes (a byte's least |q|), each swapped for one of the next OB_FMT_SWAP, each with its weakest bit
// flipped, solved over GF(256). A side whose |q| sum is under OB_FMT_SIDE_KEEP of the best side's, among the two weakest,
// counts for nothing in the agreement (up to two of them). The gate, on the word taken: over the cells read at |q| >=
// OB_FMT_TAU, its disagreements on all four sides, on all but the weakest, or on all but the two weakest, within
// ob_fmt_gate of the cells compared (OB_FMT_GATES ways, each a third of OB_FMT_GARBAGE); an index under OB_FMT_CONFIGS x
// OB_FMT_CLOCKS. 0, or -1 where no word is taken.
int ob_fmt_decode(const float *q, int cells, int bytes, ob_fmt_t *f);
// The gate's budget, a read's false words (OB_FMT_GARBAGE: the hard reader's rate before 2026-11-26, 4.0e-3 in every
// ring), and the most disagreements a word may hold over m compared cells: the largest d with WORDS x (the m-cell
// patterns within d of a word) / 2^m within OB_FMT_GARBAGE / OB_FMT_GATES; -1 where none (m 0 to 8 x OB_FMT_BYTES_MAX).
#define OB_FMT_GARBAGE 4.0e-3
#define OB_FMT_TAU 0.1
#define OB_FMT_SIDE_KEEP 0.75
enum { OB_FMT_SWAP = 6, OB_FMT_GATES = 3 };
int ob_fmt_gate(int m);

#endif
