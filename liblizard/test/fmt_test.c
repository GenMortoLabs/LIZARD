// The format word (src/fmt.c) at each ring's code: RS(16,6), RS(32,6), RS(64,6) over every word cell of the 64, 128
// and 256 ring, under the mask (ob_fmt_mask; RS(n, 6) with the magic 0x4C from 2026-11-22 to 11-26). Lengths from the
// layout, the configuration's index against every configuration counted, the SPEC test vectors, round trips through the
// soft values, whole sides lost, errors with and without the least confident bytes erased, the acceptance checks (an
// index past the last; a band read flat, light or dark, and a word under another mask, read as garbage), how often
// garbage is accepted. ai: the animated word's and the header carousel's tests went
// 2026-11-19 with them (archive/animated-header-2026-11-19/).
//   gcc -O2 -Wall -Wextra -Isrc -o build/fmt_test test/fmt_test.c src/fmt.c src/rs.c src/layout.c src/ldpc.c -lm && build/fmt_test
//   build/fmt_test N      N garbage reads a length through ob_fmt_decode (default 20000, about 10 s; 2000000 for
//                         counts worth reading, about 10 minutes)
#include "../src/fmt.h"
#include "../src/layout.h"
#include "../src/rs.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ai: the most 8-PSK 4/5 blocks version v holds alone (the smallest block, the innermost tier's)
static int g8_max(int v) { return (int)((long long)v * OB_FMT_SLOTS / ob_block_slots(OB_TIER_RATE[OB_TIER_845])); }
static uint64_t st = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return (uint32_t)(st >> 32); }
static float uni(void) { return (float)(rnd() >> 8) / 16777216.0f; }
static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// The three rings: B band cells a side, modules a side S = 2B + 30 (src/lizard_phy.h), band reserve 15
// (OB_THIN_RESERVE); W word cells a side, RS(BS, 6). Any ring carries any version (SPEC 5.2).
enum { NR = 3, NV = OB_FMT_VERSION_MAX - OB_FMT_VERSION_MIN + 1 };
static const int RB[NR] = { 64, 128, 256 }, WS[NR] = { 32, 64, 128 }, BS[NR] = { 16, 32, 64 };
// ai: a version a word may state, at random
static int any_version(void) { return OB_FMT_VERSION_MIN + (int)(rnd() % NV); }
// ai: counts that make a frame of version v, at random: each tier's blocks uniform in what the frame still holds after
// ai: the tiers before it, starting at a tier at random (src/fmt.c ob_block_slots, OB_FMT_SLOTS data slots a version)
static void any_counts(int v, int count[OB_TIERS]) {
  do {
    long left = (long)v * OB_FMT_SLOTS;
    const int s = (int)(rnd() % OB_TIERS);
    for (int j = 0; j < OB_TIERS; j++) {
      const int i = (s + j) % OB_TIERS, sl = ob_block_slots(OB_TIER_RATE[i]);
      const long most = left / sl;
      count[i] = (int)(rnd() % (uint32_t)(most + 1));
      left -= (long)count[i] * sl;
    }
  } while (!ob_fmt_layout(v, count));
}

// SPEC.md 5.2's words, a the ring's index (test/vectors.mjs holds the wasm build to the same words); `fmt_test
// vectors` prints them. A change here is a change to the format. ai: (2026-11-22, the index and the clock: the default
// senders' counts at 32, 64, 36, 4 and 16, a layout set at 67; a still, the clock's ends; version 1 at 30 a second,
// delay 2, since 2026-11-22; made again 2026-11-23, the clock enumerated as 7,201 values, a still's one; and again that
// day, every layout of the four counts, the 40 bits the index alone; and again 2026-11-26, no magic, under the mask, and
// that day six data bytes for the fifth tier; and 2026-11-27, the 8-PSK tier at the 2/3 code, then the 644-slot
// sub-channel, exact fills alone, RS(n, 5); and that day the 24-column block's six tiers, RS(n, 6): the default senders'
// at versions 32, 64 and 36 QPSK alone, at 4 and 16 with 8-PSK 2/3 at 300, version 72's 6/7 and 1/2 alone and its still
// of 288 8-PSK 4/5 blocks (the last layout), version 1's 8-PSK 4/5, 6/7 and 3/4; versions to 72 since that evening, the
// vectors to 67 unchanged by it; and 2026-11-28, versions to 96: every word before unchanged (the versions ascend in the
// index), version 96's 6/7 and 1/2 alone and its still of 384 8-PSK 4/5 blocks (the last layout) added)
static const struct { int a; ob_fmt_t f; const char *hex; } VEC[] = {
  { 0, { .version = 32, .count = { 0, 0, 32, 22, 12, 11 }, .fps = 60, .delay = 1 }, "0031de15e5474b53e4f360385840978b" },
  { 0, { .version = 64, .count = { 0, 0, 73, 41, 21, 21 }, .fps = 60, .delay = 1 }, "0bbbd2ed196789b68f22bcab54982b98" },
  { 0, { .version = 36, .count = { 0, 0, 43, 22, 11, 12 }, .fps = 60, .delay = 4 }, "0063fb2dcd7da14ecd296727814634b6" },
  { 0, { .version = 4, .count = { 0, 5, 2, 3, 0, 1 }, .fps = 60, .delay = 1 }, "00003e23b32ca41cca1a6607fb4d3e08" },
  { 1, { .version = 4, .count = { 0, 5, 2, 3, 0, 1 }, .fps = 60, .delay = 1 }, "00003e23b32c88b6f730056a49e557229238abf9d89751213a1c7d56c2f1f86c" },
  { 2, { .version = 16, .count = { 0, 17, 6, 10, 4, 5 }, .fps = 30, .delay = 2 }, "0000db289504f36bb294daad5addf2190b1fdd5d948c7cd6964b09ec84697dfbde97da3b4110131379a40da7e30fd4663ff4a9d298043a3b8a2a0cef83ec7522" },
  { 0, { .version = 72, .count = { 0, 0, 120, 0, 0, 50 }, .fps = 240, .delay = 30 }, "17a077a7d6a89323eb409cffeaf1d9a8" },
  { 0, { .version = 1, .count = { 1, 0, 1, 1, 0, 0 }, .fps = 30, .delay = 2 }, "00003e005837c7e06d912f82efc9fbf1" },
  { 1, { .version = 72, .count = { 288, 0, 0, 0, 0, 0 }, .fps = 0, .delay = 1 }, "19a52f110b8a390d9dd8b662d66ec2efebf53ab1e4ca17e94938ebd3b9cce208" },
  { 0, { .version = 96, .count = { 0, 0, 120, 0, 0, 90 }, .fps = 240, .delay = 30 }, "82eeced39dc136b04bbe0093d759d890" },
  { 1, { .version = 96, .count = { 384, 0, 0, 0, 0, 0 }, .fps = 0, .delay = 1 }, "8b458fa1431340d3f9f786ddedd81b2b1c41cf07f2c3863a951ed4dfcdc54407" },
};

// Soft values as the reader lays them out, q[side * cells + i]: +mag for a dark cell, -mag for a light one.
static void soften(const uint8_t *cw, int bytes, int cells, float mag, float *q) {
  for (int s = 0; s < 4; s++) for (int i = 0; i < cells; i++) q[s * cells + i] = ob_fmt_bit(cw, bytes, s, i) ? mag : -mag;
}
static float *cell_of(float *q, int cells, int k, int b) { return q + (k & 3) * cells + 8 * (k >> 2) + b; }
// Byte k read wrong with confidence mag (the word's own bits flipped), or faded to its local level, which is what a
// side under glare reads as (src/acquire.c ob_thin_read_fmt).
static void flip_byte(float *q, int cells, int k, float mag) { for (int b = 0; b < 8; b++) { float *c = cell_of(q, cells, k, b); *c = *c > 0 ? -mag : mag; } }
static void fade_side(float *q, int cells, int s) { for (int i = 0; i < cells; i++) q[s * cells + i] = (uni() - 0.5f) * 0.04f; }

// 1 decoded right, 0 nothing, -1 a wrong word accepted.
static int same(const ob_fmt_t *a, const ob_fmt_t *b) {
  return a->version == b->version && !memcmp(a->count, b->count, sizeof a->count) && a->fps == b->fps && a->delay == b->delay;
}
static int read_word(const float *q, int cells, int bytes, const ob_fmt_t *want) {
  ob_fmt_t f;
  if (ob_fmt_decode(q, cells, bytes, &f)) return 0;
  return same(&f, want) ? 1 : -1;
}
// ai: a word at random: any version and counts that make a frame, any clock
static ob_fmt_t any_word(void) {
  ob_fmt_t f = { .version = any_version(), .fps = (int)(rnd() % (OB_FMT_FPS_MAX + 1)), .delay = 1 + (int)(rnd() % OB_FMT_DELAY_MAX) };
  if (!f.fps) f.delay = 1;   // ai: (a still states no delay, and reads back 1)
  any_counts(f.version, f.count);
  return f;
}
// ai: a word's painted codeword from its 48 bits as given, for words the encoder refuses: the six data bytes, RS, then
// ai: the mask (src/fmt.c ob_fmt_encode), or another mask where `other` is set (its complement: another format's word)
static void raw_word(uint8_t *c, uint64_t x, int nroots, int other) {
  uint8_t m[OB_FMT_BYTES_MAX];
  memset(c, 0, OB_FMT_BYTES_MAX);
  for (int i = 0; i < OB_FMT_DATA; i++) c[i] = (uint8_t)(x >> (8 * (OB_FMT_DATA - 1 - i)));
  rs_encode(c, OB_FMT_DATA, nroots);
  ob_fmt_mask(m, OB_FMT_DATA + nroots);
  for (int k = 0; k < OB_FMT_DATA + nroots; k++) c[k] ^= other ? (uint8_t)~m[k] : m[k];
}
// ai: a word's 48 bits from a configuration's index as given and a clock: the index alone (src/fmt.c ob_fmt_pack)
static uint64_t bits_of(int64_t index, int fps, int delay) {
  return (uint64_t)index * OB_FMT_CLOCKS + (fps ? 1 + (uint64_t)(fps - 1) * OB_FMT_DELAY_MAX + (uint64_t)(delay - 1) : 0);
}
static void hexof(const uint8_t *b, int n, char *hex) { for (int k = 0; k < n; k++) sprintf(hex + 2 * k, "%02x", b[k]); }

static double binom(int n, int k) { double r = 1; for (int i = 0; i < k; i++) r = r * (n - i) / (i + 1); return r; }
// A received word uniform at random passes a bounded-distance decode of RS(n, 6) with f erasures when its other n - f
// bytes lie within t = (nroots - f) / 2 of a codeword of the punctured code: V(n - f, t) / 256^(nroots - f).
static double p_pass(int n, int f) {
  const int nroots = n - OB_FMT_DATA, t = (nroots - f) / 2;
  double v = 0;
  for (int i = 0; i <= t; i++) v += binom(n - f, i) * pow(255, i);
  return v / pow(256, nroots - f);
}

int main(int argc, char **argv) {
  float q[4 * 160];
  uint8_t cw[OB_FMT_BYTES_MAX + 1];
  char hex[2 * OB_FMT_BYTES_MAX + 1];
  if (argc > 1 && !strcmp(argv[1], "vectors")) {
    for (size_t v = 0; v < sizeof VEC / sizeof VEC[0]; v++) {
      if (ob_fmt_encode(&VEC[v].f, cw, BS[VEC[v].a])) { printf("vector %zu: refused\n", v); continue; }
      hexof(cw, BS[VEC[v].a], hex);
      printf("ring %d: %s\n", RB[VEC[v].a], hex);
    }
    return 0;
  }
  const long NG = argc > 1 ? atol(argv[1]) : 20000;

  // Lengths from the layout, as a receiver takes them from the module count it registered.
  const int r = OB_THIN_RESERVE;
  for (int a = 0; a < NR; a++) {
    const int S = 2 * RB[a] + 2 * OB_MARGIN;
    CHECK(ob_fmt_side_cells(S, r) == WS[a] && ob_fmt_bytes(S, r) == BS[a], "ring %d: W %d, %d bytes", RB[a], ob_fmt_side_cells(S, r), ob_fmt_bytes(S, r));
  }
  CHECK(ob_fmt_bytes(154, r) == 0 && ob_fmt_side_cells(154, r) == 0, "a side too short for the shortest word");
  CHECK(ob_fmt_bytes(700, r) == OB_FMT_BYTES_MAX, "a band past the longest word");

  // The vectors, and the encoder's range.
  for (size_t v = 0; v < sizeof VEC / sizeof VEC[0]; v++) {
    const int a = VEC[v].a;
    CHECK(ob_fmt_encode(&VEC[v].f, cw, BS[a]) == 0, "encode vector %zu", v);
    hexof(cw, BS[a], hex);
    CHECK(!strcmp(hex, VEC[v].hex), "vector %zu ring %d: %s", v, RB[a], hex);
    soften(cw, BS[a], WS[a], 0.4f, q);
    CHECK(read_word(q, WS[a], BS[a], &VEC[v].f) == 1, "vector %zu read back", v);
  }
  { const ob_fmt_t f = { .version = 4, .count = { 0, 5, 2, 3, 0, 1 }, .fps = 60, .delay = 1 }, v3 = { .version = 3, .count = { 0, 5, 2, 3, 0, 1 }, .fps = 60, .delay = 1 };
    const ob_fmt_t v67 = { .version = 67, .count = { 0, 67, 19, 44, 21, 22 }, .fps = 60, .delay = 1 }, v97 = { .version = 97, .count = { 0, 67, 19, 44, 21, 22 }, .fps = 60, .delay = 1 },
                  v96 = { .version = 96, .count = { g8_max(96), 0, 0, 0, 0, 0 }, .fps = 60, .delay = 1 }, v96x = { .version = 96, .count = { g8_max(96) + 1, 0, 0, 0, 0, 0 }, .fps = 60, .delay = 1 };
    const ob_fmt_t full = { .version = 4, .count = { 0, 0, 12, 0, 0, 0 }, .fps = 60, .delay = 1 }, neg = { .version = 4, .count = { 0, 0, 0, 0, -1, 2 }, .fps = 60, .delay = 1 };
    const ob_fmt_t big = { .version = 96, .count = { 0, 0, 274, 0, 0, 0 }, .fps = 60, .delay = 1 }, most = { .version = 96, .count = { 0, 0, 273, 0, 1, 0 }, .fps = 60, .delay = 1 };
    const ob_fmt_t none = { .version = 1, .count = { 0, 0, 0, 0, 0, 0 }, .fps = 60, .delay = 1 }, half = { .version = 1, .count = { 0, 0, 0, 0, 0, 1 }, .fps = 60, .delay = 1 };
    CHECK(ob_fmt_encode(&f, cw, 16) == 0 && ob_fmt_encode(&f, cw, 15) < 0 && ob_fmt_encode(&f, cw, OB_FMT_BYTES_MAX + 1) < 0, "encode lengths");
    // ai: the clock: 0 (a still) to 240 pictures a second, a delay of 1 to 30
    { ob_fmt_t g = f;
      g.fps = 0; CHECK(ob_fmt_encode(&g, cw, 16) == 0, "a still");
      { // ai: a still states no delay: any delay paints the same word, read back delay 1
        uint8_t c1[OB_FMT_BYTES_MAX], c7[OB_FMT_BYTES_MAX]; ob_fmt_t s1 = g, s7 = g, r; float qs[4 * OB_FMT_SIDE_CELLS];
        s1.delay = 1; s7.delay = 7;
        CHECK(ob_fmt_encode(&s1, c1, 16) == 0 && ob_fmt_encode(&s7, c7, 16) == 0 && !memcmp(c1, c7, 16), "a still's delay not stated");
        soften(c7, 16, OB_FMT_SIDE_CELLS, 0.4f, qs);
        CHECK(ob_fmt_decode(qs, OB_FMT_SIDE_CELLS, 16, &r) == 0 && r.fps == 0 && r.delay == 1, "a still reads back fps 0, delay 1"); }
      g.fps = 240; g.delay = OB_FMT_DELAY_MAX; CHECK(ob_fmt_encode(&g, cw, 16) == 0, "fps 240, delay %d", OB_FMT_DELAY_MAX);
      g.fps = 241; CHECK(ob_fmt_encode(&g, cw, 16) < 0, "fps 241 refused");
      g.fps = -1; CHECK(ob_fmt_encode(&g, cw, 16) < 0, "fps -1 refused");
      g.fps = 60; g.delay = OB_FMT_DELAY_MAX + 1; CHECK(ob_fmt_encode(&g, cw, 16) < 0, "delay %d refused", OB_FMT_DELAY_MAX + 1);
      g.delay = 0; CHECK(ob_fmt_encode(&g, cw, 16) < 0, "delay 0 refused"); }
    CHECK(ob_fmt_encode(&v67, cw, 16) == 0 && ob_fmt_encode(&v3, cw, 16) < 0 && ob_fmt_encode(&v97, cw, 16) < 0, "encode version 67, refuse 97 and counts version 3 cannot hold");
    CHECK(ob_fmt_encode(&v96, cw, 16) == 0 && ob_fmt_encode(&v96x, cw, 16) < 0, "%d 8-PSK 4/5 blocks at version 96, the last version, not %d", g8_max(96), g8_max(96) + 1);
    // ai: exact fills alone (units of 512 slots: 5, 6, 7, 8, 9, 12 a block, 20 a version): twelve 6/7 blocks pass version
    // ai: 4's 80 units (84), 274 fall two short of version 96's 1,920, a count below 0 is none; 273 6/7 blocks and a 2/3
    // ai: fill version 96; no blocks and a lone 1/2 block fill nothing
    CHECK(ob_fmt_encode(&full, cw, 16) < 0 && ob_fmt_encode(&big, cw, 16) < 0 && ob_fmt_encode(&neg, cw, 16) < 0, "encode counts that are no frame");
    CHECK(ob_fmt_encode(&most, cw, 16) == 0 && ob_fmt_encode(&none, cw, 16) < 0 && ob_fmt_encode(&half, cw, 16) < 0, "273 6/7 blocks and a 2/3 at version 96; no blocks and a lone 1/2 block refused");
    { const int g222[OB_TIERS] = { 0, 222, 0, 1, 0, 0 }, g223[OB_TIERS] = { 0, 223, 0, 0, 0, 0 }, g320[OB_TIERS] = { 0, 320, 0, 0, 0, 0 };
      CHECK(ob_fmt_layout(67, g222) && !ob_fmt_layout(67, g223) && ob_fmt_layout(96, g320), "222 8-PSK 2/3 blocks and a 3/4 fill version 67, 223 alone (1,338 of 1,340 units) do not; 320 fill version 96"); }
    { const int one[6][OB_TIERS] = { { 0, 0, 0, 1, 0, 1 }, { 0, 1, 2, 0, 0, 0 }, { 0, 2, 0, 1, 0, 0 }, { 1, 0, 1, 1, 0, 0 }, { 1, 1, 0, 0, 1, 0 }, { 4, 0, 0, 0, 0, 0 } };
      const int two[OB_TIERS] = { 0, 0, 0, 0, 1, 1 }, a[OB_TIERS] = { 0, 0, 2, 0, 0, 0 };
      int all = 1;
      for (int k = 0; k < 6; k++) all = all && ob_fmt_layout(1, one[k]) && ob_fmt_index(1, one[k]) == k;
      CHECK(!ob_fmt_layout(1, two) && !ob_fmt_layout(1, a), "version 1 refuses a 2/3 and a 1/2 block (21 units) and two 6/7 (14)");
      CHECK(all && ob_fmt_before(2) == 6, "version 1's six layouts in index order"); }
    // ai: the default senders' at 656 sub-channels (src/lizard_phy.c lizard_tiers_for: 8-PSK 2/3 at 300)
    const int c41[OB_TIERS] = { 0, 40, 10, 27, 14, 14 };
    CHECK(ob_fmt_layout(41, c41) && ob_fmt_layout(4, f.count), "the default senders' layouts at versions 41 and 4"); }

  // ai: The index against every layout counted from the slots themselves (ob_block_slots, not the tables' units): the
  // ai: layouts of the last k tiers filling r slots exactly, D[k][r], by a sum over the counts, in steps of the slots'
  // ai: own gcd; each version's layouts D[6][v x OB_FMT_SLOTS], their sum OB_FMT_CONFIGS; a layout's rank in index order
  // ai: (the version, then each count from the innermost ascending) the versions before plus, tier by tier, the layouts
  // ai: of the rest under each smaller count: held to ob_fmt_index on 200,000 layouts at random and on each version's
  // ai: first and last, each taken back by ob_fmt_config; 200,000 indices at random taken to a layout and back, each
  // ai: one's layout before the next index's in that order; an index past the last refused.
  { long sl[OB_TIERS], g = 0;
    for (int q = 0; q < OB_TIERS; q++) { sl[q] = ob_block_slots(OB_TIER_RATE[q]); long x = g, y = sl[q]; while (y) { const long t = x % y; x = y; y = t; } g = x; }
    const int RMAX = (int)((long)OB_FMT_VERSION_MAX * OB_FMT_SLOTS / g);
    int u[OB_TIERS];
    for (int q = 0; q < OB_TIERS; q++) u[q] = (int)(sl[q] / g);
    CHECK((long)OB_FMT_SLOTS % g == 0, "a version's slots a whole number of the blocks' gcd (%ld)", g);
    // ai: D[k] the last k tiers, D[0] the empty layout
    uint64_t *D[OB_TIERS + 1];
    for (int k = 0; k <= OB_TIERS; k++) D[k] = calloc((size_t)RMAX + 1, sizeof(uint64_t));
    D[0][0] = 1;
    for (int k = 1; k <= OB_TIERS; k++) {
      const int uq = u[OB_TIERS - k];
      for (int r = 0; r <= RMAX; r++) { uint64_t n = 0; for (int x = 0; x * uq <= r; x++) n += D[k - 1][r - x * uq]; D[k][r] = n; }
    }
    const int per = (int)(OB_FMT_SLOTS / g);
    uint64_t before[OB_FMT_VERSION_MAX + 2] = { 0 };
    int vok = 1;
    for (int v = OB_FMT_VERSION_MIN; v <= OB_FMT_VERSION_MAX; v++) {
      before[v + 1] = before[v] + D[OB_TIERS][v * per];
      vok = vok && ob_fmt_before(v) == before[v];
    }
    CHECK(vok, "every version's layouts before it as counted");
    CHECK(before[OB_FMT_VERSION_MAX + 1] == OB_FMT_CONFIGS && ob_fmt_before(OB_FMT_VERSION_MAX + 1) == OB_FMT_CONFIGS, "configurations %llu, OB_FMT_CONFIGS %llu", (unsigned long long)before[OB_FMT_VERSION_MAX + 1], (unsigned long long)OB_FMT_CONFIGS);
    // ai: a layout's rank, from the slots' counts alone
    #define RANK(v, c) ({ uint64_t i_ = before[v]; int r_ = (v) * per; for (int q_ = 0; q_ + 1 < OB_TIERS; q_++) { for (int x_ = 0; x_ < (c)[q_]; x_++) i_ += D[OB_TIERS - 1 - q_][r_ - x_ * u[q_]]; r_ -= (c)[q_] * u[q_]; } i_; })
    long long ranked = 0, back = 0, ends = 0, steps = 0;
    for (int it = 0; it < 200000; it++) {
      const int v = any_version();
      int c[OB_TIERS], gv = 0, gk[OB_TIERS];
      any_counts(v, c);
      const uint64_t want = RANK(v, c);
      const int ok = ob_fmt_index(v, c) == (int64_t)want && !ob_fmt_config((int64_t)want, &gv, gk) && gv == v && !memcmp(gk, c, sizeof c);
      if (!ok && ranked - back < 5) printf("FAIL rank: version %d counts %d %d %d %d %d %d: index %lld, rank %llu\n", v, c[0], c[1], c[2], c[3], c[4], c[5], (long long)ob_fmt_index(v, c), (unsigned long long)want);
      ranked++; back += ok;
    }
    CHECK(back == ranked, "the rank of %lld layouts at random: %lld as counted", ranked, back);
    for (int v = OB_FMT_VERSION_MIN; v <= OB_FMT_VERSION_MAX; v++) for (int e = 0; e < 2; e++) {
      // ai: the version's first layout (each count the least the rest can fill after it) and its last (the most)
      int c[OB_TIERS], r = v * per, gv = 0, gk[OB_TIERS];
      for (int q = 0; q + 1 < OB_TIERS; q++) {
        int x = e ? r / u[q] : 0;
        while (!D[OB_TIERS - 1 - q][r - x * u[q]]) x += e ? -1 : 1;
        c[q] = x; r -= x * u[q];
      }
      c[OB_TIERS - 1] = r / u[OB_TIERS - 1];
      const int64_t want = e ? (int64_t)before[v + 1] - 1 : (int64_t)before[v];
      const int ok = ob_fmt_layout(v, c) && ob_fmt_index(v, c) == want && !ob_fmt_config(want, &gv, gk) && gv == v && !memcmp(gk, c, sizeof c);
      CHECK(ok, "version %d's %s layout at %lld", v, e ? "last" : "first", (long long)want);
      ends += ok;
    }
    for (int it = 0; it < 200000; it++) {
      const int64_t i = (int64_t)(((uint64_t)rnd() << 32 | rnd()) % (OB_FMT_CONFIGS - 1));
      int v0, c0[OB_TIERS], v1, c1[OB_TIERS];
      int ok = !ob_fmt_config(i, &v0, c0) && !ob_fmt_config(i + 1, &v1, c1) && ob_fmt_layout(v0, c0) && ob_fmt_layout(v1, c1) && ob_fmt_index(v0, c0) == i && ob_fmt_index(v1, c1) == i + 1;
      int order = v0 < v1 ? -1 : v0 > v1;
      for (int q = 0; !order && q < OB_TIERS; q++) order = c0[q] < c1[q] ? -1 : c0[q] > c1[q];
      ok = ok && order < 0;
      CHECK(ok || steps > 5, "index %lld and the next: in order", (long long)i);
      steps += ok;
    }
    CHECK(steps == 200000, "indices at random, each before the next: %lld of 200000", steps);
    { int gv, gk[OB_TIERS]; CHECK(ob_fmt_config((int64_t)OB_FMT_CONFIGS, &gv, gk) < 0 && ob_fmt_config(-1, &gv, gk) < 0, "an index past the last refused"); }
    printf("configurations: %llu (2^%.2f, with the clocks 2^%.2f); %lld layouts ranked, %lld versions' ends, %lld indices stepped\n", (unsigned long long)before[OB_FMT_VERSION_MAX + 1],
           log2((double)before[OB_FMT_VERSION_MAX + 1]), log2((double)before[OB_FMT_VERSION_MAX + 1] * OB_FMT_CLOCKS), back, ends, steps);
    for (int k = 0; k <= OB_TIERS; k++) free(D[k]);
    #undef RANK
  }

  for (int a = 0; a < NR; a++) {
    const int W = WS[a], B = BS[a], nroots = B - OB_FMT_DATA, t = nroots / 2;
    // ai: The erasure steps (src/fmt.c): 1, 3, ... on an even nroots (10, 26, 58), to nroots - 1, one root left in every
    // ai: ring (three until 2026-11-23). Weak bytes past it are errors over the roots it leaves, so reach is the most weak
    // ai: bytes a word reads with.
    const int first = 2 - ((nroots - 1) & 1), last = nroots - 1, reach = last + (nroots - last) / 2;
    int ok = 0, wrong = 0, tries = 0;
    printf("RS(%d,6), ring %d, %d word cells a side, %d bytes a side, %d roots\n", B, RB[a], W, B / 4, nroots);
    // Round trips, with cell noise.
    for (int it = 0; it < 500; it++) {
      const ob_fmt_t f = any_word();
      ob_fmt_encode(&f, cw, B);
      soften(cw, B, W, 0.3f, q);
      for (int i = 0; i < 4 * W; i++) q[i] += (uni() - 0.5f) * 0.2f;
      const int r = read_word(q, W, B, &f);
      ok += r == 1; wrong += r < 0; tries++;
    }
    CHECK(ok == tries && !wrong, "round trips %d of %d, %d wrong", ok, tries, wrong);
    // Whole sides lost: 1, 2 (adjacent and opposite) and 3. A side is B / 4 bytes, erasures once faded.
    for (int lost = 1; lost <= 3; lost++) {
      int got = 0, bad = 0, n = 0;
      for (int m = 0; m < 16; m++) {
        if (__builtin_popcount(m) != lost) continue;
        for (int it = 0; it < 50; it++) {
          const ob_fmt_t f = any_word();
          ob_fmt_encode(&f, cw, B);
          soften(cw, B, W, 0.4f, q);
          for (int s = 0; s < 4; s++) if (m >> s & 1) fade_side(q, W, s);
          const int r = read_word(q, W, B, &f);
          got += r == 1; bad += r < 0; n++;
        }
      }
      // ai: lost * B / 4 faded bytes, read while they are within reach.
      const int need = lost * B / 4, in = need <= reach;
      printf("  %d side%s lost, %2d bytes: read %3d of %3d, wrong %d%s\n", lost, lost > 1 ? "s" : "", need, got, n, bad, in ? "" : "  (past the steps)");
      // ai: past the steps the faded bytes are garbage, taken at about the garbage rate (2.2e-3 a read: 0.4 of 200)
      CHECK(in ? !bad : bad <= 4, "%d sides lost: %d wrong", lost, bad);
      CHECK(in ? got == n : got < n / 50 + 1, "%d sides lost: read %d of %d, reach %d", lost, got, n, reach);
    }
    // ai: Errors. The error bytes are made the most confident (0.45 against 0.4), so no erasure step lands on one: t
    // ai: read, t + 1 does not. Then errors in the least confident bytes (0.05), which the steps erase: reach of them
    // ai: read, and nroots - 3 with one confident error; reach + 1 do not.
    struct { int conf, weak, expect; } E[] = { { t, 0, 1 }, { t + 1, 0, 0 }, { 0, reach, 1 }, { 1, nroots - 3, 1 }, { 0, reach + 1, 0 } };
    for (size_t e = 0; e < sizeof E / sizeof E[0]; e++) {
      int got = 0, bad = 0;
      for (int it = 0; it < 200; it++) {
        const ob_fmt_t f = any_word();
        int pos[OB_FMT_BYTES_MAX], used[OB_FMT_BYTES_MAX] = { 0 };
        ob_fmt_encode(&f, cw, B);
        soften(cw, B, W, 0.4f, q);
        for (int i = 0; i < E[e].conf + E[e].weak; i++) { int p; do p = (int)(rnd() % B); while (used[p]); used[p] = 1; pos[i] = p; }
        for (int i = 0; i < E[e].conf + E[e].weak; i++) flip_byte(q, W, pos[i], i < E[e].conf ? 0.45f : 0.05f);
        const int r = read_word(q, W, B, &f);
        got += r == 1; bad += r < 0;
      }
      printf("  %2d confident errors, %2d weak: read %3d of 200, wrong %d\n", E[e].conf, E[e].weak, got, bad);
      CHECK(E[e].expect ? got == 200 && !bad : !got, "%d confident, %d weak: read %d, wrong %d", E[e].conf, E[e].weak, got, bad);
    }
    // Acceptance: a codeword RS takes that is not a word.
    { uint8_t c[OB_FMT_BYTES_MAX];
      // ai: a band read flat, every cell light or every cell dark (a frame painted with no word, or a washed-out band):
      // ai: through the mask it is the mask or its complement, no word
      for (int k = 0; k < 2; k++) {
        for (int i = 0; i < 4 * W; i++) q[i] = k ? 0.4f : -0.4f;
        ob_fmt_t g;
        CHECK(ob_fmt_decode(q, W, B, &g) < 0, "a band read flat %s taken as a word", k ? "dark" : "light");
      }
      // ai: an index past the last: the first, and the 48 bits' largest
      static const uint64_t PAST[] = { (uint64_t)OB_FMT_CONFIGS * OB_FMT_CLOCKS, ((uint64_t)1 << (8 * OB_FMT_DATA)) - 1 };
      for (int k = 0; k < 2; k++) {
        raw_word(c, PAST[k], nroots, 0); soften(c, B, W, 0.4f, q);
        ob_fmt_t g;
        CHECK(ob_fmt_decode(q, W, B, &g) < 0, "index %llu", (unsigned long long)PAST[k]);
      }
      { const ob_fmt_t w = { .version = 96, .count = { g8_max(96), 0, 0, 0, 0, 0 }, .fps = 60, .delay = 1 };
        raw_word(c, bits_of(OB_FMT_CONFIGS - 1, 60, 1), nroots, 0); soften(c, B, W, 0.4f, q); CHECK(read_word(q, W, B, &w) == 1, "the last index: version 96, %d 8-PSK 4/5 blocks", g8_max(96)); }
      { const ob_fmt_t w = { .version = 1, .count = { 0, 0, 0, 1, 0, 1 }, .fps = 0, .delay = 1 };
        raw_word(c, bits_of(0, 0, 1), nroots, 0); soften(c, B, W, 0.4f, q); CHECK(read_word(q, W, B, &w) == 1, "index 0: version 1, a 3/4 and a 1/2 block, a still"); }
      { const ob_fmt_t w = { .version = 4, .count = { 0, 0, 0, 1, 0, 6 }, .fps = 240, .delay = OB_FMT_DELAY_MAX };
        raw_word(c, bits_of((int64_t)ob_fmt_before(4), 240, OB_FMT_DELAY_MAX), nroots, 0); soften(c, B, W, 0.4f, q); CHECK(read_word(q, W, B, &w) == 1, "version 4's first layout (the layouts of versions 1 to 3 before it): a 3/4 and six 1/2 blocks, fps 240, the largest delay"); }
      { const ob_fmt_t w = { .version = 96, .count = { g8_max(96), 0, 0, 0, 0, 0 }, .fps = 240, .delay = OB_FMT_DELAY_MAX };
        raw_word(c, (uint64_t)OB_FMT_CONFIGS * OB_FMT_CLOCKS - 1, nroots, 0); soften(c, B, W, 0.4f, q); CHECK(read_word(q, W, B, &w) == 1, "the last word"); }
      // ai: another format's words (each word's codeword under the mask's complement): garbage to this reader, taken at
      // ai: about the garbage rate (2.2e-3; at most 5 of 1,000 random words)
      { int took = 0;
        for (int it = 0; it < 1000; it++) {
          const ob_fmt_t f = any_word();
          uint8_t d[OB_FMT_DATA];
          ob_fmt_pack(&f, d);
          uint64_t x = 0;
          for (int k = 0; k < OB_FMT_DATA; k++) x = x << 8 | d[k];
          raw_word(c, x, nroots, 1); soften(c, B, W, 0.4f, q);
          ob_fmt_t g;
          took += ob_fmt_decode(q, W, B, &g) == 0;
        }
        printf("  another mask's words taken: %d of 1000\n", took);
        CHECK(took <= 5, "another mask's words taken %d of 1000", took); }
    }

    // ai: Garbage: soft values uniform in -0.5 .. 0.5, what a wrong grid reads. Exact rates first: RS passing a step,
    // ai: the steps together, then the index's range (a false codeword's data bytes are uniform: the share of the 48 bits
    // ai: that are a word, an index under OB_FMT_CONFIGS x OB_FMT_CLOCKS, `fits`). Then measured through ob_fmt_decode,
    // ai: with the rate the steps to nroots - 3 would have beside it.
    const int other = nroots - 3;
    double steps = p_pass(B, 0), alt = p_pass(B, 0);
    for (int f = first; f <= last; f += 2) steps += p_pass(B, f);
    for (int f = first; f <= other; f += 2) alt += p_pass(B, f);
    const double fits = (double)OB_FMT_CONFIGS * OB_FMT_CLOCKS / ldexp(1.0, 8 * OB_FMT_DATA);   // ai: the words' share of the 2^48 values
    const double mv = steps * fits;
    long acc = 0;
    for (long it = 0; it < NG; it++) {
      for (int i = 0; i < 4 * W; i++) q[i] = uni() - 0.5f;
      ob_fmt_t f;
      acc += ob_fmt_decode(q, W, B, &f) == 0;
    }
    printf("  garbage, exact: errors only %.1e, steps %d to %d %.1e, the index's range %.1e (steps to %d: %.1e)\n",
           p_pass(B, 0), first, last, steps, mv, other, alt * fits);
    printf("  garbage, measured over %ld reads: %ld accepted (expected %.2f)\n", NG, acc, mv * NG);
    CHECK(acc <= 10 + 4 * mv * NG, "garbage accepted %ld of %ld", acc, NG);
  }
  printf(fails ? "%d FAILED\n" : "all passed\n", fails);
  return fails != 0;
}
