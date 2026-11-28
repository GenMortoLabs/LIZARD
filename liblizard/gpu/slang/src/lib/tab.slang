// TAB's readers and a frame's layout, for the rule stage (TAB the buffer named TAB; its layout
// core/dec/build.cpp Rule). The six codes' constants (src/fmt.h OB_TIER_RATE's order: 8-PSK 4/5, 8-PSK 2/3, 6/7, 3/4, 2/3, 1/2):
// nOf the sent bits, slotsOf a block's slots (QPSK's its sent bits, two a coefficient; 8-PSK's two a coefficient of three
// sent bits, the last padded: the pilots apart from the blocks), barOf the decline bar (a float's bits). A frame's layout
// from its configuration g (the gate's list, lib/cfg.slang): blocksOf its blocks, ttOf a code's (first block, first data
// slot, blocks, 0), blockAt a block's (code, index in it), each from the six counts by fixed comparisons (no array
// indexed at run time). fcoefIn: a sub-channel's data coefficient r (0 to DCOEF - 1), its coefficient there, past the
// count pilot (0) and the reference (PB_REF) (src/lizard_phy.c pb_fcoef); whiteOf: coefficient c of sub-channel j's two
// whitening bits (x, then y), the frame's slots 2 (SUBC j + c) and the next (an even bit: never across a word). Defines (core/dec/build.cpp Rule::tabDefs):
// TAB_WHITE_AT, TAB_PB_REF, TAB_SUB_SLOTS, TAB_SUBC, TAB_NCODES, CODE0_N to CODE5_N, CODE0_BAR to CODE5_BAR (uint); lib/cfg.slang's
// (CODE0_SLOTS to CODE5_SLOTS among them).
static const uint WHITE_AT = TAB_WHITE_AT;
static const uint PB_REF = TAB_PB_REF;
static const uint SUB_SLOTS = TAB_SUB_SLOTS;
// a sub-channel's coefficients (src/lizard_phy.h LIZARD_SUB: 322, its 320 data coefficients and its two pilots)
static const uint SUBC = TAB_SUBC;
uint nOf(uint c) { return (c == 0u ? CODE0_N : (c == 1u ? CODE1_N : (c == 2u ? CODE2_N : (c == 3u ? CODE3_N : (c == 4u ? CODE4_N : CODE5_N))))); }
uint slotsOf(uint c) { return (c == 0u ? CODE0_SLOTS : (c == 1u ? CODE1_SLOTS : (c == 2u ? CODE2_SLOTS : (c == 3u ? CODE3_SLOTS : (c == 4u ? CODE4_SLOTS : CODE5_SLOTS))))); }
float barOf(uint c) { return asfloat((c == 0u ? CODE0_BAR : (c == 1u ? CODE1_BAR : (c == 2u ? CODE2_BAR : (c == 3u ? CODE3_BAR : (c == 4u ? CODE4_BAR : CODE5_BAR)))))); }
static const uint NCODES = TAB_NCODES;
// the 8-PSK tiers' coefficients are stored at this fraction of the QPSK scale (tsoft), so an axis held to +-80 bends no
// angle short of about 14 dB; the LDPC's 8-PSK load scales the label's value back (tldpc psk8Llr)
static const float PSK8_SCALE = 0.25;
#include "lib/cfg.slang"
uint blocksOf(uint2 g) { return cfgCount(g, 0u) + cfgCount(g, 1u) + cfgCount(g, 2u) + cfgCount(g, 3u) + cfgCount(g, 4u) + cfgCount(g, 5u); }
uint4 ttOf(uint2 g, uint c) {
  uint fb = 0u;
  uint fs = 0u;
  [ForceUnroll] for (int q = 0; q < 5; q++) {
    if (uint(q) < c) { uint k = cfgCount(g, uint(q)); fb += k; fs += k * slotsOf(uint(q)); }
  }
  return uint4(fb, fs, cfgCount(g, c), 0u);
}
uint2 blockAt(uint2 v, uint b) {
  for (uint c = 0u; c < NCODES; c++) { uint4 t = ttOf(v, c); if (b >= t.x && b < t.x + t.z) { return uint2(c, b - t.x); } }
  return uint2(NCODES, 0u);
}
uint fcoefIn(uint r) { return r < PB_REF - 1u ? 1u + r : 2u + r; }
uint whiteOf(uint j, uint c) { uint b = 2u * (SUBC * j + c); return (TAB[WHITE_AT + (b >> 5u)] >> (b & 31u)) & 3u; }
