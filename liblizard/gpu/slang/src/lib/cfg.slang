// A frame's configuration (its word's six counts, src/fmt.h; the 8-PSK tiers' since 2026-11-26 and 11-27), two words: x
// the version << 24 | its 3/4 blocks << 16 | its 2/3 << 8 | its 1/2 (8 bits each; at version 72 at most 180, 160 and
// 120), y its 8-PSK 4/5 blocks | its 8-PSK 2/3 << 9 | its 6/7 << 18 (9 bits each; at most 288, 240 and 205). cfgCount:
// code c's blocks in CODES' order (src/fmt.h OB_TIER_RATE: 0 8-PSK 4/5, 1 8-PSK 2/3, 2 6/7, 3 3/4, 4 2/3, 5 1/2); cfgOk: a
// frame (a version of the ladder, the blocks filling its VERSION_SLOTS data slots exactly, 16 sub-channels of 640: the
// pilots apart; src/fmt.c ob_fmt_layout). Every term an integer; no array indexed at run time.
// Defines (core/dec/build.cpp addCfg): CODE0_SLOTS to CODE5_SLOTS (each code's block slots, uint), CFG_VERSION_MIN,
// CFG_VERSION_MAX, CFG_VERSION_SLOTS (uint).
uint cfgVersion(uint2 g) { return g.x >> 24u; }
uint cfgCount(uint2 g, uint c) {
  return c == 0u ? g.y & 511u : (c == 1u ? (g.y >> 9u) & 511u : (c == 2u ? (g.y >> 18u) & 511u :
         (c == 3u ? (g.x >> 16u) & 255u : (c == 4u ? (g.x >> 8u) & 255u : g.x & 255u))));
}
bool cfgOk(uint2 g) {
  uint v = cfgVersion(g);
  uint used = cfgCount(g, 0u) * CODE0_SLOTS + cfgCount(g, 1u) * CODE1_SLOTS + cfgCount(g, 2u) * CODE2_SLOTS + cfgCount(g, 3u) * CODE3_SLOTS +
              cfgCount(g, 4u) * CODE4_SLOTS + cfgCount(g, 5u) * CODE5_SLOTS;
  return v >= CFG_VERSION_MIN && v <= CFG_VERSION_MAX && used == v * CFG_VERSION_SLOTS;
}
