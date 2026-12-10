// ai: Layer 1, the format's arithmetic (lizard.h): a format's geometry as lizard_init paints it, the room a symbol
// ai: needs on a display and across a camera, and the largest that fits a room. The one copy: the apps reach it through
// ai: JNI (jni_lib.cpp), the web through the wasm (src/wasm.c lizard_format_json, written into build/format.mjs at the
// ai: build, sim/ob.mjs's face).
#include <algorithm>
#include <cmath>

#include "api.hpp"

extern "C" {
#include "layout.h"
#include "lizard_phy.h"
}

namespace liz {

// ai: display px a cycle of the top ring a symbol must keep (scripts/exp/display_scale.mjs's floor, 2.7 clearing every
// ai: version), and camera px a cycle (fitted on the resolution-limited cells of the simulator, 2026-09-20; SPEC 3.5)
static constexpr double T_DISPLAY_CYCLE = 2.7, T_CAMERA_CYCLE = 2.12, PI = 3.14159265358979323846;

static int ringIndex(int ring) {
  if (ring == LIZ_RING_DEFAULT) return LIZARD_RING_DEFAULT;
  need(ring >= 0 && ring < LIZARD_RINGS, "ring is 0 to " + std::to_string(LIZARD_RINGS - 1) + " or LIZ_RING_DEFAULT, not " + std::to_string(ring));
  return ring;
}
static int spanOf(int r) { return 2 * LIZARD_RING[r]; }
static int modulesOf(int r) { return spanOf(r) + 2 * OB_MARGIN; }   // ai: the border OB_MARGIN deep, 16 (layout.h)
static void needBlocks(int blocks) { need(blocks >= LIZ_MIN_BLOCKS && blocks <= LIZ_MAX_BLOCKS, "blocks is " + std::to_string(LIZ_MIN_BLOCKS) + " to " + std::to_string(LIZ_MAX_BLOCKS) + " (16 to " + std::to_string(16 * LIZ_MAX_BLOCKS) + " sub-channels), not " + std::to_string(blocks)); }

liz_geometry geometryOf(const liz_format& f) {
  needBlocks(f.blocks);
  need(f.fps >= 1 && f.fps <= 240, "fps is 1 to 240, not " + std::to_string(f.fps));   // ai: src/fmt.h OB_FMT_FPS_MAX
  need(f.codes == 1 || f.codes == 2, "codes is 1 or 2, not " + std::to_string(f.codes));
  need(f.qpsk == 0 || f.qpsk == 1, "qpsk is 0 or 1, not " + std::to_string(f.qpsk));
  const int r = ringIndex(f.ring);
  liz_geometry g{};
  g.n = lizard_n_for(LIZARD_STEP * f.blocks);
  g.span = spanOf(r);
  g.pxm = lizard_pxm_for(g.n, g.span);
  g.side = (modulesOf(r) + 2 * LIZARD_QUIET) * g.pxm;
  g.gap = f.codes > 1 ? LIZ_GAP_MODULES * g.pxm : 0;
  g.width = f.codes * g.side + (f.codes - 1) * g.gap;
  g.height = g.side;
  g.frame_blocks = f.codes * lizard_blocks_for(LIZARD_STEP * f.blocks, !f.qpsk);
  return g;
}

// ai: the radius subch x 320 coefficients reach as a half-disc: 2 x 320 x subch / pi = R^2
static double radiusOf(int blocks) { return std::sqrt(2.0 * LIZARD_SUB * LIZARD_STEP * blocks / PI); }
// ai: the room: the symbol's width with its quiet margin over the picture's, times 2.7 display pixels a cycle of the top
// ai: ring's radius
static double roomFor(int blocks, int r) {
  return double(modulesOf(r) + 2 * LIZARD_QUIET) / spanOf(r) * T_DISPLAY_CYCLE * radiusOf(blocks);
}

}  // namespace liz

using namespace liz;

extern "C" {

LIZ_API int liz_ring_cells(int ring) { return guard([&] { return LIZARD_RING[ringIndex(ring)]; }); }
LIZ_API int liz_ring_modules(int ring) { return guard([&] { return modulesOf(ringIndex(ring)); }); }

LIZ_API int liz_geometry_of(const liz_format* format, liz_geometry* out) {
  return guard([&] {
    need(format && out, "a format and a place for its geometry");
    *out = geometryOf(*format);
    return LIZ_OK;
  });
}

LIZ_API double liz_room_for(int blocks, int ring) {
  double v = 0;
  const int rc = guard([&] { needBlocks(blocks); v = roomFor(blocks, ringIndex(ring)); return LIZ_OK; });
  return rc < 0 ? rc : v;
}

LIZ_API double liz_radius_for(int blocks) {
  double v = 0;
  const int rc = guard([&] { needBlocks(blocks); v = radiusOf(blocks); return LIZ_OK; });
  return rc < 0 ? rc : v;
}

// ai: the symbol's width over the picture's (its quiet margin not counted), times 2.12 camera pixels a cycle of the radius
LIZ_API double liz_camera_for(int blocks, int ring) {
  double v = 0;
  const int rc = guard([&] {
    needBlocks(blocks);
    const int r = ringIndex(ring);
    v = double(modulesOf(r)) / spanOf(r) * T_CAMERA_CYCLE * radiusOf(blocks);
    return LIZ_OK;
  });
  return rc < 0 ? rc : v;
}

LIZ_API int liz_blocks_for(int blocks, int qpsk) { return blocks >= LIZ_MIN_BLOCKS && blocks <= LIZ_MAX_BLOCKS && (qpsk == 0 || qpsk == 1) ? lizard_blocks_for(LIZARD_STEP * blocks, !qpsk) : 0; }

// ai: the default senders' layout by tier (lizard_counts_for), each tier's slots a block (lizard_block_slots)
LIZ_API int liz_tiers_share(int blocks, const int share[6], int counts[6], int slots[6]) {
  return guard([&] {
    needBlocks(blocks);
    need(share && counts && slots, "the shares and places for the counts and the slots");
    for (int q = 0; q < OB_TIERS; q++) need(share[q] >= 0 && share[q] <= LIZ_SHARE_ONE, "each share 0 to LIZ_SHARE_ONE thousandths");
    int c[OB_TIERS];
    const int n = lizard_counts_shares(LIZARD_STEP * blocks, share, c);
    need(n > 0, "shares that fill a frame");
    for (int q = 0; q < OB_TIERS; q++) { counts[q] = c[q]; slots[q] = lizard_block_slots(OB_TIER_RATE[q]); }
    return n;
  });
}

// ai: the default senders' targets (lizard_phy.h LIZARD_TIER_*), the 6/7 the rest, thousandths
static_assert(int(LIZ_SHARE_ONE) == int(LIZARD_SHARE_ONE), "lizard.h's share unit is the codec's (lizard_phy.h)");
LIZ_API void liz_tiers_default(int share[6]) {
  if (!share) return;
  const int t[OB_TIERS] = {LIZARD_TIER_845, LIZARD_TIER_823, 0, LIZARD_TIER_34, LIZARD_TIER_23, LIZARD_TIER_OUT};
  int rest = LIZ_SHARE_ONE;
  for (int q = 0; q < OB_TIERS; q++) { share[q] = t[q]; rest -= share[q]; }
  share[OB_TIER_67] = rest;
}

LIZ_API int liz_tiers_for(int blocks, int qpsk, int counts[6], int slots[6]) {
  return guard([&] {
    needBlocks(blocks);
    need(qpsk == 0 || qpsk == 1, "qpsk is 0 or 1");
    need(counts && slots, "places for the counts and the slots");
    static_assert(OB_TIERS == 6, "six tiers");
    int c[OB_TIERS];
    const int n = lizard_counts_for(LIZARD_STEP * blocks, !qpsk, c);
    for (int q = 0; q < OB_TIERS; q++) { counts[q] = c[q]; slots[q] = lizard_block_slots(OB_TIER_RATE[q]); }
    return n;
  });
}

// ai: The format's tiers in order (lizard_tiers_for, inner rates first), their blocks packed from slot 0, each its rate's
// ai: slots (lizard_block_slots); a sub-channel 2 x LIZARD_SUB slots
LIZ_API int liz_block_place_of(int blocks, int qpsk, int b, liz_block_place* out) {
  return guard([&] {
    needBlocks(blocks);
    need(out, "a place for the block's place");
    lizard_tier_t tier[LIZARD_TIERS];
    need(qpsk == 0 || qpsk == 1, "qpsk is 0 or 1");
    const int tiers = lizard_tiers_for(LIZARD_STEP * blocks, !qpsk, tier);
    need(b >= 0 && b < lizard_blocks_for(LIZARD_STEP * blocks, !qpsk), "a block of the format's symbol");
    for (int t = 0, at = 0, first = 0; t < tiers; t++) {
      const int slots = lizard_block_slots(tier[t].rate);
      if (b < first + tier[t].blocks) {
        const int start = at + (b - first) * slots;
        out->rate = 0;
        while (out->rate < OB_TIERS - 1 && OB_TIER_RATE[out->rate] != tier[t].rate) out->rate++;
        out->first_slot = start;
        out->slots = slots;
        out->first_subch = start / (2 * LIZARD_SUB);
        out->last_subch = (start + slots - 1) / (2 * LIZARD_SUB);
        return LIZ_OK;
      }
      at += tier[t].blocks * slots;
      first += tier[t].blocks;
    }
    throw Error(LIZ_E_INTERNAL, "the tiers lay fewer blocks than the format carries");
  });
}

LIZ_API int liz_pick(double w, double h, int codes, int ring, int top) {
  return guard([&] {
    need(codes == 1 || codes == 2, "codes is 1 or 2");
    needBlocks(top);
    const int r = ringIndex(ring);
    const double gapFrac = codes > 1 ? (codes - 1) * double(LIZ_GAP_MODULES) / (modulesOf(r) + 2 * LIZARD_QUIET) : 0;
    const double room = std::max(64.0, std::min(w / (codes + gapFrac), h));
    // ai: no room for even the smallest: 16 sub-channels
    int best = LIZ_MIN_BLOCKS;
    for (int b = LIZ_MIN_BLOCKS; b <= top; b++) if (roomFor(b, r) <= room) best = b;
    return best;
  });
}

}  // extern "C"
