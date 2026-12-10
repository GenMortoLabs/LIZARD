// ai: The GPU decoder's plan as the C++ host states it: the stages' constants build.cpp makes the setup from and the
// ai: kernels' recipes state (since 2026-11-25 the one definition: the JavaScript setup host it was held to is gone).
#pragma once
#include <cstdint>

namespace lizard::plan {

// ai: The tree's version: what the host makes and reads of a variant (core/dec/build.cpp) against gen's index of it
// ai: (setup/<variant>.json treeVersion, liblizard/gen/gen.mjs TREE_VERSION): raised in both places whenever what the
// ai: host takes from gen changes, so an index of another version is refused before any of it is read.
// ai: 34: the border on whole cells (2026-11-28): the rim and the marks' separator two modules, the marks 14, the border 16
// ai: deep, a ring's side 2 B + 32 (the codec's: ringModules, the rings' plans and the marks' geometry from it).
// ai: 33: versions to 96 again (2026-11-28): pictures 1600 and 1728 (pass 1's PACKED f32 form where float2's exchange
// ai: passes a 32 KB device), TIER_BLOCKS 384 (version 96's 384 8-PSK 4/5 blocks), NA_N 385.
// ai: 32: versions to 72 (2026-11-27): pictures to 1536 again (the ladder's seven), TIER_BLOCKS 288 (version 72's 288
// ai: 8-PSK 4/5 blocks), NA_N 289; the 24-column codes' learned stops (STOPS, trained that evening).
// ai: 31: the 24-column block and six tiers (2026-11-27): the block 376 B and its CRC (PAYLOAD, KNOWN 3,072, PW_WORDS,
// ai: the five 24-column codes, a stop that never fires where no net is trained, Rule noStop); the word 48 bits under
// ai: RS(n, 6) again (F8 six unknown bytes, the walk over six tiers: three across the lanes on E5, E4 and E3, the 3/4 and
// ai: 2/3 on lane 0); the configuration x the version << 24 | the 3/4, 2/3 and 1/2 counts, y the 8-PSK 4/5, 8-PSK 2/3
// ai: and 6/7 counts, 9 bits each, the record's word 7 (y) and 30 (the clock alone); NC 6, TIER_BLOCKS 384 (version 96's
// ai: 384 8-PSK 4/5 blocks); tsoft's 8-PSK coefficients the two tiers'.
// ai: 30: the 644-slot sub-channel (2026-11-27): 322 coefficients (TAB_SUBC, SUBC: talign, tnoise's moments and their
// ai: tail, tsoft's 160 data pairs five a lane and the pilots' pair beside them, whiteOf by its flat bit, the senders'
// ai: fcoef); exact fills alone, the word 40 bits under RS(n, 5) again (F8 five unknown bytes, its walk on the exact
// ai: tables E2 to E4 and E2_PER), the record's word 30 fps | delay << 8 | the 1/2 count << 13 (8 bits) | the 8-PSK
// ai: count << 21; cfgOk an exact fill; TIER_BLOCKS 256 (an exact fill's most blocks, version 96's 256 8-PSK).
// ai: 29: the 8-PSK tier at the 2/3 code (2026-11-27): its block 3,840 slots, 6 units (SLOTS8, NA_N, the codes' tables
// ai: from the C's OB_TIER_RATE); TIER_BLOCKS kept at 288 for the A/B (254 the most at 2/3).
// ai: 28: versions to 96 (2026-11-26): pictures 1600 and 1728, TIER_BLOCKS 288 (version 96's 286 8-PSK blocks), the
// ai: record's word 30 fps | delay << 8 | the 1/2 count << 13 | the 8-PSK count << 20 (9 bits; 8 at bit 24 before).
// ai: 27: the 8-PSK 3/4 tier (2026-11-26): the word RS(n, 6), six unknown bytes, the index 48 bits (the configuration's
// ai: past 2^32: before as hi and lo words, the QPSK room tables P3 and P4 in the Word uniform's pt), five counts (the
// ai: configuration's second word the 1/2 count | the 8-PSK count << 8), five codes in the rule stage (tldpc's PSK8 load:
// ai: each coefficient's pair to the label bit's max-log value), TIER_BLOCKS 224; the paint's SD four bits a coefficient.
// ai: 26: the word without its magic: RS(n, 5), five unknown bytes from any five read, the mask (src/fmt.c ob_fmt_mask)
// ai: the code's base row and each byte's second cols byte, the gate's budget the C's rate without the magic's 1 / 256.
// ai: 25: the host makes the setup itself (build.cpp): gen's setup/<variant>.json the variant's index (each module's
// ai: recipe, name, lanes and needs; the nets' files as blobs/<hash>.bin), no recorded tree or buffer blobs read.
// ai: 24: the squares' fill's sums in a lane buffer of their own (ANCH_FIND's group binding 8, ANCH_FIT's 10).
// ai: 23: no REFIT_POST (the tree's front.refitPost); RESID the lens record alone.
// ai: 22: the word's four counts, every layout (no CRC): the configuration two words, record word 29 the version << 24 |
// ai: the 6/7 count << 16 | the 3/4 << 8 | the 2/3, word 30 the clock | the 1/2 count << 16; LISTS a seventh word a frame.
// ai: 21: the soft pass's four steps a size (tnoise, each sub-channel's 1 / N into EP's fourth float, before talign,
// ai: which weights the pilots by it and binds EP at 6).
// ai: 20: versions 1 to 3 in the word's list (VERSION_MIN 1, the configurations' sums from version 1).
// ai: 19: the word's index and the clock (RS(n, 6), five unknown bytes; record word 30 the clock, word 6 the word's
// ai: last 32 bits), the pilots apart from the blocks (PILOT a frame's four readings, then its shift; EP a vec4 a
// ai: sub-channel; L in data-slot order, dims.lStride 159 a sub-channel), the block's CRC-64/LIZARD (REC 96 words).
constexpr int TREE_VERSION = 34;

// ai: The nets' files (the library's paths, gen's index naming each one's blob): the classifier installed and its
// ai: int8 twin, the proposer in float and int8, each code's learned LDPC stop by its checks (the 6/7's 640, the
// ai: 3/4's 1280, the 2/3's 1920, the 1/2's 3840)
constexpr const char* CLASSIFIER = "gpu/cnn/weights-v3.safetensors";
constexpr const char* CLASSIFIER_INT8 = "gpu/cnn/weights-v3-q8.safetensors";
constexpr const char* PROPOSER = "gpu/cnn/proposer/weights2.safetensors";
constexpr const char* PROPOSER_INT8 = "gpu/cnn/proposer/weights2-q8.safetensors";
constexpr struct { int m; const char* file; } STOPS[] = {{768, "gpu/back/stop/stop_45.safetensors"}, {512, "gpu/back/stop/stop_67.safetensors"},
                                                          {1024, "gpu/back/stop/stop_34.safetensors"}, {1536, "gpu/back/stop/stop_23.safetensors"},
                                                          {3072, "gpu/back/stop/stop_12.safetensors"}};
// ai: the workgroup memory every stage is planned for (the classifier's and the proposer's forms, pass 1's sizes, the
// ai: LDPC's forms): 32 KB, the floor a device is held to (core/dec/setup.cpp variantsFor)
constexpr int WG_BYTES = 32768;

// ai: The pyramid's levels (level 0 the capture), the counters a frame, the finder's result
// ai: floats a frame, sel's words, the timestamps a readback, the ring's slack, the batch's ceiling and cap, the twins'
// ai: measurement, SELECT's histogram origin, F6's track threshold, SELECT's cap
constexpr int LEVELS = 5, COUNTERS = 16, RESULT = 32, SEL_WORDS = 4, TS_MAX = 80, TS_PLAIN = 2, RING_SLACK = 4;
constexpr int B_CEIL = 32, CAP_MS = 400, TWIN_FRAMES = 2, TWIN_ROUNDS = 3, CAP = 256;
constexpr double TAU = 0.02, TAU_TRACK = 0.15;
// ai: the finder's (the marks' centres are the codec's, core/dec/build.cpp Finder::centres; {8, 6} by hand until 2026-11-28)
constexpr int K = 4, CELL = 16, ORIENT = 8, BENDS = 2, VOTE_READS = 16, NEAR = 40, SUPPRESS = 10, PEAK_LIST = 512, STATIONS = 32, R2_N = 13;
constexpr double SMIN = 0.35, RAY_LO = 0.45, RAY_HI = 2.2, RAY_SPREAD = 0.3;
// ai: F7's (nodes.slang, refit.slang), the pyramid's block, the bank's keep and tile
constexpr int NODES_MAX = 136, LENS_SLOTS = 5, RESID = LENS_SLOTS, PYRAMID_BLOCK = 64, KEEP = 4, TILE = 16;
// ai: the back half's (its ARGS, counts, a block's record) and the anchors' (anch_*.slang)
constexpr int ARGS_WORDS = 12, COUNTS = 8, PAYLOAD = 376, REC_WORDS = 2 + PAYLOAD / 4, REC_BYTES = 4 * REC_WORDS, NC = 6, ANCH_SIDE = 7, ANCH_K = ANCH_SIDE * ANCH_SIDE, ANCH_GS = 16;
constexpr int ANCH_SURF = 4 + (ANCH_K + 1) / 2, ANCH_GAIN = ANCH_SURF + 2, ANCH_REC = ANCH_SURF + 4;
constexpr int ARGS_PASS1 = 0, ARGS_REDUCE = 3, ARGS_PASS2 = 6, ARGS_SOFT = 9;
// ai: the back half's: the rule stage's blocks a workgroup, the reference pilot's
// ai: coefficient, a frame's pilot readings, the bits a block's payload and CRC fill (the k of the 3/4, 2/3 and 1/2
// ai: codes), the CRC's powers' words, pass 1's columns a workgroup, the samples the anchors' erase takes round a square
constexpr int TIER_BLOCKS = 384, PB_REF = 160, PILOT_READ = 4, KNOWN = 3072, PW_WORDS = 192, CPW = 4, ANCH_ERASE = 2;

}  // namespace lizard::plan
