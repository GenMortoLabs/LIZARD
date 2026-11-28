/* ai: The C API end to end, through lizard.h alone (2026-10-03):
 * ai:   1. every format (72 sizes, LIZ_MIN_BLOCKS to LIZ_MAX_BLOCKS, x LIZ_RINGS rings x 1 or 2 codes): an encoder
 * ai:      made, its geometry the arithmetic's; a size of 0 or past LIZ_MAX_BLOCKS refused;
 * ai:   2. the picker and the room against the web's (a table tests/pick_ref.mjs printed from sim/ob.mjs), when
 * ai:      its path is given;
 * ai:   3. the test stream in every ring, one code and two, painted and read back: every block verified, every frame the
 * ai:      test stream's, none bad; then one payload byte wrong: one bad;
 * ai:   4. a file (LIZ_TEST_MB, 36 by default: three source blocks of 16 MiB, the last short) through two codes in a 2:1 frame (each half found by
 * ai:      liz_layout_rects) into a memory store, and through one code into a directory store: whole, its root the
 * ai:      sender's, its bytes the file's.
 * ai: Usage: lizard_roundtrip [pick table] [store dir]. Exit 1 on any failure.
 * ai: lizard_roundtrip --dump <dir>: the test stream's first frame (first id 1, picture 0) at the size 13 (208
 * ai: sub-channels, 25 blocks a symbol) in every ring, one code and two, painted grey into <dir>/paint-13-<ring>-<codes>.grey (dir
 * ai: made where missing), for the wasm binding's test to hold its own paint to (bindings/wasm/test). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <direct.h>
#define make_dir(p) _mkdir(p)
#else
#include <sys/stat.h>
#define make_dir(p) mkdir(p, 0777)
#endif

#include "lizard.h"

static int faults = 0;
#define CHECK(ok, ...) do { if (!(ok)) { faults++; printf("FAIL "); printf(__VA_ARGS__); printf(" (%s)\n", liz_last_error()); } } while (0)

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint8_t next_byte(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint8_t)(rng >> 32); }

static void hex(const uint8_t *p, int n, char *out) {
  for (int i = 0; i < n; i++) sprintf(out + 2 * i, "%02x", p[i]);
}

static void formats(void) {
  int made = 0;
  for (int codes = 1; codes <= 2; codes++)
    for (int ring = 0; ring < LIZ_RINGS; ring++)
      for (int b = LIZ_MIN_BLOCKS; b <= LIZ_MAX_BLOCKS; b++) {
        liz_format f = {b, ring, 60, codes};
        liz_geometry g, e;
        liz_encoder *enc = liz_encoder_new(&f);
        CHECK(enc, "LIZARD-%d, %d sub-channels, %d codes: no encoder", liz_ring_cells(ring), 16 * b, codes);
        if (!enc) continue;
        CHECK(liz_geometry_of(&f, &g) == LIZ_OK && liz_encoder_geometry(enc, &e) == LIZ_OK && !memcmp(&g, &e, sizeof g),
              "LIZARD-%d, %d sub-channels: geometry", liz_ring_cells(ring), 16 * b);
        CHECK(g.width == codes * g.side + (codes - 1) * g.gap && g.frame_blocks == codes * liz_blocks_for(b, 0) && liz_blocks_for(b, 0) >= 2 && liz_blocks_for(b, 0) <= 3 * b, "LIZARD-%d, %d sub-channels: frame size", liz_ring_cells(ring), 16 * b);
        liz_encoder_free(enc);
        made++;
      }
  liz_format bad = {0, 0, 60, 1};
  CHECK(!liz_encoder_new(&bad) && liz_last_error()[0], "a format of 0 blocks refused, with a message");
  liz_format past = {LIZ_MAX_BLOCKS + 1, 0, 60, 1};
  CHECK(!liz_encoder_new(&past) && liz_last_error()[0], "a format past LIZ_MAX_BLOCKS refused, with a message");
  CHECK(liz_blocks_for(0, 0) == 0 && liz_blocks_for(LIZ_MIN_BLOCKS - 1, 0) == 0 && liz_blocks_for(LIZ_MAX_BLOCKS + 1, 0) == 0 && liz_room_for(LIZ_MIN_BLOCKS - 1, 0) < 0 && liz_pick(4000, 4000, 1, 0, LIZ_MIN_BLOCKS - 1) < 0,
        "sizes 0 to LIZ_MIN_BLOCKS - 1 and past LIZ_MAX_BLOCKS are no format");
  // ai: the default layout by tier (liz_tiers_for): its blocks liz_blocks_for's, its slots the symbol's exactly, both
  // ai: senders' layouts (qpsk 0 and 1; QPSK alone has no 8-PSK block)
  for (int b = LIZ_MIN_BLOCKS; b <= LIZ_MAX_BLOCKS; b++)
    for (int q = 0; q <= 1; q++) {
      int c[6], s[6];
      const int n = liz_tiers_for(b, q, c, s);
      long long used = 0;
      int sum = 0;
      for (int t = 0; t < 6; t++) { used += (long long)c[t] * s[t]; sum += c[t]; }
      CHECK(n == liz_blocks_for(b, q) && sum == n && used == 640LL * 16 * b && (!q || (c[0] == 0 && c[1] == 0)), "%d sub-channels, qpsk %d: the tiers fill the symbol", 16 * b, q);
    }
  { int c[6], s[6]; CHECK(liz_tiers_for(LIZ_MAX_BLOCKS + 1, 0, c, s) == LIZ_E_ARG && liz_tiers_for(LIZ_MIN_BLOCKS, 2, c, s) == LIZ_E_ARG, "liz_tiers_for refuses a size or qpsk out of range"); }
  // ai: a sender's own shares (liz_tiers_share): the default's targets give the default layout at every size; pseudo-random
  // ai: whole-percent shares (some with the 6/7 at 0, the largest then filling) fill every frame exactly
  {
    int def[6];
    liz_tiers_default(def);
    int same = 0, filled = 0, tried = 0;
    unsigned x = 12345;
    for (int b = LIZ_MIN_BLOCKS; b <= LIZ_MAX_BLOCKS; b++) {
      int c0[6], s0[6], c1[6], s1[6];
      liz_tiers_for(b, 0, c0, s0);
      if (liz_tiers_share(b, def, c1, s1) > 0 && !memcmp(c0, c1, sizeof c0)) same++;
      for (int k = 0; k < 20; k++) {
        int pc[6], left = 100;
        for (int t = 0; t < 5; t++) { x = x * 1103515245u + 12345u; pc[t] = left ? (int)((x >> 16) % (unsigned)(left + 1)) : 0; left -= pc[t]; }
        pc[5] = left;
        if (k % 4 == 0) { pc[5] += pc[2]; pc[2] = 0; }   // ai: the 6/7 at 0
        if (k % 5 == 1) {   // ai: two tiers alone, the rest at 0 (8-PSK 2/3 and 2/3 blocks alone, 6 and 9 units, fill no version not a multiple of 3)
          const int a = (int)((x >> 8) % 6u), c = (a + 1 + (int)((x >> 12) % 5u)) % 6;
          for (int t = 0; t < 6; t++) pc[t] = 0;
          pc[a] = 1 + (int)((x >> 4) % 99u); pc[c] = 100 - pc[a];
        }
        if (k == 2) { for (int t = 0; t < 6; t++) pc[t] = 0; pc[1] = 3; pc[4] = 97; }   // ai: the phone's (a drag's push)
        int sh[6], c[6], s[6];
        for (int t = 0; t < 6; t++) sh[t] = 10 * pc[t];
        if (k % 3 == 2) {   // ai: a tenth: tenths of a percent (thousandths) moved from one tier to another
          x = x * 1103515245u + 12345u;
          const int a = (int)((x >> 8) % 6u), c = (int)((x >> 12) % 6u), m = (int)((x >> 4) % 10u);
          if (a != c && sh[a] >= m) { sh[a] -= m; sh[c] += m; }
        }
        tried++;
        const int n = liz_tiers_share(b, sh, c, s);
        long long used = 0;
        for (int t = 0; t < 6; t++) used += (long long)c[t] * s[t];
        if (n > 0 && used == 640LL * 16 * b) filled++;
      }
    }
    CHECK(same == LIZ_MAX_BLOCKS - LIZ_MIN_BLOCKS + 1, "the default's shares give the default layout at every size: %d", same);
    // ai: shares under the whole read as their proportions: a fifth, a quarter and a half of a set give the set's layout
    int scaled = 0, scaledTried = 0;
    for (int b = LIZ_MIN_BLOCKS; b <= LIZ_MAX_BLOCKS; b++) {
      static const int SET[3][6] = {{0, 0, 400, 200, 200, 200}, {100, 200, 100, 300, 100, 200}, {0, 400, 0, 0, 0, 600}};
      static const int DIV[3] = {5, 4, 2};
      for (int k = 0; k < 3; k++) for (int d = 0; d < 3; d++) {
        int part[6], c0[6], s0[6], c1[6], s1[6];
        for (int t = 0; t < 6; t++) part[t] = SET[k][t] / DIV[d];
        scaledTried++;
        if (liz_tiers_share(b, SET[k], c0, s0) > 0 && liz_tiers_share(b, part, c1, s1) > 0 && !memcmp(c0, c1, sizeof c0)) scaled++;
      }
    }
    CHECK(scaled == scaledTried, "shares under the whole read as their proportions: %d of %d", scaled, scaledTried);
    CHECK(filled == tried, "a sender's own shares fill the frame exactly: %d of %d", filled, tried);
    printf("tiers: the default's shares the default layout at %d sizes; %d of %d random share sets filled exactly\n", same, filled, tried);
  }
  printf("formats: %d encoders made, their geometry the arithmetic's\n", made);
}

static void picker(const char *path) {
  FILE *f = fopen(path, "r");
  CHECK(f, "the pick table %s", path);
  if (!f) return;
  char kind[8];
  int rows = 0, worst = 0;
  double room_err = 0;
  while (fscanf(f, "%7s", kind) == 1) {
    if (!strcmp(kind, "room")) {
      int b, r; double want;
      if (fscanf(f, "%d %d %lf", &b, &r, &want) != 3) break;
      const double got = liz_room_for(b, r), d = got > want ? got - want : want - got;
      if (d > room_err) room_err = d;
      CHECK(d < 1e-9 * want, "room for %d blocks in ring %d: %.12f, the web's %.12f", b, r, got, want);
    } else if (!strcmp(kind, "pick")) {
      double w, h; int codes, r, top, want;
      if (fscanf(f, "%lf %lf %d %d %d %d", &w, &h, &codes, &r, &top, &want) != 6) break;
      const int got = liz_pick(w, h, codes, r, top);
      if (got != want) worst++;
      CHECK(got == want, "pick %.0f x %.0f, %d codes, ring %d, top %d: %d, the web's %d", w, h, codes, r, top, got, want);
    } else break;
    rows++;
  }
  fclose(f);
  CHECK(rows > 0, "rows in the pick table");
  printf("picker: %d rows against the web's, %d picks differ, rooms within %.3g px\n", rows, worst, room_err);
}

/* ai: a frame painted, then read as a camera frame would hold it: on white, a quarter taller than the frame (a symbol cut
 * ai: to its 2-module margin is missed now and then, where a surround reads every one), one code
 * ai: in a square read by its centre (layout 1), two in a 2:1 canvas read by its halves (layout 2) */
static int read_frame(liz_decoder *d, const uint8_t *frame, const liz_geometry *g, int codes, uint8_t *verified,
                      uint8_t *canvas, int *version) {
  const int ch = g->height + g->height / 4, cw = codes * ch;
  memset(canvas, 255, (size_t)cw * ch);
  const int x0 = (cw - g->width) / 2, y0 = (ch - g->height) / 2;
  for (int y = 0; y < g->height; y++) memcpy(canvas + (size_t)(y0 + y) * cw + x0, frame + (size_t)y * g->width, (size_t)g->width);
  int rect[2][4], total = 0;
  const int n = liz_layout_rects(cw, ch, codes, rect);
  for (int k = 0; k < n; k++) {
    liz_decoded o;
    const int got = liz_decode(d, canvas + (size_t)rect[k][1] * cw + rect[k][0], rect[k][2], rect[k][3], cw, LIZ_GREY8,
                               verified + (size_t)total * LIZ_BLOCK, &o);
    if (got > 0) total += got;
    if (version && o.word) *version = o.blocks;
  }
  return total;
}

static void test_stream(liz_decoder *d) {
  int frames = 0, blocks = 0, missed = 0, judged_bad = 0;
  for (int codes = 1; codes <= 2; codes++)
    for (int ring = 0; ring < LIZ_RINGS; ring++) {
      liz_format f = {13, ring, 60, codes};
      liz_geometry g;
      liz_geometry_of(&f, &g);
      liz_encoder *enc = liz_encoder_new(&f);
      /* ai: a fixed first id: the C's own misses of a clean frame (about 1 in 200) are
       * ai: measured elsewhere, and this checks the API's path */
      liz_tx *tx = liz_tx_new_test(1u + 1000u * (unsigned)ring + 100u * (unsigned)codes);
      liz_rx *rx = liz_rx_new(NULL);
      uint8_t *in = malloc((size_t)g.frame_blocks * LIZ_BLOCK), *frame = malloc((size_t)g.width * g.height);
      uint8_t *verified = malloc((size_t)liz_decoder_max_blocks(d) * 2 * LIZ_BLOCK);
      uint8_t *canvas = malloc((size_t)(g.height + g.height / 4) * 2 * (g.height + g.height / 4));
      for (int i = 0; i < 4; i++) {
        liz_tx_next(tx, g.frame_blocks, in);
        CHECK(liz_encoder_paint(enc, in, (uint32_t)i, frame, g.width, LIZ_GREY8) == LIZ_OK, "paint");
        int version = 0;
        const int got = read_frame(d, frame, &g, codes, verified, canvas, &version);
        liz_verdict v;
        liz_rx_frame(rx, verified, got, &v);
        frames++; blocks += got; missed += g.frame_blocks - got; judged_bad += v.bad;
        CHECK(got == g.frame_blocks, "ring %d, %d codes, frame %d: %d of %d blocks", ring, codes, i, got, g.frame_blocks);
        CHECK(v.test && !v.bad && v.judged == got, "ring %d, %d codes, frame %d: judged the test stream's", ring, codes, i);
        CHECK(version == 13, "ring %d: the word's version %d", ring, version);
        if (i == 3 && got) {   /* ai: one payload byte wrong: that block is bad */
          verified[LIZ_ID_BYTES + 100] ^= 1;
          liz_rx_frame(rx, verified, got, &v);
          CHECK(v.test && v.bad == 1, "a wrong byte judged bad (%d bad)", v.bad);
        }
      }
      free(in); free(frame); free(verified); free(canvas);
      liz_rx_free(rx); liz_tx_free(tx); liz_encoder_free(enc);
    }
  printf("test stream: %d frames in every ring, one code and two, %d blocks read, %d missed, %d bad\n", frames, blocks, missed, judged_bad);
}

static void file(liz_decoder *d, int codes, const char *dir, size_t bytes) {
  uint8_t *data = malloc(bytes);
  for (size_t i = 0; i < bytes; i++) data[i] = next_byte();
  liz_tx *tx = liz_tx_new(data, bytes, "roundtrip.bin", 0);
  CHECK(tx, "a sender for %zu bytes", bytes);
  if (!tx) { free(data); return; }
  liz_tx_info info;
  liz_tx_info_get(tx, &info);
  liz_format f = {30, LIZ_RING_DEFAULT, 60, codes};   /* ai: LIZARD-128, 480 sub-channels */
  liz_geometry g;
  liz_geometry_of(&f, &g);
  liz_encoder *enc = liz_encoder_new(&f);
  liz_store store = {dir, 0};
  liz_rx *rx = liz_rx_new(&store);
  CHECK(rx, "a receiver (%s)", dir ? dir : "memory");
  uint8_t *in = malloc((size_t)g.frame_blocks * LIZ_BLOCK), *frame = malloc((size_t)g.width * g.height);
  uint8_t *verified = malloc((size_t)liz_decoder_max_blocks(d) * 2 * LIZ_BLOCK);
  uint8_t *canvas = malloc((size_t)(g.height + g.height / 4) * 2 * (g.height + g.height / 4));
  int frames = 0, lost = 0;
  liz_progress p = {0};
  /* ai: at most three cycles of the schedule's frames once the cycle is known: every source block made, behind liz_tx_new (the
   * ai: frames before carry the session header and the source blocks made so far) */
  int cap = 1 << 20;
  for (; frames < cap && rx && !p.done; frames++) {
    if (!info.cycle) {
      liz_tx_info_get(tx, &info);
      if (info.cycle) cap = frames + (int)(3 * (info.cycle + 64) / (uint32_t)g.frame_blocks) + 16;
    }
    if (liz_tx_next(tx, g.frame_blocks, in) < 0) break;
    liz_encoder_paint(enc, in, (uint32_t)frames, frame, g.width, LIZ_GREY8);
    const int got = read_frame(d, frame, &g, codes, verified, canvas, NULL);
    lost += g.frame_blocks - got;
    liz_verdict v;
    liz_rx_frame(rx, verified, got, &v);
    CHECK(!v.test && !v.bad, "frame %d judged a file's", frames);
    liz_rx_progress(rx, &p);
  }
  char want[65], got_root[65];
  hex(info.root, 32, want);
  CHECK(p.done, "%s: the file whole after %d frames (%.0f%%)", dir ? "directory" : "memory", frames, 100 * p.fraction);
  if (p.done && rx) {
    snprintf(got_root, sizeof got_root, "%s", liz_rx_meta(rx, LIZ_META_ROOT));
    CHECK(!strcmp(want, got_root), "root %s, the sender's %s", got_root, want);
    CHECK(!strcmp(liz_rx_meta(rx, LIZ_META_NAME), "roundtrip.bin"), "the name");
    if (!dir) {
      const uint8_t *out; size_t len;
      CHECK(liz_rx_data(rx, &out, &len) == LIZ_OK && len == bytes && !memcmp(out, data, bytes), "the bytes in memory");
    } else {
      const char *path = liz_rx_meta(rx, LIZ_META_PATH);
      FILE *fp = fopen(path, "rb");
      uint8_t *back = malloc(bytes + 1);
      const size_t n = fp ? fread(back, 1, bytes + 1, fp) : 0;
      if (fp) fclose(fp);
      CHECK(n == bytes && !memcmp(back, data, bytes), "the bytes at %s", path);
      free(back);
    }
  }
  printf("file: %zu B, %u source blocks, %d code%s, %s store: %s after %d frames (%d blocks missed), root %s\n", bytes, info.source_blocks,
         codes, codes > 1 ? "s" : "", dir ? "directory" : "memory", p.done ? "whole" : "NOT whole", frames, lost, want);
  free(in); free(frame); free(verified); free(canvas); free(data);
  liz_rx_free(rx); liz_encoder_free(enc); liz_tx_free(tx);
}

/* ai: Layer 5 where it is built (else LIZ_E_UNSUPPORTED, said and skipped): a session on a folder of its own, no camera
 * ai: opened: its stats say idle, nothing kept, nothing unfinished; while it holds the folder an unfinished transfer
 * ai: is not deleted from outside it, and is once it is freed; a decoder it does not know refused. */
static void session(const char *dir) {
  char data[1024];
  snprintf(data, sizeof data, "%s/session", dir);
  liz_session_config bad = {0};
  bad.data_dir = data;
  bad.decoder = "pc";
  CHECK(!liz_session_new(&bad), "a session with decoder pc refused");
  if (liz_last_error_code() == LIZ_E_UNSUPPORTED) { printf("skip session: %s\n", liz_last_error()); return; }
  liz_session_config c = {0};
  c.data_dir = data;
  c.decoder = "cpu";
  c.forget_settings = 1;
  liz_session *s = liz_session_new(&c);
  CHECK(s, "a session on %s", data);
  if (!s) return;
  char json[16384];
  const size_t n = liz_session_stats(s, json, sizeof json);
  CHECK(n > 0 && n < sizeof json && strstr(json, "\"phase\":\"idle\"") && strstr(json, "\"camera\":null"), "a fresh session's stats: %s", json);
  CHECK(liz_kept(data, json, sizeof json) == 2 && !strcmp(json, "[]"), "nothing kept: %s", json);
  CHECK(liz_partials(data, json, sizeof json) == 2 && !strcmp(json, "[]"), "nothing unfinished: %s", json);
  /* ai: the lock is the session's thread's to take: asked again until it is held (a CPU second at most) */
  int rc = LIZ_OK;
  for (clock_t t0 = clock(); rc != LIZ_E_STATE && clock() - t0 < CLOCKS_PER_SEC;) rc = liz_partial_delete(data, "0123456789abcdef");
  CHECK(rc == LIZ_E_STATE, "an unfinished transfer not deleted while the session holds the folder (%d)", rc);
  liz_session_free(s);
  CHECK(liz_partial_delete(data, "0123456789abcdef") == LIZ_OK, "deleted once the session is freed");
  CHECK(liz_kept_placed(data, "../x") < 0, "a take outside kept/ refused");
  printf("session: stats, kept, partials and the folder's lock as lizard.h says\n");
}

/* ai: dir and the folders above it, made where missing (mkdir -p; a failure shows as the frames' writes failing) */
static void make_dirs(const char *dir) {
  char p[1024];
  snprintf(p, sizeof p, "%s", dir);
  for (char *c = p; *c; c++)
    if (c > p && (*c == '/' || *c == '\\')) { const char k = *c; *c = 0; make_dir(p); *c = k; }
  if (*p) make_dir(p);
}

static int dump(const char *dir) {
  make_dirs(dir);
  for (int codes = 1; codes <= 2; codes++)
    for (int ring = 0; ring < LIZ_RINGS; ring++) {
      liz_format f = {13, ring, 60, codes};
      liz_geometry g;
      liz_geometry_of(&f, &g);
      liz_encoder *enc = liz_encoder_new(&f);
      liz_tx *tx = liz_tx_new_test(1);
      uint8_t *in = malloc((size_t)g.frame_blocks * LIZ_BLOCK), *frame = malloc((size_t)g.width * g.height);
      liz_tx_next(tx, g.frame_blocks, in);
      liz_encoder_paint(enc, in, 0, frame, g.width, LIZ_GREY8);
      char path[1024];
      snprintf(path, sizeof path, "%s/paint-13-%d-%d.grey", dir, ring, codes);
      FILE *fp = fopen(path, "wb");
      CHECK(fp && fwrite(frame, 1, (size_t)g.width * g.height, fp) == (size_t)g.width * g.height, "%s written", path);
      if (fp) fclose(fp);
      free(in); free(frame);
      liz_tx_free(tx); liz_encoder_free(enc);
    }
  if (faults) printf("%d FAILED\n", faults);
  else printf("dumped %d frames into %s\n", 2 * LIZ_RINGS, dir);
  return faults ? 1 : 0;
}

int main(int argc, char **argv) {
  if (argc > 2 && !strcmp(argv[1], "--dump")) return dump(argv[2]);
  printf("lizard %s, vector paths %d\n", liz_version(), liz_simd());
  formats();
  if (argc > 1 && argv[1][0]) picker(argv[1]);
  liz_decoder *d = liz_decoder_new(0);
  CHECK(d, "a decoder");
  if (!d) return 1;
  test_stream(d);
  const char *mb = getenv("LIZ_TEST_MB");
  const size_t bytes = (size_t)((mb ? atof(mb) : 36.0) * 1000000);
  file(d, 2, NULL, bytes);
  if (argc > 2) file(d, 1, argv[2], bytes / 3);
  if (argc > 2) session(argv[2]);
  liz_decoder_free(d);
  printf(faults ? "%d FAILED\n" : "all passed\n", faults);
  return faults ? 1 : 0;
}
