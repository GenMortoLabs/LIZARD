#include "fmt.h"
#include "layout.h"
#include "ldpc.h"
#include "rs.h"
#include <math.h>
#include <string.h>

const int OB_TIER_RATE[OB_TIERS] = { OB_RATE_8PSK + 5, OB_RATE_8PSK + 3, 6, 4, 3, 2 };
const char *const OB_TIER_NAME[OB_TIERS] = { "8-PSK 4/5", "8-PSK 2/3", "6/7", "3/4", "2/3", "1/2" };

// ai: two slots a coefficient: a QPSK block's slots its code's sent bits (the pilots are apart from the blocks,
// ai: lizard_phy.c), an 8-PSK block's twice its coefficients, three sent bits each, the last padded
int ob_block_slots(int rate) {
  const int nt = ldpc_sent_bits(ob_rate_code(rate));
  return ob_rate_bits(rate) == 3 ? 2 * ((nt + 2) / 3) : nt;
}

int ob_fmt_layout(int version, const int count[OB_TIERS]) {
  if (version < OB_FMT_VERSION_MIN || version > OB_FMT_VERSION_MAX) return 0;
  long long used = 0;
  for (int i = 0; i < OB_TIERS; i++) {
    if (count[i] < 0) return 0;
    used += (long long)count[i] * ob_block_slots(OB_TIER_RATE[i]);
  }
  return used == (long long)version * OB_FMT_SLOTS;
}

// ai: The configurations in index order (fmt.h): a version's, then within it by each tier's count from the innermost
// ai: (the 8-PSK 4/5's), each from 0, the 1/2 count the rest. Every block is a whole number of OB_FMT_UNIT slots (U: 5,
// ai: 6, 7, 8, 9, 12) and a version 20 of them, so a version's layouts are those of a room of 20 v units filled exactly,
// ai: counted by the exact tables: E[k][r] the layouts of the last k tiers with their units summing to r (E[1] 1 where
// ai: the 1/2's units divide r, E[OB_TIERS] every tier's). With the counts before tier q fixed, the layouts whose tier-q
// ai: count is x number E[OB_TIERS - 1 - q][r - U[q] x]. The version sums BEFORE[v] the layouts of every version before.
// ai: Built once, at the first use, by running sums (a tier at a time, from the 1/2), a few us; nothing stored. A code
// ai: whose block is not whole units leaves the tables unbuilt and every index refused (U < 0).
static uint32_t E[OB_TIERS + 1][OB_FMT_ROOM_MAX + 1];
static uint64_t BEFORE[OB_FMT_VERSION_MAX + 2];
static int U[OB_TIERS], units_ok;
// ai: GF(256) (rs.c's field, 0x11d), the byte sets' solve; the gate (ob_fmt_gate): built with the tables
static uint8_t GEXP[512], GLOG[256];
static int16_t GATE[8 * OB_FMT_BYTES_MAX + 1];
static int tables_state;   // ai: 0 none, 1 building, 2 built
static int room(int version) { return version * (OB_FMT_SLOTS / OB_FMT_UNIT); }
static void build_tables(void) {
  units_ok = 1;
  for (int q = 0; q < OB_TIERS; q++) {
    const int sl = ob_block_slots(OB_TIER_RATE[q]);
    U[q] = sl > 0 && sl % OB_FMT_UNIT == 0 ? sl / OB_FMT_UNIT : -1;
    if (U[q] < 1) units_ok = 0;
  }
  memset(E, 0, sizeof E);
  if (units_ok) {
    // ai: one more tier's block in the exact sums at a time, the 1/2 first (E[1]), then the 2/3 (E[2]), and so on inward
    static uint32_t e[OB_FMT_ROOM_MAX + 1];
    memset(e, 0, sizeof e); e[0] = 1;
    for (int k = 1; k <= OB_TIERS; k++) {
      const int u = U[OB_TIERS - k];
      for (int r = u; r <= OB_FMT_ROOM_MAX; r++) e[r] += e[r - u];
      memcpy(E[k], e, sizeof e);
    }
  }
  BEFORE[0] = 0;
  for (int v = OB_FMT_VERSION_MIN; v <= OB_FMT_VERSION_MAX; v++) BEFORE[v - OB_FMT_VERSION_MIN + 1] = BEFORE[v - OB_FMT_VERSION_MIN] + E[OB_TIERS][room(v)];
  int x = 1;
  for (int i = 0; i < 255; i++) { GEXP[i] = (uint8_t)x; GLOG[x] = (uint8_t)i; x <<= 1; if (x & 256) x ^= 0x11d; }
  for (int i = 255; i < 512; i++) GEXP[i] = GEXP[i - 255];
  // ai: the gate: a read at random agrees with some word within d of m cells at most WORDS x sum_{i <= d} C(m, i) / 2^m
  const double words = (double)OB_FMT_CONFIGS * OB_FMT_CLOCKS, budget = OB_FMT_GARBAGE / OB_FMT_GATES;
  for (int m = 0; m <= 8 * OB_FMT_BYTES_MAX; m++) {
    double sum = 0, c = 1;
    GATE[m] = -1;
    for (int d = 0; d <= m; d++) {
      sum += c;
      if (words * sum * ldexp(1.0, -m) > budget) break;
      GATE[m] = (int16_t)d;
      c = c * (m - d) / (d + 1);
    }
  }
}
static void tables(void) {
  if (__atomic_load_n(&tables_state, __ATOMIC_ACQUIRE) == 2) return;
  int none = 0;
  if (__atomic_compare_exchange_n(&tables_state, &none, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
    build_tables();
    __atomic_store_n(&tables_state, 2, __ATOMIC_RELEASE);
  } else while (__atomic_load_n(&tables_state, __ATOMIC_ACQUIRE) != 2) {}
}

uint64_t ob_fmt_before(int version) {
  tables();
  if (version < OB_FMT_VERSION_MIN) return 0;
  if (version > OB_FMT_VERSION_MAX + 1) version = OB_FMT_VERSION_MAX + 1;
  return BEFORE[version - OB_FMT_VERSION_MIN];
}

uint32_t ob_fmt_room(int k, int r) {
  tables();
  if (k < 1 || k > OB_TIERS || r < 0 || r > OB_FMT_ROOM_MAX) return 0;
  return E[k][r];
}

int64_t ob_fmt_index(int version, const int count[OB_TIERS]) {
  if (!ob_fmt_layout(version, count)) return -1;
  tables();
  if (!units_ok) return -1;
  int64_t i = (int64_t)BEFORE[version - OB_FMT_VERSION_MIN];
  int r = room(version);
  for (int q = 0; q + 1 < OB_TIERS; q++) {
    const uint32_t *e = E[OB_TIERS - 1 - q];
    for (int x = 0; x < count[q]; x++) i += e[r - U[q] * x];
    r -= U[q] * count[q];
  }
  return i;
}

int ob_fmt_config(int64_t index, int *version, int count[OB_TIERS]) {
  if (index < 0 || (uint64_t)index >= OB_FMT_CONFIGS) return -1;
  tables();
  if (!units_ok || (uint64_t)index >= BEFORE[OB_FMT_VERSION_MAX + 1 - OB_FMT_VERSION_MIN]) return -1;
  int v = OB_FMT_VERSION_MIN;
  while ((int64_t)BEFORE[v + 1 - OB_FMT_VERSION_MIN] <= index) v++;
  int64_t q = index - (int64_t)BEFORE[v - OB_FMT_VERSION_MIN];
  int r = room(v);
  for (int t = 0; t + 1 < OB_TIERS; t++) {
    const uint32_t *e = E[OB_TIERS - 1 - t];
    int x = 0;
    for (; q >= (int64_t)e[r - U[t] * x]; x++) q -= e[r - U[t] * x];
    count[t] = x;
    r -= U[t] * x;
  }
  *version = v;
  count[OB_TIERS - 1] = r / U[OB_TIERS - 1];
  return 0;
}

int ob_fmt_pack(const ob_fmt_t *f, uint8_t data[OB_FMT_DATA]) {
  const int64_t i = ob_fmt_index(f->version, f->count);
  if (i < 0 || f->fps < 0 || f->fps > OB_FMT_FPS_MAX || f->delay < 1 || f->delay > OB_FMT_DELAY_MAX) return -1;
  // ai: the clock k: 0 a still (its delay not stated), else fps 1 to 240 with delay 1 to 30
  const uint64_t k = f->fps ? 1 + (uint64_t)(f->fps - 1) * OB_FMT_DELAY_MAX + (uint64_t)(f->delay - 1) : 0;
  const uint64_t x = (uint64_t)i * OB_FMT_CLOCKS + k;
  for (int k = 0; k < OB_FMT_DATA; k++) data[k] = (uint8_t)(x >> (8 * (OB_FMT_DATA - 1 - k)));
  return 0;
}

void ob_whiten_fill(uint8_t *out, int n) {
  uint32_t s = 0x7fffff;
  for (int i = 0; i < n; i++) { const uint32_t b = ((s >> 22) ^ (s >> 17)) & 1; s = ((s << 1) | b) & 0x7fffff; out[i] = (uint8_t)b; }
}

void ob_fmt_mask(uint8_t *m, int bytes) {
  uint8_t w[8 * OB_FMT_BYTES_MAX];
  if (bytes > OB_FMT_BYTES_MAX) bytes = OB_FMT_BYTES_MAX;
  ob_whiten_fill(w, 8 * bytes);
  for (int k = 0; k < bytes; k++) {
    uint8_t v = 0;
    for (int b = 0; b < 8; b++) v = (uint8_t)((v << 1) | w[8 * k + b]);
    m[k] = v;
  }
}

// Whole word runs inside the band: the word's cells are the band's whole runs of word cells (the rings' bands end on
// a run boundary, so that is half of them), and a partial run at a band's end would stay light, unflagged, rather than
// run past the band over the reserve and the corner mark.
int ob_fmt_side_cells(int side, int reserve) {
  const int w = ob_thin_cells(side, reserve) / (2 * OB_BAND_RUN) * OB_BAND_RUN;
  return w >= OB_FMT_SIDE_CELLS ? w : 0;
}

// From the cells, not from a table of rings: a layout's band says the code it holds, so the painter, the reader and
// the templates that flag the word's cells agree on every ring.
int ob_fmt_bytes(int side, int reserve) {
  const int w = ob_fmt_side_cells(side, reserve), b = 4 * (w / 8);
  return b > OB_FMT_BYTES_MAX ? OB_FMT_BYTES_MAX : b;
}

// Byte k goes to frame side k % 4, eight consecutive cells at 8 * (k / 4). So a side lost to glare costs every
// fourth byte, a quarter of the word, and a smear along one side takes consecutive bytes of one quarter rather than
// of the whole word.
int ob_fmt_bit(const uint8_t *cw, int bytes, int edge, int cell) {
  const int k = 4 * (cell >> 3) + edge;
  if (edge < 0 || edge > 3 || cell < 0 || k >= bytes) return 0;
  return (cw[k] >> (7 - (cell & 7))) & 1;
}

int ob_fmt_encode(const ob_fmt_t *f, uint8_t *cw, int bytes) {
  if (bytes < OB_FMT_BYTES || bytes > OB_FMT_BYTES_MAX) return -1;
  memset(cw, 0, (size_t)bytes);
  if (ob_fmt_pack(f, cw)) return -1;
  rs_encode(cw, OB_FMT_DATA, bytes - OB_FMT_DATA);
  uint8_t m[OB_FMT_BYTES_MAX];
  ob_fmt_mask(m, bytes);
  for (int k = 0; k < bytes; k++) cw[k] ^= m[k];
  return 0;
}

// RS can miscorrect past its distance: an index under OB_FMT_CONFIGS x OB_FMT_CLOCKS is the one check past its own. A
// false word costs that one frame (its blocks fail their CRC-64), never a byte of a file.
static int accept(const uint8_t *cw, ob_fmt_t *f) {
  memset(f, 0, sizeof *f);
  uint64_t x = 0;
  for (int k = 0; k < OB_FMT_DATA; k++) x = x << 8 | cw[k];
  const uint64_t c = x;
  if (c >= OB_FMT_CONFIGS * OB_FMT_CLOCKS || ob_fmt_config((int64_t)(c / OB_FMT_CLOCKS), &f->version, f->count)) {
    memset(f, 0, sizeof *f);
    return 0;
  }
  const uint64_t k = c % OB_FMT_CLOCKS;
  f->fps = k ? 1 + (int)((k - 1) / OB_FMT_DELAY_MAX) : 0; f->delay = k ? 1 + (int)((k - 1) % OB_FMT_DELAY_MAX) : 1;
  return 1;
}

int ob_fmt_gate(int m) { tables(); return m < 0 || m > 8 * OB_FMT_BYTES_MAX ? -1 : GATE[m]; }

static uint8_t gmul(uint8_t a, uint8_t b) { return a && b ? GEXP[GLOG[a] + GLOG[b]] : 0; }
// ai: the side of least |q| sum outside `skip` (a mask of sides), as a mask; the lower side on a tie
static int least_side(const double *sd, int skip) {
  int b = 0;
  double v = 1e300;
  for (int s = 0; s < 4; s++) if (!(skip >> s & 1) && sd[s] < v) { v = sd[s]; b = 1 << s; }
  return b;
}

#ifndef OB_FMT_READER
#define OB_FMT_READER 3   // ai: lab (research/build/word-codes-2026-11-26 shim's A/B): 0 the hard reader, 1 the byte sets, 2 both,
                          // ai: 3 the hard reader, the byte sets where it reads nothing
#endif
enum { FMT_SETS = 1 + OB_FMT_DATA * OB_FMT_SWAP + OB_FMT_DATA, FMT_TOP = OB_FMT_DATA + OB_FMT_SWAP, FMT_CANDS = OB_FMT_BYTES_MAX + FMT_SETS };

int ob_fmt_decode(const float *q, int cells, int bytes, ob_fmt_t *f) {
  const int nroots = bytes - OB_FMT_DATA;
  if (bytes < OB_FMT_BYTES || bytes > OB_FMT_BYTES_MAX || cells < 8 * ((bytes + 3) / 4)) return -1;
  tables();
  uint8_t m[OB_FMT_BYTES_MAX], cand[FMT_CANDS][OB_FMT_DATA], cert[FMT_CANDS];
  int nc = 0;
  ob_fmt_mask(m, bytes);
  ob_fmt_t g;
  // ai: RS's own decodes of the hard read: errors alone, then the least confident bytes (a byte's least |q|) erased, 2
  // ai: more a step, to nroots - 1 (rs_decode_er refuses past 2e + f <= nroots): 1, 3, 5, ... on the even nroots
  if (OB_FMT_READER != 1) {
    uint8_t cw[OB_FMT_BYTES_MAX], got[OB_FMT_BYTES_MAX];
    float worst[OB_FMT_BYTES_MAX];
    for (int k = 0; k < bytes; k++) {
      const float *qk = q + (k & 3) * cells + 8 * (k >> 2);
      uint8_t v = 0;
      float lo = 1;
      for (int b = 0; b < 8; b++) { const float x = qk[b], a = x < 0 ? -x : x; v = (uint8_t)((v << 1) | (x > 0)); if (a < lo) lo = a; }
      cw[k] = v ^ m[k]; worst[k] = lo;
    }
    int order[OB_FMT_BYTES_MAX];
    uint8_t used[OB_FMT_BYTES_MAX] = { 0 };
    for (int ne = 0; ne < bytes; ne++) {
      int pick = -1;
      for (int k = 0; k < bytes; k++) if (!used[k] && (pick < 0 || worst[k] < worst[pick])) pick = k;   // the lower index wins a tie
      used[pick] = 1; order[ne] = pick;
    }
    for (int ne = -1; ne <= nroots - 1; ne = ne < 0 ? 2 - ((nroots - 1) & 1) : ne + 2) {
      memcpy(got, cw, (size_t)bytes);
      if ((ne < 0 ? rs_decode(got, bytes, nroots) : rs_decode_er(got, bytes, nroots, order, ne)) >= 0 && accept(got, &g)) {
        if (OB_FMT_READER == 0 || OB_FMT_READER == 3) { *f = g; return 0; }   // ai: the hard reader takes the first
        cert[nc] = 1; memcpy(cand[nc++], got, OB_FMT_DATA);
      }
    }
  }
  // ai: the sides: a side's |q| sum; one under OB_FMT_SIDE_KEEP of the best, among the two weakest, left out of the
  // ai: agreement and the byte sets (its cells 0)
  double sd[4] = { 0 };
  for (int s = 0; s < 4; s++) for (int i = 0; i < cells; i++) { const float x = q[s * cells + i]; sd[s] += x < 0 ? -x : x; }
  const int d1 = least_side(sd, 0), d2 = d1 | least_side(sd, d1);
  const double top = OB_FMT_SIDE_KEEP * fmax(fmax(sd[0], sd[1]), fmax(sd[2], sd[3]));
  int low = 0;
  for (int s = 0; s < 4; s++) low |= sd[s] < top ? 1 << s : 0;
  const int keep = 15 & ~(low & d2);
  float qs[4 * 8 * OB_FMT_BYTES_MAX];
  for (int s = 0; s < 4; s++) for (int i = 0; i < cells; i++) qs[s * cells + i] = keep >> s & 1 ? q[s * cells + i] : 0.0f;
  // ai: the byte sets: each byte's hard value (dark 1, the mask off), its reliability (its least |qs|) and its weakest
  // ai: bit; the FMT_TOP most reliable (the lower index first on a tie); set 0 the six most reliable, then each swapped
  // ai: for one of the next OB_FMT_SWAP, then each with its weakest bit flipped; each solved over GF(256) (G: a data
  // ai: byte's coefficient at each codeword byte, RS's own encoding of it)
  if (OB_FMT_READER != 0) {
    uint8_t hb[OB_FMT_BYTES_MAX], wk[OB_FMT_BYTES_MAX], G[OB_FMT_DATA][OB_FMT_BYTES_MAX];
    float rl[OB_FMT_BYTES_MAX];
    for (int k = 0; k < bytes; k++) {
      const float *qk = qs + (k & 3) * cells + 8 * (k >> 2);
      uint8_t v = 0, w = 0;
      float lo = 3e38f;
      for (int b = 0; b < 8; b++) { const float x = qk[b], a = x < 0 ? -x : x; v = (uint8_t)((v << 1) | (x > 0)); if (a < lo) { lo = a; w = (uint8_t)b; } }
      hb[k] = v ^ m[k]; rl[k] = lo; wk[k] = w;
    }
    int tb[FMT_TOP];
    const int ntop = bytes < FMT_TOP ? bytes : FMT_TOP;
    for (int k = 0; k < bytes; k++) {
      int rank = 0;
      for (int i = 0; i < bytes; i++) rank += rl[i] > rl[k] || (rl[i] == rl[k] && i < k);
      if (rank < ntop) tb[rank] = k;
    }
    for (int d = 0; d < OB_FMT_DATA; d++) {
      uint8_t c[OB_FMT_BYTES_MAX] = { 0 };
      c[d] = 1;
      rs_encode(c, OB_FMT_DATA, nroots);
      for (int k = 0; k < bytes; k++) G[d][k] = c[k];
    }
    for (int t = 0; t < FMT_SETS; t++) {
      int p[OB_FMT_DATA];
      for (int r = 0; r < OB_FMT_DATA; r++) p[r] = tb[r];
      if (t >= 1 && t <= OB_FMT_DATA * OB_FMT_SWAP) {
        const int j = OB_FMT_DATA + (t - 1) % OB_FMT_SWAP;
        if (j >= ntop) continue;
        p[(t - 1) / OB_FMT_SWAP] = tb[j];
      }
      const int fl = t > OB_FMT_DATA * OB_FMT_SWAP ? t - (OB_FMT_DATA * OB_FMT_SWAP + 1) : -1;
      uint8_t A[OB_FMT_DATA][OB_FMT_DATA + 1];
      for (int r = 0; r < OB_FMT_DATA; r++) {
        for (int d = 0; d < OB_FMT_DATA; d++) A[r][d] = G[d][p[r]];
        A[r][OB_FMT_DATA] = hb[p[r]] ^ (r == fl ? (uint8_t)(0x80 >> wk[p[r]]) : 0);
      }
      int ok = 1;
      for (int c = 0; c < OB_FMT_DATA && ok; c++) {
        int pr = c;
        while (pr < OB_FMT_DATA && !A[pr][c]) pr++;
        if (pr == OB_FMT_DATA) { ok = 0; break; }
        if (pr != c) for (int j = 0; j <= OB_FMT_DATA; j++) { const uint8_t x = A[c][j]; A[c][j] = A[pr][j]; A[pr][j] = x; }
        const uint8_t iv = GEXP[255 - GLOG[A[c][c]]];
        for (int j = 0; j <= OB_FMT_DATA; j++) A[c][j] = gmul(A[c][j], iv);
        for (int r = 0; r < OB_FMT_DATA; r++) {
          const uint8_t fr = r == c ? 0 : A[r][c];
          if (fr) for (int j = 0; j <= OB_FMT_DATA; j++) A[r][j] ^= gmul(fr, A[c][j]);
        }
      }
      if (!ok) continue;
      uint8_t d[OB_FMT_DATA];
      for (int r = 0; r < OB_FMT_DATA; r++) d[r] = A[r][OB_FMT_DATA];
      if (accept(d, &g)) { cert[nc] = 0; memcpy(cand[nc++], d, OB_FMT_DATA); }
    }
  }
  // ai: each candidate taken on RS's own certificate (a decode within 2e + f <= nroots) or, a byte set's, through the
  // ai: gate: over every side's cells read at |q| >= OB_FMT_TAU, its disagreements on all four sides, on all but the
  // ai: weakest, or on all but the two weakest, within ob_fmt_gate of the cells compared; of those taken, the one that
  // ai: agrees best with the kept cells (the first on a tie)
  int best = -1;
  double ba = -1e300;
  for (int c = 0; c < nc; c++) {
    uint8_t cw[OB_FMT_BYTES_MAX] = { 0 };
    memcpy(cw, cand[c], OB_FMT_DATA);
    rs_encode(cw, OB_FMT_DATA, nroots);
    for (int k = 0; k < bytes; k++) cw[k] ^= m[k];
    if (!cert[c]) {
      int mc[3] = { 0 }, dis[3] = { 0 }, through = 0;
      for (int s = 0; s < 4; s++) for (int i = 0; i < cells; i++) {
        const float x = q[s * cells + i];
        if ((x < 0 ? -x : x) < OB_FMT_TAU) continue;
        const int wrong = (x > 0) != ob_fmt_bit(cw, bytes, s, i), side = 1 << s;
        mc[0]++; dis[0] += wrong;
        if (!(side & d1)) { mc[1]++; dis[1] += wrong; }
        if (!(side & d2)) { mc[2]++; dis[2] += wrong; }
      }
      for (int k = 0; k < OB_FMT_GATES; k++) { const int e = ob_fmt_gate(mc[k]); through |= e >= 0 && dis[k] <= e; }
      if (!through) continue;
    }
    double a = 0;
    for (int s = 0; s < 4; s++) for (int i = 0; i < cells; i++) a += ob_fmt_bit(cw, bytes, s, i) ? qs[s * cells + i] : -qs[s * cells + i];
    if (a > ba) { ba = a; best = c; }
  }
  if (best < 0) return -1;
  accept(cand[best], f);
  return 0;
}
