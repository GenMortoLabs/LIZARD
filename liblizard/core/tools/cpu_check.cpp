// ai: The CPU decoder's check: recorded frames through the native C (cpu/codec.h), on one thread or several.
//   lizard_cpu_check info
//   lizard_cpu_check replay <run> [frames] [threads] [seq|none|time]
// ai: replay: the frames of the recording research/replays/real/<run>.lizard (tools/recording.h; a path with a '/'
// ai: too), each decoded once and on its own (nothing carries from frame to frame), so the block total is comparable
// ai: with `node scripts/exp/capture_check.mjs` (its default arm, blind) on the same run. seq (one thread, the default
// ai: there) and none (the default on several threads) differ only in the hash below: a frame's
// ai: result does not depend on the order frames finish in, and the digest over every frame's result (what it found,
// ai: its word, its blocks, each block's iterations and estimate) is the same at any thread count: the race check. On
// ai: one thread a second digest, "floats", is the codec's own hash of the floats and soft values behind each decode:
// ai: with the first, the vector build's check against the scalar one. time (one thread): seq without that hash, which
// ai: hashes every coefficient and soft value of a frame (about 4 ms a frame on an S26 core): the stage times as the
// ai: receivers run.
//   lizard_cpu_check blocks [threads]
// ai: blocks: frames from stdin in groups, as lizard_gpu_check blocks takes them (a u32 count, 0 ends, then a frame
// ai: each: u32 w, h, tag and w h bytes of luma), each decoded once on `threads` threads (8), each on its own, and the
// ai: lens's axis at the frame's centre (as a replay's axes give it): a frame's reading to stdout, u32 tag, found, the
// ai: version decoded at (0 none), verified blocks, and of them those not the test stream's (the receiver's judge,
// ai: XferJudge), then u32 0xFFFFFFFF and the records' count after each group: the print lab's in-process decode
// ai: (research/build/print-2026-11-18).
// ai: info runs on its own; replay reads a recording, the lab's research/ (LIZ_BARCODE), which is not published.
// ai: Env: LIZ_BARCODE (../research), LIZ_PASSES (1: timing passes over the frames), LIZ_NMAX (LIZARD_N_MAX, 1536: every picture of the ladder, as the receiver's pool).
// ai: LIZ_PERFRAME=1 (replay): a line a frame after the run (below).
#include "codec.h"
#include "json.hpp"
extern "C" {
#include "lizard_phy.h"
}
#include "axes.h"
#include "recording.h"
#include "xfer_rx_core.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

// ai: Smart decoding (ReceiverConfig::smart): on unless LIZ_LDPC_STOP=off (the lab's switch: the classical stall rule at
// ai: 30 in place of the learned stop at 60, codec.h cpu_dec_classic)
static bool smartOf() {
  const char* s = getenv("LIZ_LDPC_STOP");
  return !(s && std::string(s) == "off");
}

static double nowMs() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::string envOr(const char* k, const char* d) { const char* v = getenv(k); return v ? v : d; }

// ai: tried: the blocks the LDPC ran on (not declined); converged: those whose syndrome cleared; wrong: those converged
// ai: to a codeword the block CRC then refused (a wrong codeword: what a false block past the CRC needs first)
struct FrameResult { cpu_frame_t fr{}; int got = 0; double ms = 0; uint64_t digest = 0; uint32_t deep = 0; int tried = 0, converged = 0, wrong = 0; };

static void fnv(uint64_t& h, const void* p, size_t n) {
  const uint8_t* b = (const uint8_t*)p;
  for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
}

// ai: What a frame's decode produced, less its timings.
static uint64_t digestOf(const cpu_dec_t* d, const cpu_frame_t& fr, int got, const uint8_t* blocks, const uint8_t* ok, int bb) {
  uint64_t h = 1469598103934665603ull;
  const int head[6] = {fr.found, fr.ring, fr.n, fr.word, fr.version, got};
  fnv(h, head, sizeof head);
  if (fr.found) fnv(h, fr.quad, sizeof fr.quad);
  if (fr.n) {
    fnv(h, ok, (size_t)fr.total);
    for (int b = 0; b < fr.total; b++) if (ok[b]) fnv(h, blocks + (size_t)b * bb, (size_t)bb);
    const int8_t* its; const float* est;
    cpu_dec_block_stats(d, &its, &est);
    if (its) fnv(h, its, (size_t)fr.total);
    if (est) fnv(h, est, (size_t)fr.total * sizeof(float));
  }
  return h;
}

static int replay(const std::string& run, int want, int threads, std::string mode) {
  std::string why;
  auto rec = openRecording(envOr("LIZ_BARCODE", "../research"), run, why);
  if (!rec) { fprintf(stderr, "%s\n", why.c_str()); return 2; }
  const std::string meta = rec->meta();
  int frames = (int)rec->frames().size();
  if (want > 0) frames = std::min(frames, want);
  const nlohmann::json mj = nlohmann::json::parse(meta, nullptr, false);
  std::vector<std::vector<uint8_t>> px;
  std::vector<std::pair<int, int>> dims;
  for (int i = 0; i < frames; i++) {
    std::vector<uint8_t> b;
    if (!rec->frame((size_t)i, b, why)) { fprintf(stderr, "%s: the frames stop there\n", why.c_str()); break; }
    px.push_back(std::move(b));
    dims.push_back({(int)rec->frames()[i].w, (int)rec->frames()[i].h});
  }
  frames = (int)px.size();
  if (!frames) { fprintf(stderr, "no frames in %s\n", recordingPath(envOr("LIZ_BARCODE", "../research"), run).c_str()); return 2; }
  if (mode.empty()) mode = threads == 1 ? "seq" : "none";
  if ((mode == "seq" || mode == "time") && threads != 1) { fprintf(stderr, "%s runs on one thread\n", mode.c_str()); return 2; }
  const bool hashing = threads == 1 && mode != "time";
  const auto axes = replayAxes(mj, dims);
  const int passes = std::max(1, atoi(envOr("LIZ_PASSES", "1").c_str())), nmax = atoi(envOr("LIZ_NMAX", std::to_string(LIZARD_N_MAX).c_str()).c_str());
  std::vector<FrameResult> res(frames);
  std::vector<double> passMs;
  std::vector<double> prof(CPU_PROF_N, 0.0);
  std::atomic<bool> failed{false};
  for (int pass = 0; pass < passes; pass++) {
    const double t0 = nowMs();
    std::vector<std::thread> th;
    for (int t = 0; t < threads; t++) th.emplace_back([&, t] {
      cpu_dec_t* d = cpu_dec_new(nmax);
      if (d && !smartOf()) cpu_dec_classic(d, 1);
      if (!d) { failed = true; return; }
      const int bb = cpu_dec_block_bytes(d), top = cpu_dec_top(d);
      std::vector<uint8_t> blocks((size_t)top * bb), ok(top);
      cpu_prof_reset();
      for (int i = t; i < frames; i += threads) {
        FrameResult r;
        if (hashing) cpu_hash_arm();
        const double a = nowMs();
        cpu_dec_set_axis(axes[i][0], axes[i][1]);
        r.got = cpu_dec_frame(d, px[i].data(), dims[i].first, dims[i].second, blocks.data(), ok.data(), &r.fr);
        r.ms = nowMs() - a;
        r.digest = digestOf(d, r.fr, r.got, blocks.data(), ok.data(), bb);
        if (hashing) r.deep = cpu_hash_take();
        if (r.fr.n) {
          const int8_t* its; const float* est;
          cpu_dec_block_stats(d, &its, &est);
          for (int b = 0; its && b < std::min(r.fr.total, top); b++) {
            r.tried += its[b] != -2; r.converged += its[b] >= 0; r.wrong += its[b] >= 0 && !ok[(size_t)b];
          }
        }
        res[i] = r;
      }
      if (threads == 1) for (int k = 0; k < CPU_PROF_N; k++) prof[k] = cpu_prof_ms(k);
      cpu_dec_free(d);
    });
    for (auto& x : th) x.join();
    passMs.push_back(nowMs() - t0);
  }
  if (failed) { fprintf(stderr, "the codec refused a decoder\n"); return 1; }
  long blocks = 0, tried = 0, converged = 0, wrong = 0;
  int found = 0, words = 0, finished = 0;
  uint64_t all = 1469598103934665603ull, deep = 1469598103934665603ull;
  std::vector<double> ms;
  for (auto& r : res) {
    blocks += r.got; found += r.fr.found != 0; words += r.fr.word != 0; finished += r.fr.n != 0;
    tried += r.tried; converged += r.converged; wrong += r.wrong;
    fnv(all, &r.digest, sizeof r.digest);
    fnv(deep, &r.deep, sizeof r.deep);
    ms.push_back(r.ms);
  }
  // ai: LIZ_PERFRAME=1: a line a frame, in frame order after the run, in lizard_gpu_check's form for the fields the C has
  // ai: ("frame <index> found <0|1> ring <r> version <v> blocks <n> word <v>", word 0 where none read, then the pilots'
  // ai: readings "r <r> sd <sd> r2 <r2> sd2 <sd2> psubch <n>" (codec.h pilot_*, psubch 0 where none were read), then
  // ai: "count <a> <b> <t> <c>", the word's 6/7, 3/4, 2/3 and 1/2 blocks), so one run of many cells
  // ai: splits by frame (scripts/gpu/native/peaks.mjs readFrames)
  if (envOr("LIZ_PERFRAME", "") == "1")
    for (int i = 0; i < frames; i++) {
      const auto& r = res[(size_t)i];
      printf("frame %d found %d ring %d version %d blocks %d word %d r %g sd %g r2 %g sd2 %g psubch %d count %d %d %d %d %d %d\n", i, r.fr.found != 0, r.fr.ring, r.fr.version, r.got,
             r.fr.word ? r.fr.version : 0, r.fr.pilot_r[0], r.fr.pilot_sd[0], r.fr.pilot_r[1], r.fr.pilot_sd[1], r.fr.pilot_subch, r.fr.count[0], r.fr.count[1], r.fr.count[2], r.fr.count[3], r.fr.count[4], r.fr.count[5]);
    }
  std::sort(ms.begin(), ms.end());
  std::sort(passMs.begin(), passMs.end());
  double sum = 0;
  for (double v : ms) sum += v;
  char deepText[40] = "";
  if (hashing) snprintf(deepText, sizeof deepText, ", floats %016llx", (unsigned long long)deep);
  printf("%s: %d frames, %d found, %d words, %d finished, %ld verified blocks; digest %016llx%s (%s, %s)\n", run.c_str(), frames, found, words, finished, blocks,
         (unsigned long long)all, deepText, mode.c_str(), cpu_simd() ? "vector" : "scalar");
  printf("  LDPC: %ld blocks tried, %ld converged, %ld converged and refused by the CRC (a wrong codeword)\n", tried, converged, wrong);
  printf("  %d thread%s: %.2f ms a frame on its thread (median %.2f, slowest %.1f); a pass of the frames %.0f ms, %.1f frames a second\n", threads, threads == 1 ? "" : "s", sum / frames, ms[ms.size() / 2],
         ms.back(), passMs[passMs.size() / 2], 1000.0 * frames / passMs[passMs.size() / 2]);
  if (threads == 1) {
    // ai: cpu/codec.h CPU_PROF_*, in their order
    const double per = 1.0 / frames;
    printf("  stages, ms a frame: finder (grey marks %.2f, traced border %.2f, its lens %.2f, score %.2f, track %.2f), mesh %.2f, sample %.2f, detrend %.2f, transform %.2f, LLR %.2f, LDPC %.2f\n",
           prof[0] * per, prof[2] * per, prof[3] * per, prof[4] * per, prof[5] * per, prof[1] * per, prof[6] * per, prof[7] * per, prof[8] * per, prof[9] * per, prof[10] * per);
  }
  return 0;
}

static int blocksFromStdin(int threads) {
  const int nmax = atoi(envOr("LIZ_NMAX", std::to_string(LIZARD_N_MAX).c_str()).c_str());
  std::vector<cpu_dec_t*> decs;
  for (int t = 0; t < threads; t++) {
    decs.push_back(cpu_dec_new(nmax));
    if (decs.back() && !smartOf()) cpu_dec_classic(decs.back(), 1);
    if (!decs.back()) { fprintf(stderr, "the codec refused a decoder\n"); return 1; }
  }
  const int bb = cpu_dec_block_bytes(decs[0]), top = cpu_dec_top(decs[0]);
  lizard::XferJudge judge;
  auto readAll = [](void* p, size_t n) { return fread(p, 1, n, stdin) == n; };
  long frames = 0;
  const double t0 = nowMs();
  for (;;) {
    uint32_t n = 0;
    if (!readAll(&n, 4) || n == 0) break;
    std::vector<std::array<uint32_t, 3>> hd(n);
    std::vector<std::vector<uint8_t>> px(n), packed(n);
    std::vector<cpu_frame_t> fr(n);
    std::vector<int> got(n, 0);
    for (uint32_t i = 0; i < n; i++) {
      if (!readAll(hd[i].data(), 12) || !hd[i][0] || !hd[i][1]) { fprintf(stderr, "blocks: a frame's header cut short\n"); return 1; }
      px[i].resize((size_t)hd[i][0] * hd[i][1]);
      if (!readAll(px[i].data(), px[i].size())) { fprintf(stderr, "blocks: a frame cut short\n"); return 1; }
    }
    std::atomic<uint32_t> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < threads; t++) th.emplace_back([&, t] {
      std::vector<uint8_t> blocks((size_t)top * bb), ok(top);
      for (uint32_t i; (i = next++) < n;) {
        const int w = (int)hd[i][0], h = (int)hd[i][1];
        cpu_dec_set_axis(w * 0.5f, h * 0.5f);
        got[i] = cpu_dec_frame(decs[(size_t)t], px[i].data(), w, h, blocks.data(), ok.data(), &fr[i]);
        for (int b = 0; b < std::min(fr[i].total, top); b++)
          if (ok[(size_t)b]) packed[i].insert(packed[i].end(), blocks.begin() + (size_t)b * bb, blocks.begin() + (size_t)b * bb + bb);
      }
    });
    for (auto& x : th) x.join();
    for (uint32_t i = 0; i < n; i++) {
      const auto jv = judge.frame(packed[i].data(), packed[i].size() / bb, [](const uint8_t*) {});
      const uint32_t rec[5] = {hd[i][2], fr[i].found ? 1u : 0u, (uint32_t)std::max(fr[i].version, 0), (uint32_t)(packed[i].size() / bb), (uint32_t)jv.bad};
      fwrite(rec, sizeof rec, 1, stdout);
    }
    const uint32_t tail[2] = {0xFFFFFFFFu, n};
    fwrite(tail, sizeof tail, 1, stdout);
    fflush(stdout);
    frames += n;
  }
  fprintf(stderr, "blocks: %ld frames, %.0f a second on %d threads\n", frames, frames / std::max(1e-3, (nowMs() - t0) / 1000), threads);
  for (auto* d : decs) cpu_dec_free(d);
  return 0;
}

int main(int argc, char** argv) {
  const std::string cmd = argc > 1 ? argv[1] : "info";
  if (cmd == "info") {
    cpu_dec_t* d = cpu_dec_new(1024);
    if (d && !smartOf()) cpu_dec_classic(d, 1);
    if (!d) { printf("the codec refused a decoder\n"); return 1; }
    printf("C decoder: blocks of %d bytes, %d a frame at most to n = 1024, %s paths, %u cores\n", cpu_dec_block_bytes(d), cpu_dec_top(d), cpu_simd() ? "vector" : "scalar", std::thread::hardware_concurrency());
    cpu_dec_free(d);
    return 0;
  }
  if (cmd == "blocks") return blocksFromStdin(argc > 2 ? std::max(1, atoi(argv[2])) : 8);
  if (cmd == "replay" && argc > 2) return replay(argv[2], argc > 3 ? atoi(argv[3]) : 0, argc > 4 ? std::max(1, atoi(argv[4])) : 1, argc > 5 ? argv[5] : "");
  fprintf(stderr, "lizard_cpu_check info | blocks [threads] | replay <run> [frames] [threads] [seq|none|time]  (the recording $LIZ_BARCODE/replays/real/<run>.lizard, ../research by default)\n");
  return 2;
}
