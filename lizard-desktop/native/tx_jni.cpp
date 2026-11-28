// ai: The desktop sender's JNI face (dev.lizard.desktop.Native): lizard-android/app/src/main/cpp/jni.cpp's Tx without its
// ai: window code: a sender made on a mapped file or the test stream, configured, and its frames put on the screen by the
// ai: native presenter (presenter.h, 2026-10-04) in the app's code area, an AWT canvas whose native window JAWT hands over.
// ai: The Kotlin side loads jawt before this library (it links libjawt). Strings and the error channel (txError) are
// ai: jni_util.h's (the receive session's JNI is liblizard's since 2026-10-31: api/jni_session.cpp).
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <jni.h>

#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <cwchar>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "jni_util.h"
#include "pack.h"
#include "portal.h"
#include "presenter.h"
#include "sender.h"
#if defined(__APPLE__)
#include "macos.h"
#endif

#include <jawt.h>
#include <jawt_md.h>

using lizard::jni::jstr;
using lizard::jni::setError;
using lizard::jni::str;

namespace {
// ai: A sender and the mutex every call into it holds: configure here on the UI's thread, take on the presenter's
// ai: thread, which only waits a moment for it (presenter.cpp lockFor)
struct Tx {
  std::unique_ptr<lizard::Sender> s;
  std::mutex mu;
  const uint8_t* map = nullptr;
  size_t mapLen = 0;
  std::string packed;   // ai: the packed file it maps (pack.h), removed with it; "" none
  uint64_t bytes = 0;   // ai: the bytes the transfer carries: the packed file's, else the file's
  ~Tx() {
    if (packed.empty()) return;
    std::error_code e;
    std::filesystem::remove(std::filesystem::u8path(packed), e);
  }
};
Tx* tx(jlong h) { return reinterpret_cast<Tx*>(h); }

// ai: The makes' epoch (2026-11-16): txCancelMakes moves it on, and a txCreate begun under an older one stops at its
// ai: next piece of work (pack's rounds of frames, the hash's source blocks); a make of -1 nothing stops (the test stream's)
std::atomic<int64_t> makes{0};

// ai: the file to send mapped read-only for as long as the sender lives (the Sender reads it in place): "" or why not;
// ai: an empty file maps nothing
std::string mapFile(const std::string& path, const uint8_t*& map, size_t& len) {
#if defined(_WIN32)
  const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  std::wstring wp(wn > 0 ? wn : 0, L'\0');
  if (wn > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wp.data(), wn);
  const HANDLE f = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  LARGE_INTEGER size{};
  if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &size)) { if (f != INVALID_HANDLE_VALUE) CloseHandle(f); return "the file could not be read"; }
  len = static_cast<size_t>(size.QuadPart);
  if (len) {
    const HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    void* v = m ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (m) CloseHandle(m);
    if (!v) { CloseHandle(f); len = 0; return "the file could not be mapped"; }
    map = static_cast<const uint8_t*>(v);
  }
  CloseHandle(f);
#else
  const int fd = open(path.c_str(), O_RDONLY);
  struct stat st{};
  if (fd < 0 || fstat(fd, &st)) { if (fd >= 0) close(fd); return "the file could not be read"; }
  len = static_cast<size_t>(st.st_size);
  if (len) {
    void* m = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) { close(fd); len = 0; return "the file could not be mapped"; }
    map = static_cast<const uint8_t*>(m);
  }
  close(fd);
#endif
  return "";
}
void unmapFile(const uint8_t* map, size_t len) {
  if (!map) return;
#if defined(_WIN32)
  UnmapViewOfFile(map);
#else
  munmap(const_cast<uint8_t*>(map), len);
#endif
}
// ai: a presenter and, on macOS, the layer it presents to (made with it, released after it)
struct Pres {
  std::unique_ptr<lizard::Presenter> p;
  void* layer = nullptr;
  ~Pres() {
    p.reset();
#if defined(__APPLE__)
    lizard::mac::detachLayer(layer);
#endif
  }
};
lizard::Presenter* pr(jlong h) { return reinterpret_cast<Pres*>(h)->p.get(); }
#if defined(__APPLE__)
// ai: the five numbers of a place (macos.h Place), a missing or short array the empty place
lizard::mac::Place placeOf(JNIEnv* e, jfloatArray a) {
  lizard::mac::Place p;
  if (!a || e->GetArrayLength(a) < 5) return p;
  jfloat v[5];
  e->GetFloatArrayRegion(a, 0, 5, v);
  p.x = v[0]; p.y = v[1]; p.w = v[2]; p.h = v[3]; p.scale = v[4];
  return p;
}
#endif
}  // namespace

// ai: path: the file to send ("" for the test stream); name as its description carries it; dir: where its packed
// ai: form goes where packing pays (pack.h, the default client's compression, the description then saying compression
// ai: 1; removed at txDestroy), and the transfer's
// ai: spill (xfer_tx.h: its symbols on disk, no encoder kept; its file unlinked as it is made). make: the epoch it was
// ai: begun under (txCancelMakes), -1 none. 0, with the reason in txError(), where it cannot go or was cancelled.
FN(jlong, txCreate)(JNIEnv* e, jclass, jstring path, jstring name, jstring dir, jlong make) {
  auto t = std::make_unique<Tx>();
  std::string p = str(e, path);
  const std::string n = str(e, name), d = str(e, dir);
  const std::function<bool()> stopped = [make] { return make >= 0 && makes.load(std::memory_order_relaxed) != make; };
  uint8_t compression = XFER_COMP_NONE;
  try {
    if (!p.empty()) {
      const lizard::Packed k = lizard::pack(p, n, d, stopped);
      if (k.packed) { t->packed = k.path; p = k.path; compression = XFER_COMP_ZSTD; }
      t->bytes = k.size;
      const std::string why = mapFile(p, t->map, t->mapLen);
      if (!why.empty()) { setError(why); return 0; }
    }
    static const uint8_t empty = 0;
    t->s = std::make_unique<lizard::Sender>(p.empty() ? nullptr : (t->map ? t->map : &empty), t->mapLen, n, compression, p.empty() ? "" : d, stopped);
  } catch (const std::exception& x) {
    unmapFile(t->map, t->mapLen);
    setError(x.what());
    return 0;
  }
  return reinterpret_cast<jlong>(t.release());
}

FN(jstring, txError)(JNIEnv* e, jclass) { return jstr(e, lizard::jni::lastError()); }

// ai: A stream file played (Sender::play, 2026-11-18): a sender of its frames, configured by txConfigure as any (the
// ai: format its own), presented as any; 0 with why in txError()
FN(jlong, txPlay)(JNIEnv* e, jclass, jstring path) {
  auto t = std::make_unique<Tx>();
  std::string why;
  try { t->s = lizard::Sender::play(str(e, path), why); } catch (const std::exception& x) { why = x.what(); }
  if (!t->s) { setError(why); return 0; }
  return reinterpret_cast<jlong>(t.release());
}

// ai: a played stream's meta.json, "" for a painting sender
FN(jstring, txStream)(JNIEnv* e, jclass, jlong h) {
  std::lock_guard<std::mutex> l(tx(h)->mu);
  const lizard::StreamPlay* p = tx(h)->s->playing();
  return jstr(e, p ? p->meta : "");
}

// ai: What a .lizard holds (2026-11-18): {"kind":"stream" or "replay","meta":<its meta.json>}; "" with why in txError()
FN(jstring, lizardInfo)(JNIEnv* e, jclass, jstring path) {
  std::string why;
  auto r = lizard::lizfile::Reader::open(str(e, path), why);
  if (!r) { setError(why); return jstr(e, ""); }
  return jstr(e, std::string("{\"kind\":\"") + (r->kind() == lizard::lizfile::Kind::Stream ? "stream" : "replay") + "\",\"meta\":" + r->meta() + "}");
}

// ai: Export (Sender::exportStart, 2026-11-18, Send's Export): the sender's frames into a stream file at path, cycles of
// ai: the file's blocks, shown meanwhile (display) or not (the GPU drained, or each CPU painter packing), packed by zstd
// ai: at level; the name and the format as the stream's meta.json names them. "" or why not.
FN(jstring, txExport)(JNIEnv* e, jclass, jlong h, jstring path, jdouble cycles, jboolean display, jint level, jstring name,
                      jint blocks, jint ring, jint fps, jint codes, jint frameBlocks) {
  lizard::Sender::ExportJob j;
  j.path = str(e, path);
  j.cycles = cycles;
  j.display = display == JNI_TRUE;
  if (level > 0) j.packing.level = level;
  j.info.name = str(e, name);
  j.info.compression = tx(h)->packed.empty() ? XFER_COMP_NONE : XFER_COMP_ZSTD;   // ai: the transfer's bytes as meta.json names them
  j.info.blocks = blocks; j.info.ring = ring; j.info.fps = fps; j.info.codes = codes; j.info.frameBlocks = frameBlocks;
  std::string r;
  try {
    std::lock_guard<std::mutex> l(tx(h)->mu);
    r = tx(h)->s->exportStart(j);
  } catch (const std::exception& x) { r = x.what(); }
  return jstr(e, r);
}

// ai: the export now or the last one: {"on","done","written","frames","bytes","path","error"}
FN(jstring, txExportState)(JNIEnv* e, jclass, jlong h) {
  const lizard::Sender::ExportState st = tx(h)->s->exportState();
  std::string err;
  for (char c : st.error) { if (c == '"' || c == '\\') err += '\\'; if (static_cast<unsigned char>(c) >= 0x20) err += c; }
  std::string p;
  for (char c : st.path) { if (c == '"' || c == '\\') p += '\\'; if (static_cast<unsigned char>(c) >= 0x20) p += c; }
  return jstr(e, std::string("{\"on\":") + (st.on ? "true" : "false") + ",\"done\":" + (st.done ? "true" : "false") +
                     ",\"written\":" + std::to_string(st.written) + ",\"frames\":" + std::to_string(st.frames) + ",\"bytes\":" + std::to_string(st.bytes) +
                     ",\"path\":\"" + p + "\",\"error\":\"" + err + "\"}");
}

// ai: Unpack with LIZARD (2026-11-18, Main.kt --unpack): a .lizard into dir (made, empty), a grey PNG a frame, its
// ai: meta.json and stats.jsonl (lizfile.h unpack); "" or why not
FN(jstring, lizardUnpack)(JNIEnv* e, jclass, jstring path, jstring dir) {
  std::string why;
  return jstr(e, lizard::lizfile::unpack(str(e, path), str(e, dir), why, true) ? "" : why);
}

// ai: the screen on or off mid-export (Sender::exportShow, Send's Hide codes): "" or why not
FN(jstring, txExportShow)(JNIEnv* e, jclass, jlong h, jboolean show) {
  std::string r;
  try {
    std::lock_guard<std::mutex> l(tx(h)->mu);
    r = tx(h)->s->exportShow(show == JNI_TRUE);
  } catch (const std::exception& x) { r = x.what(); }
  return jstr(e, r);
}

// ai: the export ended where it is (its .part removed); the sender goes on
FN(void, txExportStop)(JNIEnv*, jclass, jlong h) {
  std::lock_guard<std::mutex> l(tx(h)->mu);
  tx(h)->s->exportStop();
}

// ai: every make under way stopped at its next piece of work; the epoch a new make takes
FN(jlong, txCancelMakes)(JNIEnv*, jclass) { return ++makes; }

// ai: The code's colours (sender.h setColours, 2026-11-16): its ink and its paper, 0xRRGGBB; the next frame shown takes them
FN(void, txColours)(JNIEnv*, jclass, jlong h, jint ink, jint paper) { tx(h)->s->setColours(static_cast<uint32_t>(ink), static_cast<uint32_t>(paper)); }

// ai: the bytes the transfer carries (the packed file's where it was packed, else the file's; 0 the test stream)
FN(jlong, txBytes)(JNIEnv*, jclass, jlong h) { return static_cast<jlong>(tx(h)->bytes); }

// ai: The device and the GPU painter made ahead, off the UI thread: "" or why there is none. The device carries what the
// ai: presenter needs of it (the window's surface, the swapchain, present_wait): the code is shown from it (2026-10-07).
FN(jstring, txPrepare)(JNIEnv* e, jclass, jlong h, jstring assets) {
  const std::string a = str(e, assets);
  std::lock_guard<std::mutex> l(tx(h)->mu);
  return jstr(e, tx(h)->s->prepareGpu(a, "", &lizard::Presenter::deviceExtras()));
}

// ai: The format to paint (sub-channels, span, the rate the word states, codes side by side and the gap between them
// ai: in modules, painters) and where (painter: 0 the CPU, 1 the GPU, 2 auto; assets: the GPU's kernels and tables): ""
// ai: or the refusal. A presenter running on this sender shows the last picture until the new format's first is painted.
FN(jstring, txConfigure)(JNIEnv* e, jclass, jlong h, jint subch, jint span, jint fps, jint codes, jint gap, jint threads, jint painter,
                         jstring assets, jint psk45, jint psk23, jintArray shares) {
  lizard::TxFormat f;
  // ai: psk45, psk23: the 8-PSK 4/5 and 2/3 tiers' shares in thousandths (0 none), -1 the default senders'; shares: a
  // ai: sender's own six (the Band's, thousandths), null none
  f.subch = subch; f.span = span; f.fps = fps; f.codes = codes; f.gap = gap; f.threads = threads; f.painter = painter; f.psk45 = psk45; f.psk23 = psk23;
  if (shares && e->GetArrayLength(shares) == 6) { jint s[6]; e->GetIntArrayRegion(shares, 0, 6, s); for (int i = 0; i < 6; i++) f.shares[i] = s[i]; }
  f.assets = str(e, assets);
  // ai: the frames stay on the device for the presenter (no host copies), a second of them ahead within 256 MB, the
  // ai: swapchain's images + 1 of margin (2026-10-07)
  f.hostFrames = false;
  f.aheadSecs = 1.0;
  f.aheadBytes = 256ull << 20;
  f.margin = 9;
  std::string r;
  // ai: no C++ exception crosses into the JVM (a thread or an allocation refused inside configure would abort it):
  // ai: the reason comes back as the refusal (2026-10-04)
  try {
    std::lock_guard<std::mutex> l(tx(h)->mu);
    r = tx(h)->s->configure(f);
  } catch (const std::exception& x) {
    r = std::string("the format could not be set: ") + x.what();
  } catch (...) {
    r = "the format could not be set";
  }
  return jstr(e, r);
}

// ai: Refresh (Sender::setRefresh, 2026-11-17; Rate refresh 2026-11-12): the delays of the code rates 8-PSK 4/5, 8-PSK
// ai: 2/3, 6/7, 3/4, 2/3 and 1/2, their blocks new in every e-th, g-th, a-th, b-th, c-th and d-th picture (1 to
// ai: refresh::MAX, core/tx/refresh.h, each its own slider), the picture before's repeated between; from the next frame
// ai: made, kept across configures
FN(void, txRefresh)(JNIEnv*, jclass, jlong h, jint e, jint g, jint a, jint b, jint c, jint d) {
  const int every[OB_TIERS] = {e, g, a, b, c, d};
  std::lock_guard<std::mutex> l(tx(h)->mu);
  tx(h)->s->setRefresh(every);
}

// ai: Developer Tools' Seed (Sender::seed, 2026-11-14): a file's schedule from seed (an unsigned 32-bit value in an int),
// ai: before its first frame; false after, or for the test stream
FN(jboolean, txSeed)(JNIEnv*, jclass, jlong h, jint seed) {
  std::lock_guard<std::mutex> l(tx(h)->mu);
  return tx(h)->s->seed(static_cast<uint32_t>(seed)) ? JNI_TRUE : JNI_FALSE;
}

// ai: The blocks a frame of subch sub-channels carries under the default senders' layout (src/lizard_phy.h lizard_blocks_for),
// ai: for the Blocks slider's figures before a configure
FN(jint, blocksFor)(JNIEnv*, jclass, jint subch) { return lizard_blocks_for(subch, 1); }

// ai: A painted frame's side in pixels, a symbol and its quiet zone (sender.h side()), for an export's size before it
// ai: is made; 0 where subch and span are no format
FN(jint, frameSide)(JNIEnv*, jclass, jint subch, jint span) {
  lizard_t f{};
  if (lizard_init(&f, lizard_n_for(subch), subch, span)) return 0;
  const int side = f.px + 2 * LIZARD_QUIET * f.pxm;
  lizard_free(&f);
  return side;
}

FN(jstring, txStats)(JNIEnv* e, jclass, jlong h) {
  std::string s;
  {
    std::lock_guard<std::mutex> l(tx(h)->mu);
    s = tx(h)->s->stats();
  }
  return jstr(e, s);
}

// ai: After presentStop on every presenter of this sender.
FN(void, txDestroy)(JNIEnv*, jclass, jlong h) {
  Tx* t = tx(h);
  if (!t) return;
  t->s.reset();
  unmapFile(t->map, t->mapLen);
  delete t;   // ai: its packed file with it
}

// ai: a heavyweight canvas's native window (X11's drawable, Windows' HWND), JAWT locked only to read it; false, with
// ai: why in txError(), where it has none yet
#if !defined(__APPLE__)
static bool canvasTarget(JNIEnv* e, jobject canvas, lizard::PresentTarget& target) {
  JAWT awt;
  awt.version = JAWT_VERSION_9;
#if defined(_WIN32)
  // ai: Windows: JAWT_GetAWT from jawt.dll, which the app loads before this library (Native.kt): no import library is
  // ai: needed to link, so the DLL cross-builds from Linux with MinGW (2026-10-04)
  using GetAWT = jboolean(JNICALL*)(JNIEnv*, JAWT*);
  HMODULE jm = GetModuleHandleW(L"jawt.dll");
  const auto getAwt = jm ? reinterpret_cast<GetAWT>(reinterpret_cast<void*>(GetProcAddress(jm, "JAWT_GetAWT"))) : nullptr;
  if (!getAwt || getAwt(e, &awt) == JNI_FALSE) { setError("JAWT is not available"); return false; }
#else
  if (JAWT_GetAWT(e, &awt) == JNI_FALSE) { setError("JAWT is not available"); return false; }
#endif
  JAWT_DrawingSurface* ds = awt.GetDrawingSurface(e, canvas);
  if (!ds) { setError("the canvas has no drawing surface"); return false; }
  const jint lock = ds->Lock(ds);
  if (lock & JAWT_LOCK_ERROR) { awt.FreeDrawingSurface(ds); setError("the canvas's drawing surface could not be locked"); return false; }
  JAWT_DrawingSurfaceInfo* dsi = ds->GetDrawingSurfaceInfo(ds);
  if (dsi) {
#if defined(_WIN32)
    target.hwnd = static_cast<JAWT_Win32DrawingSurfaceInfo*>(dsi->platformInfo)->hwnd;
#else
    target.x11Window = static_cast<unsigned long>(static_cast<JAWT_X11DrawingSurfaceInfo*>(dsi->platformInfo)->drawable);
#endif
    ds->FreeDrawingSurfaceInfo(dsi);
  }
  ds->Unlock(ds);
  awt.FreeDrawingSurface(ds);
  if (!target.x11Window && !target.hwnd) { setError("the canvas has no native window yet"); return false; }
  return true;
}
#endif

// ai: The presenter on a canvas (a heavyweight java.awt.Component, displayable: its native window made), the sender's
// ai: frames on it: fps pictures a second asked, size the code's share of the room (0.25 to 1), edge the light kept
// ai: at each edge (presenter.h PresentOptions), the frame stretched, the device the sender's (txPrepare). JAWT
// ai: is held only to read the window's handle. 0, with why in txError(), where it cannot start. presentStop before the
// ai: canvas goes or the sender is destroyed.
// ai: place: macOS's layer over the canvas (x, y, w, h in points from the top left of the window's content, the
// ai: backing scale; presentPlace when it moves), ignored elsewhere.
// ai: vsync: the monitor held at a refresh fps divides while presenting (presenter.h setVsync; presentVsync after).
FN(jlong, presentStart)(JNIEnv* e, jclass, jobject canvas, jlong h, jint fps, jfloat size, jfloat edge, jboolean vsync,
                        jfloatArray place) {
  if (!h) { setError("no sender"); return 0; }
  auto out = std::make_unique<Pres>();
  lizard::PresentTarget target;
#if defined(__APPLE__)
  std::string why;
  out->layer = lizard::mac::attachLayer(e, canvas, placeOf(e, place), &why);
  if (!out->layer) { setError(why); return 0; }
  target.metalLayer = out->layer;
#else
  (void)place;
  if (!canvasTarget(e, canvas, target)) return 0;
#endif
  lizard::PresentOptions o;
  o.fps = fps;
  o.size = size;
  o.edge = edge;
  o.vsync = vsync == JNI_TRUE;
  // ai: LIZ_PRESENT_CSV=<path>: a line a present, for reading a run's cadence around a resize;
  // ai: the path in UTF-8, as the presenter opens it (Windows: read wide, since getenv gives the ANSI code page)
#if defined(_WIN32)
  if (const wchar_t* c = _wgetenv(L"LIZ_PRESENT_CSV")) {
    const std::vector<jchar> u(c, c + std::wcslen(c));
    o.csv = lizard::jni::utf8(u.data(), u.size());
  }
#else
  if (const char* c = std::getenv("LIZ_PRESENT_CSV")) o.csv = c;
#endif
  o.log = [](const std::string& m) { std::fprintf(stderr, "lizard: %s\n", m.c_str()); };
  std::string err;
  try {
    out->p = lizard::Presenter::start(target, tx(h)->s.get(), &tx(h)->mu, o, &err);
    if (!out->p) { setError(err); return 0; }
    return reinterpret_cast<jlong>(out.release());
  } catch (const std::exception& x) {
    setError(std::string("the presenter could not start: ") + x.what());
  } catch (...) {
    setError("the presenter could not start");
  }
  return 0;
}

// ai: macOS: the layer moved to where the canvas is now (presentStart's place); nothing elsewhere, where the canvas's
// ai: own window carries the swapchain
FN(void, presentPlace)(JNIEnv* e, jclass, jlong p, jfloatArray place) {
#if defined(__APPLE__)
  if (p) lizard::mac::placeLayer(reinterpret_cast<Pres*>(p)->layer, placeOf(e, place));
#else
  (void)e; (void)p; (void)place;
#endif
}

FN(void, presentFps)(JNIEnv*, jclass, jlong p, jint fps) { if (p) pr(p)->setFps(fps); }
FN(void, presentVsync)(JNIEnv*, jclass, jlong p, jboolean on) { if (p) pr(p)->setVsync(on == JNI_TRUE); }
// ai: Scaling (2026-11-17): 0 Bilinear, 1 Lanczos, 2 None (presenter.h Scaling, Unscaled)
FN(void, presentScaling)(JNIEnv*, jclass, jlong p, jint how) {
  if (p && how >= 0 && how <= 2) pr(p)->setScaling(static_cast<lizard::Scaling>(how));
}
FN(void, presentSize)(JNIEnv*, jclass, jlong p, jfloat size, jfloat edge) { if (p) pr(p)->setSize(size, edge); }
// ai: presenter.h stats(): the last second's window as JSON
FN(jstring, presentStats)(JNIEnv* e, jclass, jlong p) { return jstr(e, p ? pr(p)->stats() : std::string()); }
FN(void, presentStop)(JNIEnv*, jclass, jlong p) { delete reinterpret_cast<Pres*>(p); }
// ai: presenter.h snapshot(): the picture on screen as RGBA bytes, its width and height into wh; null where there is none
FN(jbyteArray, presentSnapshot)(JNIEnv* e, jclass, jlong p, jintArray wh) {
  if (!p || !wh || e->GetArrayLength(wh) < 2) return nullptr;
  std::vector<unsigned char> px;
  int w = 0, h = 0;
  if (!pr(p)->snapshot(&px, &w, &h)) return nullptr;
  jbyteArray out = e->NewByteArray(static_cast<jsize>(px.size()));
  if (!out) return nullptr;
  e->SetByteArrayRegion(out, 0, static_cast<jsize>(px.size()), reinterpret_cast<const jbyte*>(px.data()));
  const jint d[2] = {w, h};
  e->SetIntArrayRegion(wh, 0, 2, d);
  return out;
}

// ai: The desktop's file chooser (2026-10-23, portal.cpp). windowOf: the window manager's window around the canvas (the
// ai: ancestor with WM_STATE; Windows: the canvas's root window), for the dialog's parent; 0 where there is none
// ai: (macOS, no window yet). On the UI thread.
FN(jlong, windowOf)(JNIEnv* e, jclass, jobject canvas) {
#if defined(__linux__)
  lizard::PresentTarget target;
  if (!canvasTarget(e, canvas, target)) return 0;
  return static_cast<jlong>(lizard::x11TopLevel(target.x11Window));
#elif defined(_WIN32)
  lizard::PresentTarget target;
  if (!canvasTarget(e, canvas, target)) return 0;
  return static_cast<jlong>(reinterpret_cast<uintptr_t>(GetAncestor(static_cast<HWND>(target.hwnd), GA_ROOT)));
#else
  (void)e; (void)canvas;
  return 0;
#endif
}
// ai: portalPick: the portal's OpenFile, parent the window windowOf gave (0 none), files or folders, several where
// ai: multiple; blocks until the dialog closes, so never on the UI thread. The file:// URIs chosen (none: cancelled), or
// ai: null with why in txError() where the portal could not be asked.
FN(jobjectArray, portalPick)(JNIEnv* e, jclass, jlong window, jstring title, jboolean directory, jboolean multiple) {
  char parent[40] = "";
#if defined(_WIN32)
  if (window) std::snprintf(parent, sizeof parent, "win32:%llx", static_cast<unsigned long long>(window));
#else
  if (window) std::snprintf(parent, sizeof parent, "x11:%lx", static_cast<unsigned long>(window));
#endif
  const lizard::PortalPick r = lizard::portalOpen(parent, str(e, title), directory == JNI_TRUE, multiple == JNI_TRUE);
  if (!r.answered) { setError(r.error); return nullptr; }
  jobjectArray out = e->NewObjectArray(static_cast<jsize>(r.uris.size()), e->FindClass("java/lang/String"), nullptr);
  for (size_t i = 0; i < r.uris.size(); i++) {
    jstring u = jstr(e, r.uris[i]);
    e->SetObjectArrayElement(out, static_cast<jsize>(i), u);
    e->DeleteLocalRef(u);
  }
  return out;
}
// ai: the window manager's states for the window windowOf gave, as other apps ask for them (presenter.cpp x11WmState:
// ai: full screen, 2026-10-23; maximized, 2026-11-13; added maximized first, removed full screen first); Windows' full screen alone
// ai: (win32Fullscreen, 2026-10-24; `maximized` not asked there); false where they could not be asked (macOS), for
// ai: Compose's placement instead
FN(jboolean, windowState)(JNIEnv*, jclass, jlong window, jboolean add, jboolean full, jboolean maximized) {
#if defined(_WIN32)
  (void)maximized;
  return window && (full != JNI_TRUE || lizard::win32Fullscreen(reinterpret_cast<void*>(static_cast<uintptr_t>(window)), add == JNI_TRUE)) ? JNI_TRUE : JNI_FALSE;
#else
  return window && lizard::x11WmState(static_cast<unsigned long>(window), add == JNI_TRUE, full == JNI_TRUE, maximized == JNI_TRUE) ? JNI_TRUE : JNI_FALSE;
#endif
}
// ai: the states the manager has it in: 1 full screen, 2 maximized (presenter.h WM_FULL, WM_MAXIMIZED; Windows' full
// ai: screen alone)
FN(jint, windowStateOf)(JNIEnv*, jclass, jlong window) {
  if (!window) return 0;
#if defined(_WIN32)
  return lizard::win32IsFullscreen(reinterpret_cast<void*>(static_cast<uintptr_t>(window))) ? lizard::WM_FULL : 0;
#else
  return lizard::x11WmStateOf(static_cast<unsigned long>(window));
#endif
}
// ai: a heavyweight component's native window given its own background, 0xRRGGBB (presenter.h x11Background,
// ai: 2026-11-02); false where it has no window yet or off X11 (Windows and macOS show no such fill)
// ai: presenter.h x11KeepOnResize: a heavyweight's contents kept on a resize, only the uncovered area filled (X11)
FN(jboolean, windowKeep)(JNIEnv* e, jclass, jobject component) {
#if defined(__linux__)
  lizard::PresentTarget target;
  if (!canvasTarget(e, component, target)) return JNI_FALSE;
  return lizard::x11KeepOnResize(target.x11Window) ? JNI_TRUE : JNI_FALSE;
#else
  (void)e; (void)component;
  return JNI_FALSE;
#endif
}
FN(jboolean, windowBackground)(JNIEnv* e, jclass, jobject component, jint rgb) {
#if defined(__linux__)
  lizard::PresentTarget target;
  if (!canvasTarget(e, component, target)) return JNI_FALSE;
  return lizard::x11Background(target.x11Window, static_cast<unsigned>(rgb)) ? JNI_TRUE : JNI_FALSE;
#else
  (void)e; (void)component; (void)rgb;
  return JNI_FALSE;
#endif
}
