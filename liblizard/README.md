# liblizard

The LIZARD code as a library: a luminance-only animated barcode that carries a file from a screen to a camera. A
frame is a grey picture whose FFT coefficients carry blocks of 472 bytes (a 12-byte id naming the file's object, its TOI, then the source block and the symbol; 460 bytes of
payload; under a CRC-64),
each LDPC-coded at a rate that follows the frequency (6/7 inside, then 3/4 and 2/3, 1/2 outside), inside a border
that says what is inside; a file goes as a fountain-coded transfer verified by its BLAKE3 root.

One C API (`include/lizard.h`), three bindings over it:

| | what | where |
|---|---|---|
| C | the shared library: `liblizard.so` (Linux, Android), `lizard.dll` (Windows: cross-built from Linux, not yet run) | `include/`, `api/` |
| WebAssembly | one ES module and its `.wasm` in two builds (WebAssembly SIMD with wasm exceptions; WebAssembly 1.0 for engines without them), no threads, no GPU (the web app's own threaded module beside it: Build) | `bindings/wasm/` |
| Kotlin | a JVM library (desktops; its natives Linux x86-64 only), and an AAR (Android, arm64, the GPU files in it) | `bindings/kotlin/` |

macOS has no preset.

The Kotlin binding's sources are also compiled into the desktop app, whose own JNI library carries the receive
session's natives (`api/jni_session.cpp`, registered at its load), so `dev.lizard.Session` is one JNI surface for every
app.

Beside them, `kotlin/` holds plain-JVM code the apps use, compiled into both the Android app and the desktop app with
their shared UI (`../lizard-ui`): `Lib.kt` (`dev.lizard.lib`), the C's format numbers (`Ladder`) and the senders'
bundle and its reader (`Bundle`, `tarEach`, `untar`: `api/tar.cpp`), how several files or a folder become one transfer
(a tar, `research/SPEC.md` 9.6) and how a receiver unpacks one, through the natives each app's library registers
(`api/jni_lib.cpp`); and `Readout.kt`, the receive screen's words and figures.

## Layers

1. **Format arithmetic.** A format is its size (1 to 72, the version its word states: 16 to 1,152 sub-channels, 16 x
   the size; a symbol of it carries `liz_blocks_for` blocks, the default senders' layout's count, and `liz_tiers_for`
   gives that layout by code rate: each rate's blocks and the slots a block of it takes; `liz_tiers_share` the same at
   a sender's own shares, thousandths a rate, each rounded to whole blocks, the 6/7 or the largest filling the rest,
   a rate at 0 given blocks only where no fill exists without them; `liz_tiers_default` the default senders' shares), a ring (the border: 64, 128 or 256 cells, the 128 by default), the
   pictures a second the sender paints (1 to 240, which every frame's word states with its slowest block place's
   Refresh delay, 1 to 30), and one code or two side by side.
   `liz_geometry_of` gives what it paints; `liz_room_for` and `liz_pick` the room a symbol needs on a display and the
   most blocks that fit a room.
2. **The per-frame codec**, on the CPU (NEON on arm64; on x86-64 the x86-64-v2 level, with AVX2 forms chosen at run
   time; WebAssembly SIMD in the wasm build, scalar elsewhere and in the wasm MVP build).
   `liz_encoder_paint`: a frame's blocks to its picture, grey or four bytes a pixel, the frame's count for the pilots.
   `liz_decode`: a captured image, or one region of it (`liz_layout_rects`: the centre square, or the two halves of a
   2:1 region), to its verified blocks, at the layout its own word states; nothing carries from frame to frame.
3. **The transfer.** `liz_tx`: a file (or the test stream) to each frame's blocks. `liz_rx`: a frame's verified blocks
   in, the file out once every source block is decoded and the file's BLAKE3 root checked (a file that fails is
   refused whole and received again), in memory or under a directory. Refresh, for a sender that paints frames of its
   own: `liz_refresh_places` lays the four rates' delays on a format's block places, and `liz_refresh_held` says which
   blocks of a frame repeat the frame before's (the rule `liz_sender` follows).
4. **The engines** (native builds): `liz_receiver` decodes camera frames on its own threads (the GPU decoder through
   Vulkan in batches, or Metal on Apple's systems, else the C on a pool) into a transfer; `liz_sender` paints frames
   ahead on its own threads (the GPU's encoder, else the C). The GPU paths read their kernels and nets from an assets
   directory (`share/lizard` as installed: SPIR-V for Vulkan, the Metal Shading Language for Metal); with none, or no
   GPU device that runs them, the CPU does the work. Vulkan is loaded at run time; Metal is the system's.
5. **The receive session** (desktop systems and Android; `core/rx/session.h`, the cameras in `core/cam/`):
   `liz_session` drives a camera of the system's (UVC through V4L2, Media Foundation or AVFoundation; GenICam cameras,
   USB3 Vision and GigE Vision, through Aravis 0.8 loaded at run time on the desktop systems, `LIZ_ARAVIS`, else the
   library's own folder, then the system's; Android's back cameras through Camera2's NDK, the camera's own buffer
   sampled in place by the GPU decoder; a phone streaming to the machine, over a tether or as an Android Open Accessory
   through libusb-1.0 loaded at run time, `LIZ_LIBUSB`, else the library's own folder, then the system's; a `.lizard`
   replay played as a camera; an image or a video file played as a camera, `file:<path>`, each of its frames decoded
   (never cropped: whole at 1:1, at 2:1 cut in half along its long side), or a list of them played in order as one stream, `file:` and the paths one a line (a folder its files in their
   paths' order),
   through FFmpeg's decoding libraries loaded at run time, `LIZ_FFMPEG`, else the library's own folder, then the
   system's, built by `ffmpeg/build.sh`; the simulated camera of `LIZ_CAMERA_SIM`) into a receiver, and does
   around it what every receiving app does: the phase a screen shows, the camera's settings kept per camera, a verified
   file taken out of the store into the data folder's `kept/` for the app to place (`liz_kept`, `liz_kept_placed`), the
   camera stopped once a file is in, one session a data folder, Save replays, the stats and the preview; on a camera
   that can delay a capture (Android's, a GenICam camera on its software trigger) the phase lock (`core/rx/phase_lock`,
   fed from the camera's capture results), on unless `liz_session_phase_lock` turns it off: on, such a camera runs at
   most 60 captures a second; off, at any rate it lists. The LDPC's learned stop on unless
   `liz_session_smart_decoding` turns it off (the classical decode: the GPU's every block to its cap, the C's stall
   rule), a receiver in hand made again at the new setting. Where no lock steers the camera the GPU decoder fills its
   batches (a launch waits for a full batch, half a second at most) rather than launching each frame as it comes.
   Android's hooks: the app's preview surface as the camera's second stream (`liz_session_preview_window`), the PC
   link's decoder "pc" and, process-wide with no session, its link (`liz_link`, `liz_link_pack`, `liz_link_state`) and
   a USB accessory (`liz_usb_accessory`), refused elsewhere. A take that fails leaves the file in the store, which
   keeps it, and is tried again at each start, a camera's close and a session's start and end. Its calls return at
   once (the work runs in order on the session's own thread; the outcome is in its stats), the preview surface's
   hand-over aside, which waits for the camera. Elsewhere (wasm) layer 5 says `LIZ_E_UNSUPPORTED`. The threads that
   keep frames on time (a camera's capture, the decoder's, the sender's) raise their own scheduling priority as far as
   a user's process may (`core/sys/priority.h`; `LIZ_PRIORITY=normal` leaves it).

Errors are codes (`LIZ_E_*`) with `liz_last_error()` and `liz_last_error_code()` for the calling thread; the bindings
throw (`LizardException` and the JVM's own, `LizardError` in JS). A handle is used from one thread at a time.

The format is never frozen: a sender and a receiver need the same release (`liz_version`).

## Build

From `liblizard/`, with CMake 3.22 or later:

```
cmake --preset linux && cmake --build --preset linux && ctest --preset linux     # the host (Linux); share/lizard on install
cmake --preset linux-asan ...                                                    # the codec, transfer and API under ASan and UBSan (no engines)
cmake --preset jvm && cmake --build --preset jvm                                 # with the Kotlin binding's JNI (JAVA_HOME a JDK)
source <emsdk>/emsdk_env.sh && cmake --preset wasm && cmake --build --preset wasm   # bindings/wasm/dist/lizard.*
cmake --preset wasm-mvp && cmake --build --preset wasm-mvp                       # bindings/wasm/dist/lizard-mvp.*, WebAssembly 1.0
./build.sh && ./build.sh mvp                                                     # the same two builds, as the repository's tree uses them
cmake --preset windows && cmake --build --preset windows                         # lizard.dll, cross-built with MinGW-w64 (posix threads)
cmake --preset android-arm64 && cmake --build --preset android-arm64             # the NDK at ANDROID_NDK_HOME, else $ANDROID_HOME/ndk/27.1.12297006, else ~/Android/Sdk/ndk/27.1.12297006
```

Two inputs of the linux preset come from other builds and are looked for when it is configured (configure again after
making them; the configure says what it left out): ctest's `pick_table`, which holds the picker to the web sender's,
needs Node and the wasm module (`./build.sh`, with emsdk: it writes `bindings/wasm/dist/lizard.mjs` and `build/ob.mjs`,
the path the repository's tools import it by, which re-exports it); the GPU files installed under
`share/lizard` are the generated tree `out/` (`../lizard-android/build.sh tools`, then `gen`).

Options: `LIZ_GPU` (the GPU engines, Vulkan's or on Apple's systems Metal's; off in wasm), `LIZ_JNI`, `LIZ_TESTS`, `LIZ_SAN`, `LIZ_WASM_MVP` (the wasm build as
WebAssembly 1.0, the `wasm-mvp` preset), `LIZ_WASM_DIST` (where the wasm build writes its module, `bindings/wasm/dist`
by default), `LIZ_VERIFY_POINTS` (a lab build: the border finder's point scans checked against the plain scan they
replaced, `./build.sh verify`), `LIZ_GPU_TREE` (the generated GPU
files) and `LIZ_GPU_VARIANTS` (the decoder variants installed: all six by default). The receiver decodes with the best variant the device runs of
those its assets hold; where they hold none it runs, `auto` decodes on the CPU (the log says why) and `gpu` fails. On a
software Vulkan device (Vulkan's CPU type: lavapipe, SwiftShader) `auto` decodes on the CPU too, its stats' `gpuWhy`
naming the device, and `gpu` still runs there.
Of the variants a device runs, the receiver keeps only those that read known frames right on it: at its first start on
a device and driver, frames painted by the codec with blocks of known bytes are decoded in each variant, each LDPC
form and the int8 classifier, and a form that misses or corrupts a block, hangs or loses the device is left out (the
next form, the next variant, the CPU where none passes). The outcomes are kept in the cache folder
(`gpu-forms.json`), so later starts run nothing; without a cache folder the trial runs at every start. Every wait on
the device is bounded: a submit not done in 4 s is a hang, and one mid-stream drops the forms in use and makes the
device and the decoder again.
Build trees go in `build-native/<preset>`.

The bindings:

```
cd bindings/wasm && npm test                                    # after the wasm preset; LIZ_NATIVE_DUMP=<dir> to hold its paint to native's
cd bindings/wasm && npm run test:mvp                            # the same on the MVP build, after the wasm-mvp preset
cd bindings/kotlin && ./gradlew :lizard:test                    # after the jvm preset
cd bindings/kotlin && ./gradlew :lizard-android:assembleRelease # the AAR
```

Beside the codec's module the default `./build.sh` makes the web receiver's file reader, `dist/lizard-media.mjs` and its
`.wasm` (`lizard_media`, `LIZ_WASM_MEDIA`: the file camera's reader, `core/cam/media_source.cpp`, over FFmpeg built for
WebAssembly by `ffmpeg/build.sh wasm`), and the web app's threaded module, `dist/lizard-mt.mjs` and its `.wasm`
(`LIZ_WASM_THREADS`; `./build.sh mt` alone): every object built `-pthread` (threads as Web Workers over one
SharedArrayBuffer heap, so a page that loads it is cross-origin isolated; one worker made at load, WasmFS's OPFS thread,
and every other as the C starts a thread), WasmFS with its OPFS backend, and beside the
codec's exports the web receiver's engine (`bindings/wasm/engine.cpp`: `core/cpu/pool.h`'s decode threads into
`core/rx/xfer_rx.h`'s transfer, its store on OPFS) and the web sender's transfer over a picked file read where it lies
(`bindings/wasm/send.cpp`: `liz_tx_new_read`, the pack and the spill on OPFS). Both are the web app's, not part of the
package below. Every build of the codec's module also carries the GPU sender's tables for its codec
(`bindings/wasm/tables.cpp` over `core/tx/send_tables.cpp`, the native painter's), which the web's WebGPU encoder
paints from.

The wasm package holds two builds of one module. `dist/lizard.mjs` runs the codec's vector paths on WebAssembly SIMD
and throws C++ exceptions as wasm's own (wasm exception handling); `dist/lizard-mvp.mjs` is WebAssembly 1.0 with no
extension (the codec's scalar paths, exceptions through JS; emscripten's libc has its sign extension, bulk memory and
saturating float-to-int lowered by binaryen, and the module is validated against the MVP feature set), for an engine
without either. `init()` loads the SIMD build where the engine validates both SIMD and wasm exceptions (`hasSimd()`
answers for SIMD alone) and the MVP build otherwise; `init(options, { build: "simd" | "mvp" })` names one. Both
decode the same blocks from the same frames; the MVP build, on the codec's scalar paths, is several times slower. Both builds also
carry the codec's own exports, RaptorQ's and the zstd shim, which the repository's pages and tools reach through
`sim/`; those are no interface of the package. The repository's web pages load the SIMD build alone, so they need both WebAssembly SIMD and wasm
exceptions: of the browsers with SIMD, that leaves out Chrome 91 to 94 and Firefox 89 to 99.

`npm test`'s comparison with the web sender's picker also needs `build/ob.mjs` (`./build.sh`, the default build's
re-export); without it that test is skipped, saying why. The AAR needs the Android SDK (`ANDROID_HOME`, or `sdk.dir` in `bindings/kotlin/local.properties`)
with the NDK 27.1.12297006 and CMake 3.22.1 in it, and the generated tree `out/`; `-PlizardVariants=f32-sg,...` packs
some of the decoder variants, chosen among as an install's are.

## Tests

- `api/tests/roundtrip.c` (ctest): every format's encoder, the picker against the web sender's (`api/tests/pick_ref.mjs`),
  the test stream in every ring, a file through two codes into memory and through one into a directory, and a receive
  session with no camera (its stats, `kept/`, the unfinished list, its data folder's lock).
  `lizard_roundtrip --dump <dir>` writes reference frames for the wasm test.
- `api/tests/engine.c` (by hand, on a machine with the GPU files): `lizard_engine send <assets> <gpu|cpu|auto>
  [device]` paints a file with the sender (through the GPU's frame ring, so the assets, whichever painter) and reads
  every frame back into memory. `<assets>` is `out/` or an install's `share/lizard`.
- `api/tools/stream.cpp`, `lizard_stream`: stream files, a sender's frames painted ahead into a `.lizard` whose ZIP
  comment is "LIZARD stream 1" (`core/rx/lizfile.h`), for a player that shows them in turn at their fps instead of
  painting. `lizard_stream export FILE OUT.lizard [--blocks N] [--ring 0|1|2] [--fps F] [--codes 1|2] [--frames N |
  --cycles L] [--painter auto|gpu|cpu] [--seed S] [--assets DIR] [--level L]` (`liz_sender_export`; by default LIZARD-128 with 480
  sub-channels at 15 frames a second, 2.5 cycles of the file's blocks, the count odd); at two codes a picture is kept as its two squares, as
  a 2:1 replay keeps a capture's halves. `lizard_stream check OUT.lizard [--threads N]`: every frame through the C into
  a transfer, whether all the frames, the even ones alone and the odd ones alone each make the file whole. Any
  receiver's Upload reads a stream as it reads a replay. `--level L` zstd's level on the CPU; where the
  GPU paints, the GPU packs (meta.json "zstd": "gpu"). `lizard_stream play OUT.lizard [--frames N] [--threads N] [--assets DIR]`:
  the stream played (`liz_sender_play`) and every frame taken held to the file's own picture. The C API:
  `liz_sender_play(path)` (a sender of a stream's frames; `liz_sender_configure` takes its format, `format` may be
  NULL), `liz_sender_stream` (its meta.json), `liz_lizard_kind(path)` (`LIZ_LIZARD_REPLAY` or `LIZ_LIZARD_STREAM`),
  `liz_sender_export(s, path, frames, level, progress, user)` (frames 0: 2.5 cycles).
- `bindings/wasm/test/`, `bindings/kotlin/lizard/src/test/`: the same round trips through each binding (the Kotlin one's
  `Session` too). The session with cameras is checked by `lizard-desktop`'s `cam_check` and `lizard_receive`.
