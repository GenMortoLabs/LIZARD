# ai: liblizard, the native library (2026-10-03; include/lizard.h, api/, the engine in core/ beside it): one shared
# ai: library exporting the C API alone (LIZ_API), every engine object hidden in it. Presets in CMakePresets.json:
# ai: cmake --preset linux && cmake --build --preset linux && ctest --preset linux.
cmake_minimum_required(VERSION 3.22)
project(liblizard VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(LIZ_TESTS "the C API's tests" ON)
# ai: the Kotlin binding's JNI (api/jni.cpp) in the library: always on Android, else asked for (the "jvm" preset; the
# ai: JDK's headers from JAVA_HOME)
if(ANDROID)
  option(LIZ_JNI "the Kotlin binding's JNI in the library" ON)
else()
  option(LIZ_JNI "the Kotlin binding's JNI in the library" OFF)
endif()
# ai: LIZ_SAN=address,undefined (or thread): the library, the engine and the tests under that sanitizer
if(LIZ_SAN)
  add_compile_options(-fsanitize=${LIZ_SAN} -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=${LIZ_SAN})
endif()

# ai: The wasm build, the codec's one WebAssembly module (2026-10-25; liblizard/build.sh drives it, or the "wasm" preset): no
# ai: threads and no GPU (the core leaves them out under emscripten), the codec's vector paths on WebAssembly SIMD, C++
# ai: exceptions as wasm's own (XferTx throws; every entry point catches), one ES module with its .wasm in LIZ_WASM_DIST.
# ai: It exports the C API and, beside it, the codec's own interface (src/wasm.c: the tree's pages, the native generator
# ai: and the lab through sim/ob.mjs; no stable interface), with RaptorQ (src/rq.c) and zstd's shim inside.
# ai: LIZ_WASM_MVP (liblizard/build.sh mvp, the "wasm-mvp" preset): the same module as WebAssembly 1.0 with no extension,
# ai: the library's fallback for an engine without SIMD (bindings/wasm loads it there): the codec's scalar paths (no
# ai: -msimd128, so src/simd.h defines no OB_SIMD), exceptions through JS, lizard-mvp.mjs and its .wasm. Emscripten's
# ai: libc carries sign extension, bulk memory and saturating float-to-int, which every browser it supports has:
# ai: binaryen lowers those three after the link, and the module is validated against the MVP feature set.
# ai: LIZ_SCALAR (the core's option, build.sh scalar) builds the codec's scalar twins in place of its vector paths, the
# ai: rest as the SIMD module, LIZ_VERIFY_POINTS (build.sh verify) the border finder's point scans beside the plain scan they
# ai: replaced (src/acquire.c OB_VERIFY_POINTS): lab builds for scripts/exp/simd_check.mjs and points_check.mjs.
# ai: LIZ_WASM_THREADS (liblizard/build.sh's default build, a tree of its own beside the plain module's; 2026-11-25): the
# ai: web's threaded module, lizard-mt.mjs and its .wasm: every object built -pthread (Emscripten's pthreads, Web Workers
# ai: over one SharedArrayBuffer heap, so a page that loads it is cross-origin isolated), WasmFS with its OPFS backend,
# ai: and beside the plain module's exports the web receiver's engine (bindings/wasm/engine.cpp: core/cpu/pool.h's
# ai: decoders and core/rx/xfer_rx.h's transfer on threads, the store on OPFS) and the transfer's sending end making
# ai: its source blocks on threads (core/tx/xfer_tx.cpp). SIMD and wasm exceptions as the plain module's.
option(LIZ_WASM_MVP "the wasm build as WebAssembly 1.0 (MVP): no SIMD, JS exceptions" OFF)
option(LIZ_WASM_THREADS "the web's threaded wasm module (lizard-mt.mjs): pthreads, WasmFS on OPFS, the receiver's engine" OFF)
option(LIZ_VERIFY_POINTS "the border finder's point scans checked against the plain scan (a lab build)" OFF)
set(LIZ_WASM_DIST ${CMAKE_CURRENT_SOURCE_DIR}/bindings/wasm/dist CACHE PATH "where the wasm build writes its module")
if(EMSCRIPTEN)
  if(LIZ_WASM_MVP)
    add_compile_options(-fexceptions -mcpu=mvp)
    add_link_options(-fexceptions)
  else()
    add_compile_options(-fwasm-exceptions)
    add_link_options(-fwasm-exceptions)
    # ai: LIZ_SCALAR: no -msimd128, so src/simd.h defines no OB_SIMD and the scalar twins are built (OB_SCALAR leaves
    # ai: only the NEON paths out)
    if(NOT LIZ_SCALAR)
      add_compile_options(-msimd128)
    endif()
  endif()
  if(LIZ_WASM_THREADS)
    add_compile_options(-pthread)
    add_link_options(-pthread)
  endif()
endif()

# ai: the engine built for a shared library and hidden in it (a static wasm module has no use for position independence)
if(NOT EMSCRIPTEN)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
# ai: the engine: core/ beside this file
# ai: the tree's root named "." in what the compiler writes (debug info, __FILE__): no builder's home folder in a
# ai: built library (as lizard-desktop/native)
get_filename_component(LIZ_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
add_compile_options("-ffile-prefix-map=${LIZ_ROOT}=.")
add_subdirectory(core EXCLUDE_FROM_ALL)

set(LIZ_API_SOURCES api/api.cpp api/format.cpp api/codec.cpp api/xfer.cpp api/tar.cpp)
if(EMSCRIPTEN)
  # ai: beside the codec's exports the web sender's GPU encoder's tables, the native painter's own (bindings/wasm/tables.cpp
  # ai: over core/tx/send_tables.cpp)
  add_executable(lizard ${LIZ_API_SOURCES} src/wasm.c bindings/wasm/tables.cpp core/tx/send_tables.cpp)
  target_include_directories(lizard PRIVATE src core/tx)
  # ai: the C API, then the codec's own exports (src/wasm.c and what it reaches; an in-tree interface, no stability
  # ai: promise), zstd's shim by name (the default client's pack, sim/pack.mjs: nothing in the library calls it, so its
  # ai: object is linked only for these), RaptorQ (src/rq.h: the transfer's fountain for sim/fountain.mjs), then the allocator
  set(LIZ_WASM_EXPORTS _liz_version _liz_last_error _liz_last_error_code _liz_simd _liz_ring_cells _liz_ring_modules _liz_geometry_of _liz_room_for
      _liz_radius_for _liz_camera_for _liz_pick _liz_blocks_for _liz_tiers_for _liz_tiers_share _liz_tiers_default _liz_block_place_of _liz_encoder_new _liz_encoder_free _liz_encoder_geometry _liz_encoder_paint _liz_decoder_new
      _liz_decoder_free _liz_decoder_max_blocks _liz_decode _liz_layout_rects _liz_tx_new
      _liz_tx_new_sized _liz_tx_new_read _liz_tx_seed _liz_tx_sender _liz_refresh_places _liz_refresh_held _liz_tx_new_test _liz_tx_free _liz_tx_next _liz_tx_info_get _liz_rx_new _liz_rx_free _liz_rx_frame
      _liz_rx_progress _liz_rx_source_blocks _liz_rx_meta _liz_rx_data _liz_rx_clear
      _lizard_setup _lizard_setup_tiers _lizard_any_setup _lizard_any_rx _lizard_any_max_blocks _lizard_any_which
      _lizard_any_n _lizard_any_blocks _lizard_any_fmt _lizard_any_builds _lizard_bitmap_get _lizard_subch
      _lizard_blocks _lizard_blocks_max _lizard_layout_set _lizard_clock_set _lizard_side _lizard_cell _lizard_quiet _lizard_fmt_rx_ptr _lizard_parity_set
      _lizard_pilot_get _lizard_any_pilot_get _lizard_align_get _lizard_tx _lizard_tx_rgba _lizard_rs_geom _lizard_rx _lizard_dbg
      _lizard_dbg_sym _lizard_dbg_coef _lizard_blk_its _lizard_blk_est _ob_heap_top
      _ob_last _ob_prof _ob_prof_reset _ob_luma_strip _ob_test_sample _ob_test_marks
      _ob_test_mesh_tables_out _ob_test_fmt_plan _ob_test_fmt_cells _ob_test_thin_plan _ob_test_thin_score_out
      _ob_test_finder_out _lizard_rx_acquire _lizard_rx_acquire_quad _lizard_rx_finish _lizard_shape _lizard_pos_ptr
      _lizard_tables_out _lizard_rx_ldpc _lizard_block_runs _lizard_ldpc_tables _lizard_tiers_for _lizard_set_axis
      _lizard_anchors_found _lizard_anchor_geom_get _lizard_fmt_check_out _lizard_fmt_soft_out _lizard_grid_out _ob_test_crc_hash
      _ob_test_crc_gate_out _ob_dbg_hash _stream_fill_of _stream_matches_of _xfer_layout _xfer_id_of _xfer_kind_of _xfer_session_write_of _xfer_session_read _xfer_desc_parse
      _xfer_sb_ok _xfer_root_check _xfer_root
      _xfer_sb_cv _xfer_b3_hash _xfer_b3_sub _xfer_sb_log2_of _xfer_same_file_of
      _xfer_desc_write_of _xfer_name_cut_of _xfer_toi_of_wasm
      _liz_bundle_new _liz_bundle_free _liz_bundle_add _liz_bundle_make _liz_bundle_name _liz_bundle_entry_get
      _lizard_format_json _lizard_n_for _lizard_pxm_for _ob_fmt_layout
      _lizard_zstd_bound _lizard_zstd_compress _lizard_zstd_decompress _lizard_zstd_frame_content _lizard_zstd_frame_bytes
      _rq_symbols _rq_enc_new _rq_enc_symbol _rq_enc_free _rq_dec_new _rq_dec_add _rq_dec_recover _rq_dec_free
      _lizw_send_tables
      _malloc _free)
  if(LIZ_WASM_THREADS)
    # ai: the web receiver's engine (bindings/wasm/engine.cpp), its decoders and its transfer on threads; the web sender's
    # ai: transfer over a picked file read where it lies (bindings/wasm/send.cpp)
    target_sources(lizard PRIVATE bindings/wasm/engine.cpp bindings/wasm/send.cpp)
    target_link_libraries(lizard PRIVATE lizard_cpu lizard_xfer)
    list(APPEND LIZ_WASM_EXPORTS _lizw_opfs _lizw_rx_new _lizw_rx_free _lizw_rx_offer _lizw_rx_room _lizw_rx_luma _lizw_luma_of_rgba
         _lizw_rx_results _lizw_rx_res _lizw_rx_size _lizw_rx_ceiling _lizw_rx_lost _lizw_rx_tick _lizw_rx_progress _lizw_rx_data
         _lizw_rx_release _lizw_rx_forget _lizw_rx_clear _lizw_rx_pause _lizw_file_away _lizw_unpack
         _lizw_prepare _lizw_prep_slot _lizw_prep_state _lizw_prep_why _lizw_prep_tx _lizw_prep_sent _lizw_prep_name _lizw_prep_compression
         _lizw_prep_cancel _lizw_prep_free)
  endif()
  string(REPLACE ";" "," LIZ_WASM_EXPORTS "${LIZ_WASM_EXPORTS}")
  set_target_properties(lizard PROPERTIES SUFFIX ".mjs" RUNTIME_OUTPUT_DIRECTORY ${LIZ_WASM_DIST})
  target_link_options(lizard PRIVATE -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1
      -sINITIAL_MEMORY=8388608 -sEXPORTED_FUNCTIONS=${LIZ_WASM_EXPORTS}
      -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPU32,HEAP32,HEAPF32,HEAPF64,UTF8ToString,stringToUTF8,lengthBytesUTF8)
  if(LIZ_SCALAR)
    target_compile_definitions(lizard PRIVATE OB_SCALAR)
  endif()
  if(LIZ_WASM_THREADS)
    # ai: one worker made at the start, WasmFS's OPFS thread (the module's own thread waits on it as it mounts /opfs, before
    # ai: it returns to its event loop, where a worker made later would start); every other thread gets a worker as the C
    # ai: starts it (the receiver's decoders and its transfer's thread at its start, a decoder more as the pool grows and a
    # ai: solver as a transfer's solves need one; the sender's as it prepares a file), and a thread's worker, once it ends,
    # ai: waits for the next: the workers are what the page's threads have been at most. The heap growing to wasm32's
    # ai: 4 GiB, a thread's stack 1 MiB; the memory's own object exported, so a JS face refreshes its views after a growth on
    # ai: another thread, and the environment's (the page's LIZ_CORES, core/tx/xfer_tx.cpp countCores). $stringToUTF8OnStack: WasmFS's OPFS directory listing (_wasmfs_opfs_get_entries, emsdk 6.0.9)
    # ai: calls it without naming it among its dependencies, so a build with nothing else that names it had none, and
    # ai: every listing of an OPFS folder failed (EIO): the store's resume found no blocks in hand
    set_target_properties(lizard PROPERTIES OUTPUT_NAME lizard-mt)
    target_link_options(lizard PRIVATE -sWASMFS "-sDEFAULT_LIBRARY_FUNCS_TO_INCLUDE=$stringToUTF8OnStack" -sPTHREAD_POOL_SIZE=1 -sPTHREAD_POOL_SIZE_STRICT=0 -sMAXIMUM_MEMORY=4GB
        -sDEFAULT_PTHREAD_STACK_SIZE=1MB -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPU32,HEAP32,HEAPF32,HEAPF64,UTF8ToString,stringToUTF8,lengthBytesUTF8,wasmMemory,ENV)
  endif()
  if(LIZ_WASM_MVP)
    set_target_properties(lizard PROPERTIES OUTPUT_NAME lizard-mvp)
    find_program(LIZ_WASM_OPT wasm-opt HINTS "${EMSCRIPTEN_ROOT_PATH}/../bin" REQUIRED)
    set(LIZ_MVP_WASM ${LIZ_WASM_DIST}/lizard-mvp.wasm)
    add_custom_command(TARGET lizard POST_BUILD
      COMMAND ${LIZ_WASM_OPT} ${LIZ_MVP_WASM} --enable-bulk-memory --enable-sign-ext --enable-nontrapping-float-to-int
              --enable-mutable-globals --llvm-memory-copy-fill-lowering --signext-lowering --llvm-nontrapping-fptoint-lowering
              -o ${LIZ_MVP_WASM}
      COMMAND ${LIZ_WASM_OPT} -q --mvp-features ${LIZ_MVP_WASM} -o ${CMAKE_CURRENT_BINARY_DIR}/mvp-validated.wasm
      COMMENT "lizard-mvp.wasm: sign extension, bulk memory and saturating float-to-int lowered; validated as MVP"
      VERBATIM)
  endif()
else()
  add_library(lizard SHARED ${LIZ_API_SOURCES})
  if(LIZ_JNI)
    if(NOT ANDROID)
      find_package(JNI REQUIRED)
      target_include_directories(lizard PRIVATE ${JNI_INCLUDE_DIRS})
    endif()
    target_sources(lizard PRIVATE api/jni.cpp api/jni_session.cpp api/jni_text.cpp)
  endif()
endif()
target_include_directories(lizard PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_compile_definitions(lizard PRIVATE LIZ_BUILDING LIZ_VERSION_STRING="${PROJECT_VERSION}")
target_link_libraries(lizard PRIVATE lizard_codec lizard_xfer_core)
if(LIZ_VERIFY_POINTS)
  target_compile_definitions(lizard_codec PRIVATE OB_VERIFY_POINTS)
endif()
if(NOT EMSCRIPTEN)
  set_target_properties(lizard PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
endif()
# ai: The web's file camera (2026-11-07; LIZ_WASM_MEDIA, which build.sh's default build turns on): the apps' reader
# ai: (core/cam/media_source.cpp) with FFmpeg's static libraries linked in (ffmpeg/build.sh wasm, LIZ_FFMPEG_WASM), a
# ai: module of its own beside the codec's, lizard-media.mjs and its .wasm in LIZ_WASM_DIST: the page loads it only where
# ai: a file is played. Its file system takes a picked File mounted read-only (WORKERFS, in a worker).
option(LIZ_WASM_MEDIA "the web's file camera module (lizard-media.mjs), over ffmpeg/build.sh wasm" OFF)
if(EMSCRIPTEN AND LIZ_WASM_MEDIA)
  set(LIZ_FFMPEG_WASM ${CMAKE_CURRENT_SOURCE_DIR}/build/ffmpeg/wasm CACHE PATH "FFmpeg built for wasm (ffmpeg/build.sh wasm)")
  if(NOT EXISTS ${LIZ_FFMPEG_WASM}/lib/libavcodec.a)
    message(FATAL_ERROR "no FFmpeg for wasm in ${LIZ_FFMPEG_WASM}: run ffmpeg/build.sh wasm first")
  endif()
  add_executable(lizard_media bindings/wasm/media.cpp core/cam/media_source.cpp)
  target_include_directories(lizard_media SYSTEM PRIVATE ${LIZ_FFMPEG_WASM}/include)
  target_compile_definitions(lizard_media PRIVATE LIZ_HAVE_FFMPEG=1 LIZ_FFMPEG_STATIC=1)
  target_compile_options(lizard_media PRIVATE -Wall -Wextra)
  target_link_libraries(lizard_media PRIVATE ${LIZ_FFMPEG_WASM}/lib/libavformat.a ${LIZ_FFMPEG_WASM}/lib/libavcodec.a
      ${LIZ_FFMPEG_WASM}/lib/libavutil.a ${LIZ_FFMPEG_WASM}/lib/libz.a)
  set_target_properties(lizard_media PROPERTIES OUTPUT_NAME lizard-media SUFFIX ".mjs" RUNTIME_OUTPUT_DIRECTORY ${LIZ_WASM_DIST})
  target_link_options(lizard_media PRIVATE -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=worker,node -sALLOW_MEMORY_GROWTH=1
      -sFORCE_FILESYSTEM=1 -lworkerfs.js
      -sEXPORTED_FUNCTIONS=_lizm_open,_lizm_w,_lizm_h,_lizm_frames,_lizm_fps,_lizm_image,_lizm_next,_lizm_why,_lizm_close
      -sEXPORTED_RUNTIME_METHODS=FS,HEAPU8,ccall,UTF8ToString)
endif()
if(WIN32)
  set_target_properties(lizard PROPERTIES PREFIX "")   # ai: lizard.dll, as the Kotlin binding's loader names it
endif()
if(NOT MSVC)
  target_compile_options(lizard PRIVATE -Wall -Wextra -Wno-unused-parameter -ffp-contract=off)
endif()
# ai: exactly the C API exported: the engine's own symbols (BLAKE3, RaptorQ, the codec) and the standard library's
# ai: template instances kept out (libstdc++ marks its templates visible whatever the preset). On Windows only what
# ai: LIZ_API marks dllexport is exported.
if(CMAKE_SYSTEM_NAME MATCHES "Linux|Android")
  target_link_options(lizard PRIVATE -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/api/lizard.map)
  set_target_properties(lizard PROPERTIES LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/api/lizard.map)
elseif(APPLE)
  target_link_options(lizard PRIVATE -Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/api/lizard.exp)
elseif(MINGW)
  target_link_options(lizard PRIVATE -Wl,--exclude-libs,ALL)
endif()
# ai: layer 4, the engines (api/engine.cpp over core/rx/receiver.h and core/tx/sender.h): where the GPU targets are
# ai: built (LIZ_GPU, the core's option: on natively, off under emscripten); else stubs saying LIZ_E_UNSUPPORTED
if(LIZ_GPU AND NOT EMSCRIPTEN)
  target_sources(lizard PRIVATE api/engine.cpp)
  target_link_libraries(lizard PRIVATE lizard_rx lizard_tx)
else()
  target_sources(lizard PRIVATE api/engine_none.cpp)
endif()
# ai: layer 5, the receive session (api/session.cpp over core/rx/session.h and the cameras, core/cam): where the core
# ai: builds them (desktop systems with the GPU targets); else stubs saying LIZ_E_UNSUPPORTED (wasm, Android until its
# ai: camera is in the engine)
if(TARGET lizard_session)
  target_sources(lizard PRIVATE api/session.cpp)
  target_link_libraries(lizard PRIVATE lizard_session)
else()
  target_sources(lizard PRIVATE api/session_none.cpp)
endif()
install(TARGETS lizard LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
install(FILES include/lizard.h DESTINATION include)
# ai: the engines' GPU files, installed under share/lizard (the config's assets): the decoder variants LIZ_GPU_VARIANTS
# ai: names (all six by default, 21 MB; f32-sg alone 10 MB with the sender's; the receiver takes the best the device
# ai: runs of those) and the sender's, out of the generated tree LIZ_GPU_TREE
if(LIZ_GPU AND NOT EMSCRIPTEN AND NOT ANDROID)
  include(cmake/gpu_files.cmake)
  set(LIZ_GPU_TREE ${CMAKE_CURRENT_SOURCE_DIR}/out CACHE PATH "the generated GPU tree (gen's out/)")
  set(LIZ_GPU_VARIANTS "int8-sg;int8;f16-sg;f16;f32-sg;f32" CACHE STRING "the decoder variants installed")
  if(EXISTS ${LIZ_GPU_TREE}/setup/send.json)
    liz_gpu_files(gpu_files ${LIZ_GPU_TREE} ${LIZ_GPU_VARIANTS})
    foreach(f ${gpu_files})
      get_filename_component(d ${f} DIRECTORY)
      install(FILES ${LIZ_GPU_TREE}/${f} DESTINATION share/lizard/${d})
    endforeach()
    list(LENGTH gpu_files n)
    message(STATUS "lizard: ${n} GPU files from ${LIZ_GPU_TREE} (${LIZ_GPU_VARIANTS})")
  else()
    message(STATUS "lizard: no GPU files to install, no generated tree at ${LIZ_GPU_TREE} (lizard-android/build.sh tools, then gen; then configure again)")
  endif()
endif()

if(LIZ_TESTS AND NOT EMSCRIPTEN)
  enable_testing()
  add_executable(lizard_roundtrip api/tests/roundtrip.c)
  target_link_libraries(lizard_roundtrip PRIVATE lizard)
  # ai: the web picker's table, where node and the codec's wasm are there to print it (build.sh)
  find_program(LIZ_NODE node)
  set(LIZ_PICK "")
  if(LIZ_NODE AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/build/ob.mjs)
    set(LIZ_PICK ${CMAKE_CURRENT_BINARY_DIR}/pick.txt)
    add_test(NAME pick_table COMMAND ${LIZ_NODE} ${CMAKE_CURRENT_SOURCE_DIR}/api/tests/pick_ref.mjs ${LIZ_PICK})
    set_tests_properties(pick_table PROPERTIES FIXTURES_SETUP pick)
  elseif(NOT LIZ_NODE)
    message(STATUS "lizard: no pick_table test (roundtrip's picker against the web sender's): no node")
  else()
    message(STATUS "lizard: no pick_table test (roundtrip's picker against the web sender's): no build/ob.mjs (liblizard/build.sh; then configure again)")
  endif()
  add_test(NAME roundtrip COMMAND lizard_roundtrip "${LIZ_PICK}" ${CMAKE_CURRENT_BINARY_DIR}/store)
  # ai: the engines on a recording and the GPU (api/tests/engine.c says how): run by hand, not by ctest
  add_executable(lizard_engine api/tests/engine.c)
  target_link_libraries(lizard_engine PRIVATE lizard)
  # ai: lizard_stream (2026-11-18, api/tools/stream.cpp): stream files exported (the C API's liz_sender_export) and
  # ai: checked (every frame through the C into a transfer: whole from all, the even, the odd frames); the .lizard reader
  # ai: (core/rx/lizfile.h) linked in from the core's static target
  add_executable(lizard_stream api/tools/stream.cpp)
  target_link_libraries(lizard_stream PRIVATE lizard lizard_replay)
  target_compile_definitions(lizard_stream PRIVATE LIZ_ASSETS="${CMAKE_CURRENT_SOURCE_DIR}/out")
  if(LIZ_PICK)
    set_tests_properties(roundtrip PROPERTIES FIXTURES_REQUIRED pick)
  endif()
endif()
