# The GPU decoder

A second LIZARD decoder, designed from the format for a GPU. The C in `../src/` stays the reference and the
decoder where this one cannot run; this one is judged only on blocks that pass their CRC-64, on throughput, and on a
negative control. It has no parity with the C at any stage, not even on decisions.

What exists: the whole decode. The front half finds the symbol, orients it, identifies its ring (one of three: 158,
286 or 542 modules a side), registers it, reads the anchors over the picture and reads its format word, which names
the picture (384 to 1536 samples, `../sim/ob.mjs` PICTURE_SIZES; any ring may carry any picture). The back
half (`back/`, `back/DESIGN.md`) runs behind it in the batch's one command encoder: the transform, whose first pass
samples the n x n picture through the front half's map itself, with the detrend, the soft values and the decline
gate, the LDPC with the CRC-64. No grid is made (`back/DESIGN.md` 10); a batch reads back the verified blocks, a
verdict a block and the counters.

One symbol a frame; a 2:1 capture is two frames, a half each.

## Shape rules

- A batch is B frames as layers of one texture: one command encoder, one readback. Nothing in between waits on
  the host; later stages size themselves from counters earlier stages wrote.
- Every list has a fixed cap on the device. Hypotheses are enumerated and all scored; the frame's answer is an
  argmax. The finder runs twice at most: its first round on the proposer's levels 2 to 4, a second round with level 1
  on the frames the first found nothing on (REDO, `slang/src/redo.slang`, which sizes every dispatch of the round: none when
  the first found every frame); past that, no early exit, no fallback chain, no retry, and a miss is counted.
- Float throughout but the int8 nets and the LDPC (integer min-sum). Discrete choices are argmaxes over float scores.
- Explicit bind group layouts, the host's; a local and workgroup memory hold nothing until written (a kernel
  zeroes workgroup memory only where it says so, before a barrier); a per-stage counter block comes back with every batch so a stage
  that did nothing reads as zeros.

## Stages (`slang/src/`, their constants and recipes made by the host, `../core/dec/build.cpp`)

| | file | what |
|---|---|---|
| F1 | pyramid | 2 x 2 means, levels 1 to 4 |
| F2 | bank | the peaks proposed to F4, each 16 x 16 tile of every level keeping its 4 strongest as (x, y, sigma, response). The trained fully convolutional proposer on levels 1 to 4 (`cnn/proposer/`), hosted by `../core/dec/build.cpp` `Fcn2` to SELECT's contract: each pixel standardised over its own 15 x 15 box, so the map is the level's alone and a workgroup takes a region of tiles; int8 where the device has the packed dot product |
| F3 | bank SELECT | the strongest `cap` peaks a frame, one cut over every level the round runs (the raw slots from level 1), the histogram then one append pass |
| F4 | classify | per peak: is it a corner mark, which way is out, how big a module. `classify` is the trained network (`cnn/`, cnn-v3), run on every kept peak. The kernel is `slang/src/classify.slang` over the host's plan (`../core/dec/build.cpp` `classifyPlan`): several patches a workgroup, a register tile a lane, a split conv reduced by subgroup shuffles where the device has them; `../core/dec/plan.h` names the installed weights (`CLASSIFIER`) and their int8 twin (`CLASSIFIER_INT8`) |
| F5 | finder VOTE, PEAKS, GATHER | every reading with p at least `SMIN` votes along a ray toward the symbol's centre (the diagonals cross there under any perspective), one lane a reading; every crossing tallest within `SUPPRESS` cells goes into the frame's list, one lane a cell; the K strongest crossings each gather a quad in two rounds (the band about the crossing, then about the centre a filled diagonal pair gives); a quad is its four corners or nothing |
| F5d | finder COMPLETE | after each round's GATHER, on a frame with no quad of four, a quad of two or three corners completed (the corners a crop or the nets missed): the sides its corners hold traced along the ring (three corners the two sides toward the missing one, two adjacent the sides leaving them, two diagonal the four), the band's timing track ruling a side where the model needs it to place the far side, then one weighted homography (image to modules, linear least squares) over the traced ring lines, the found marks' centres and the ruled cells; the missing corners are the model's, the found ones kept; a system with a free direction completes nothing, a completed quad is kept when convex, and SCORE holds it to the track as any quad |
| F5e | finder TRACE | each quad's bend: the ring's inner edge traced from each mark (a station every 12 modules, each predicted from those found and located by the gap, ring and rim's profile, in the marks' own module sizes), then one radial term about the camera's axis by the plumb line, in the map's own radial form; a lens without a strong bend traces close to 0 |
| F6 | finder SCORE, PICK | every (four-cornered quad, orientation, ring) read against the known timing track near the corners twice, through the marks' homography and through the quad's bend; argmax: the ring, never the picture; a bent winner's bend goes into the map |
| F7 | register NODES, REFIT | every border node correlated against the border as painted (256 lanes a node over offsets and sample groups, +-3 modules at half a module on one shared lattice about the finder's map); REFIT a homography by Gauss-Newton, every solve straight-line. One round (the anchors' stages search the border again about their own model, F7a); profiled as nodes and refit |
| F7a | anchors ANCH_FIND, ANCH_PREDICT, ANCH_REFIT, ANCH_FIT (every picture carries them, SPEC 6.13) | the ring's grid of anchor squares (3 x 3, 5 x 5 or 7 x 7): after F7, each square found in a window one side of it wide each way about where the frame's final map puts it, by the pattern's normalised correlation (box sums of a window's integral images): coarse at every second point and step over the whole reach, then every point and step within 3 of the coarse best, a parabola each way; on a frame with 12 found or more (`ANCH_MIN`; 8 of the 64 ring's 9), ANCH_PREDICT fits the lens over the anchors found and predicts each border node from it, and the border is searched again about each prediction, +-0.5 module at a quarter (F7's node search, centred, on its lattice; a frame without the anchors keeps F7's nodes); ANCH_REFIT fits the lens about the camera's axis again over the border's nodes as measured and the anchors (K radial terms by AICc with no cap, the anchors sampling the interior's radii; robust over the border: a node further from the model than half a module or three robust spreads is dropped and reads the model, four fits at most), each side's curve of what it leaves on the border, and each anchor's residual against that map (`../src/acquire.c` `border_fill_anchors` is the same fit); then ANCH_FIT takes a frame's anchors' residuals whole and fills the missing ones from their neighbours, with the picture's shading (the least-squares surface in the detrend's functions over 16 x 16 points of the picture outside the squares, its normal matrix's inverse the ring's, as the C's `hole_inv`) and its gain (the same surface fitted robustly to the signal's swing in 16 x 16 tiles, SPEC 6.10), into the frame's record (`result` word 31 the anchors found). The back half's pass 1 then takes a cubic mesh of those residuals into every sample's position, sets the squares to the shading and multiplies every sample by the gain before the detrend |
| F8 | word | the format word, one code a ring over every word cell (`src/fmt.h`: RS(16,5), (32,5), (64,5) in the 64, 128 and 256 rings under a fixed mask; 40 bits: the word's index alone, the version, the four block counts and the sender's clock enumerated as one number), each cell read at its planned centre against its track pairs' grey, the word solved by Gauss-Jordan over GF(256) from its five most reliable bytes (each less its mask byte; 36 information sets, each candidate scored by its correlation with the cells), a candidate whose index is past the last word refused, taken by a side-aware gate at the C's false-word rate (`../core/dec/build.cpp` `gateTable`); the index split into the configuration (its version from a table, its counts across the workgroup's lanes) and the clock; a frame whose word is not taken is not decoded: `sel` = (ring, 1 + the configuration's first word, picture slot, its 1/2 count), the block count and picture for the back half (after F7) |
| B1 | back gate (`gate.slang`) | lists each built picture's frames by the slot F8 gave them (a frame not valid, with no version, or naming an unbuilt picture is on no list) and writes the indirect dispatch sizes (pass 1, reduce, pass 2 and the soft values a picture, the LDPC a code over every listed frame) and each frame's (w, h), blocks, rows and ring for the fused pass 1 (whose PIC holds each ring's grid for the picture and lattice); zeroes the counters, verdicts and record count, so the host clears nothing |
| B2 | back pass1, reduce, pass2 | pass 1 samples a column pair through the map (the homography, the lens and the anchors' mesh), made whole on a node grid every 8 rows at a quad's outer columns and linear between; the picture's 2D DFT kept as S = T / n^2 on the disc only: along y a column pair at a time (the column means apart, which keeps f16 safe), the detrend's five sums reduced, then along x a kept row at a time with the detrend subtracted in the spectrum; Y and S in f16 where the device has shader-f16 |
| B3 | back soft (tnoise, talign, tsoft, tblocks: the rate profile's stage) | a sub-channel's 320 coefficients through their moments once (the C's arithmetic, `src/lizard_phy.c`): its estimate, its soft values' scale and its noise N; the grid's shift fitted from every sub-channel's two pilots (coefficients 0 and 160), each weighted by 1 / N of its sub-channel as the C's, and turned back; its 318 data coefficients to int8 LLRs in data-slot order, whitened by frame slot, its pilots' values beside them; the frame's two pilot readings, count over reference; a block's estimate over its own sub-channels (7, 8, 9 or 12 by its code), the block declined under its code's bar (0.2 k / nt, nt the code's sent bits). Every version's profile is a row of the stage's table, so any version at any picture decodes |
| B4 | back ldpc (tldpc, a dispatch a code: 6/7, 3/4, 2/3, 1/2) | a codeword a workgroup: the bit map as one gather (L whitened by the soft stage), layered min-sum in i16 with the C's norm and caps (`src/ldpc.c`), the bits past the payload and CRC known zeros, each code's own learned stop (a small net trained on that code's neutral codewords, `back/stop/`, `back/DESIGN.md` 6), the CRC-64, and a verified block's 472 bytes compacted into the result record; one verdict and an iteration count a block |

The setup's host is native (`../core/dec/build.cpp`): it makes every pipeline, bind group layout and static buffer a
device needs from the C codec it links and the nets' files, the format's tables a ring (the border: lattice, kind map,
marks, track and word plans) and the seven pictures apart; `../gen/gen.mjs` compiles the recipes it lists
(`lizard_gpu_tree recipes`, `../core/tools/gpu_tree.cpp`) into the native tree (`../out/`). The native host
(`../core/dec/`) builds the setup on the device and runs the lanes and batches.

## Running

The decoder runs natively through `liblizard/core` (the Android and desktop apps' receivers, and `lizard_gpu_check`):
its setup made by the host itself, every kernel's Slang compiled to SPIR-V by slangc 2026.22 from the recipes the host
lists (`liblizard/gen/gen.mjs`, `lizard-android/build.sh gen`). It does not run in a browser: the web receiver decodes with
the C (`../src/`, built to wasm). The web sender keeps its WebGPU encoder (`encoder.mjs`), which runs the WGSL slangc
writes from the sender's Slang (`send_wgsl.mjs`); the native painter runs the same Slang's SPIR-V.

The host (`../core/dec/build.cpp` `Fcn2`) takes the first proposer form the device's workgroup memory holds: f16 with a 32 x 32 region at 64
KB, f16 48 x 16 (31,340 B) at 32 KB, f32 16 x 16 at 32 KB, f32 arithmetic with its activations stored as halves on a
device without `shader-f16` that holds no f32 form, and none below that: no GPU decoder there, the C decodes.
The generated tree is made for 32 KB of workgroup memory, which every phone we know offers.

### Batch size

The host's batch controller (`../core/dec/front.cpp`) measures the device on the decoder's own batches.

- Memory. The first batch prices a frame: a one-frame lane at that batch's frame and picture size, its back half
  lane's bytes shared out a frame (the back half is built for `B_CEIL`, so the lane holds 32 frames of it). Then two
  lanes of Bmax frames are made, the largest batch whose lanes fit the budget beside what is shared, never more than
  `B_CEIL` = 32 a batch, and capped by the device's buffer size and texture layer limits; an allocation that fails is
  tried again at half, down to 1. The tree carries the back half built for 32, 16, 8, 4, 2 and 1 frames, and Bmax is
  rounded down to one of them.
- Time. The stream starts at Bmax and the watch alone sizes it. The cap, `CAP_MS` (400), is a fifth of the submit of
  about 2 s that lost the iGPU's device, which leaves room for throttling to double a batch's time, and for a batch
  dearer than the ones before it, before the watch shrinks it.
- Watch. Every batch but a lane's first (every pipeline's and buffer's first use): one over the cap halves the size at
  once, three running over 90% of the cap halve it, sixteen running with room for a double grow it back toward Bmax.
- In flight: 2 lanes.
- The ring: Bmax + 4 layers at the lanes' shape. A frame goes onto it the moment it arrives and the caller's bytes
  are free; a batch is cut from staged slots, its commands beginning with a copy a slot into the lane's layer, and the
  slots are freed at the submit.
- A batch carries any number of frames up to its lanes' B. Every dispatch covers only the frames it carries (the
  back half's after the gate only the frames the gate lists, by its ARGS), and an empty slot exits at once.
