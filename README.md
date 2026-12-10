# LIZARD

LIZARD moves files from a screen to a phone camera, one way, with no network between them. The sending screen plays
a stream of grey pictures; the phone films them and rebuilds the file. From a 1080p monitor to a recent phone it
carries about 4 to 5 MB/s (see [Status](#status)).

- **Demo:** [fosslabs.dev](https://fosslabs.dev)
- **How it works:** [an example on video](https://www.youtube.com/shorts/pjcAtQ7GcVQ)
- **Apps:** [0.5.0 (beta)](https://github.com/GenMortoLabs/LIZARD/releases/tag/v0.5.0): the Android app ([.apk](https://github.com/GenMortoLabs/LIZARD/releases/download/v0.5.0/lizard-0.5.0-beta.apk)), and the desktop app for Windows ([.msi](https://github.com/GenMortoLabs/LIZARD/releases/download/v0.5.0/lizard-0.5.0-beta-windows-x64.msi)), macOS on Apple Silicon ([.dmg](https://github.com/GenMortoLabs/LIZARD/releases/download/v0.5.0/lizard-0.5.0-beta-macos-arm64.dmg)) and Linux ([.deb](https://github.com/GenMortoLabs/LIZARD/releases/download/v0.5.0/lizard-0.5.0-beta-linux-amd64.deb)), which sends, and receives through a USB or built-in camera, a machine vision camera (USB3 Vision or GigE Vision) or an Android phone on a cable; every app, the web's too, also reads an image or a video file in place of a camera

## The idea

Most screen-to-camera codes (animated QR codes, colour-cell codes) store bits in small squares. The camera has to
see every square clearly: once the squares blur into each other, through distance, focus or a small camera, the
whole frame fails at once.

LIZARD stores bits in the picture's **spatial frequencies** instead. Think of the picture as many striped wave
patterns added together, from broad, smooth gradients to very fine grain. Where each wave's stripes sit (its phase)
carries two bits. Blur and distance wipe out fine detail first and leave the broad patterns alone, so a poor capture
loses only the data on the finest waves and keeps the rest. The code degrades gradually instead of failing all at
once.

Around the picture sits a black and white border. It lets the receiver find the code, work out exactly where it is
and at what angle, and read a small header that says how the picture is laid out. Every frame decodes on its own,
and a file is spread across frames with a fountain code, so it does not matter which frames the camera happens to
catch. Everything is checked: a block counts only if its error correction and its CRC pass, and the file only if its
BLAKE3 hash matches.

In signal-processing terms this is OFDM, the modulation used by Wi-Fi and 4G/5G, applied to a picture (see
[Prior work](#prior-work)).

## What a frame looks like

![One frame in each ring: LIZARD-64, LIZARD-128 and LIZARD-256](docs/frames.png)

![Anatomy of a LIZARD code: the whole code, its corner enlarged, the border in cross-section and the picture's frequencies](docs/anatomy.png)

## Sending, step by step

Several files or a folder are first packed into one tar archive and sent as that file; the Android app unpacks a
received archive into a folder, and the web receiver offers it as the `.tar` it is.

1. **Compress where it helps, then split.** A file that compresses well is first packed as a stream of zstd frames
   and sent as `<name>.zst`, its description saying so, which the receiving app unpacks; a receiver that does not
   know it keeps the `.zst`, which any zstd tool reads; compression is the app's, not part of the code. The file is then split into source blocks of 16 MiB (a sender may choose a smaller power of two; the apps call them chunks).
2. **Fountain-code each source block** (RaptorQ, RFC 6330). The encoder can produce as many 364-byte symbols as needed, and
   any set as large as the source block rebuilds it, at most a symbol or two more, whichever symbols they are. A missed frame costs only time, and nothing
   ever has to go back to the sender.
3. **Describe the file** in a session header (one CBOR map of its length, source block size, BLAKE3 root, name, where it
   was packed its compression and, if the sender gives one, the sender's name), sent in the same stream as the data, about one block in 190. The receiver hashes each
   source block as it rebuilds it and checks the whole file against that root at the end.
4. **Make blocks.** A block is a 12-byte id (which file, by a 48-bit number taken from its description, its TOI; which source block; which symbol), 364 bytes of
   payload and a 64-bit CRC (CRC-64/LIZARD, from a BCH code: every error of up to 11 bits is caught).
5. **Add error correction.** Each block becomes one LDPC codeword. How much protection it gets depends on where it
   will sit in the spectrum:

   | where in the spectrum | what it looks like in the picture | survives blur and distance | code rate |
   |---|---|---|---|
   | lowest frequencies (extended rates) | broad, smooth shading | best | 8-PSK at 4/5, then 8-PSK at 2/3 |
   | low | | | 6/7 (1 bit in 7 is protection) |
   | lower middle | | | 3/4 |
   | upper middle | | | 2/3 |
   | highest frequencies | the finest grain | worst | 1/2 (half the bits are protection) |

   The code rate is the share of the sent bits that is data. The sender decides how many blocks each code rate gets
   and states the counts in every frame's format word, so no receiver has to work the layout out. The default
   senders put about 26% of the picture's slots at 3/4, 15% at 2/3, 20% at 1/2 and the rest at 6/7, and none at
   the two extended rates, which carry three bits a frequency for a close, clean screen and camera; a sender may
   choose another split for its screen and its audience. The blocks are packed one after another from the lowest
   frequency, and their counts fill the picture exactly: no frequency is left without data.
6. **Interleave and scramble.** Each codeword's bits are spread over all of its frequencies by a fixed permutation,
   then XORed with a pseudo-random sequence, so that neither a burst of damage nor repetitive data lines up.
7. **Turn bits into waves.** Each pair of bits picks one of four phases (QPSK) for one frequency, the lowest
   frequencies first; on the extended rates each three bits pick one of eight (8-PSK). Two known symbols in every sub-channel, the **pilots**, sit apart from the blocks: a count pilot
   and a reference pilot.
8. **Make the picture.** An inverse 2D FFT adds all the waves into one grey image; the rare extremes are clipped, the
   image is scaled onto the screen's pixels, and the anchors are painted over it.
9. **Add the border and show the frame**, typically 60 pictures a second on a steady schedule. Each code rate's
   block places can be set to take a new block only every few pictures, so a slower camera still sees them unchanged
   ([Tuning a sender](#tuning-a-sender)).

## Receiving, step by step

1. **Take brightness only:** the camera's luma (Y) plane, read straight from its buffer. The phone's image
   enhancements (sharpening, noise reduction and the like) are switched off, since each one is a filter over the code.
2. **Find the code.** Locate the corner marks, then test each candidate against the timing track in every
   orientation and border size.
3. **Register (deskew).** Work out exactly where every point of the code falls in the camera image, allowing for
   perspective, lens distortion and the display's own scaling, to about a tenth of a module. The border gives the
   outline; the anchors give the lens's bend inside it.
4. **Read the format word.** It states the version (so the picture's size), how many blocks each code rate has and
   the sender's clock (its pictures a second and its slowest block place's delay), as one index under
   Reed-Solomon and a fixed mask; where every block lies follows from that. A frame whose own word cannot be read is
   not decoded.
5. **Sample and transform.** Read the picture at the sender's sample positions, erase the anchors, and take a 2D
   FFT, back to frequencies. Remove the screen's uneven brightness, and use the pilots to correct any offset of a fraction of a
   sample that registration left behind.
6. **Estimate confidence.** For each group of 320 frequencies (a sub-channel), estimate the signal and the noise, and
   turn each received bit into a confidence value rather than a bare 0 or 1 (a soft decision).
7. **Decode.** Undo the scrambling and the interleaving, run the LDPC decoder, and keep a block only if every parity
   check holds and its CRC matches.
8. **Rebuild the file.** Blocks go to their source block's fountain decoder, in any order and from any frames. Each
   source block is hashed as it is rebuilt; the file is handed over only when its BLAKE3 root matches the session header's,
   unpacked if it was packed, and a file that fails is received again.
9. **Stay in step with the screen** (Android app). The camera and the screen both run near 60 Hz but drift apart, and
   a capture taken across a change of picture sees two pictures blended. The pilots show how much of the previous and
   of the next picture leaked into each capture, and the app delays one camera frame now and then to keep its
   captures in the middle of each picture (the algebra is
   [below](#the-pilots-and-the-phase-lock-in-algebra)).

## Tuning a sender

A receiver collects whatever blocks verify, from any frames, and drops repeats by their id, so a sender can schedule
its frames for its audience without telling any receiver.

- **Refresh.** The frame rate is the clock, and each code rate's block places take a new block only every n pictures
  (1 to 30; Send › Band in the apps and Send › Refresh on the web page, a delay typed for each code rate; the pilots are apart from the
  blocks, so every place's delay is free). Each frame's word states the frame rate and the largest delay. A camera
  too slow for the screen, whose every capture spans two or more pictures, still reads the places that held still. In
  simulation (a physical model of the S26's camera, a sender at 60 pictures a second), a 30 a second camera with a
  33 ms exposure read nothing when every place changed every picture, and 260 to 370 blocks a second (120 to 175
  KB/s) when the 2/3 and 1/2 places held for 2 or 4 pictures. Delays of 1, 1, 2 and 4 (6/7, 3/4, 2/3, 1/2) left no
  dead phase for any camera tried, at about 90% of the full rate on a 60 a second phone: a kiosk that has to serve
  every phone can layer its places this way, and one for recent phones sends every place fresh.
- **The split.** How many blocks each code rate gets is the sender's choice, stated in each frame's word (Send › Band
  in the apps, a share typed for each rate): the extended rates or more at 6/7 for a short distance and a steady
  camera, more at 1/2 for a far or shaky one.
- **Stream files.** A sender can paint its frames ahead into a `.lizard` stream file (Send › Control › Export, with
  the laps of the file it holds and a size limit; Hide codes stops showing the frames while it exports) and play that
  file later (Send › Control › Source › Stream), so a weak kiosk computer only shows frames it already has. Any
  receiver's Upload decodes a stream file as frames, and `lizard_receive unpack` writes them as images.

## A phone as a PC's camera

The desktop app can decode what an Android phone films: the phone keeps its own camera, crop and phase lock, and
sends each capture's crop to the PC, which decodes it on its own GPU or CPU. It helps a phone too slow or too hot to
decode at the camera's rate, and a PC whose own camera is poor. Each frame goes as a `.lizard` frame (see
[Replays](#replays-lizard-files)), about three quarters of its raw bytes; where the link carries fewer frames than the
camera makes, the phone skips evenly and sends the rest in runs of four, so the phase lock still sees neighbouring
captures. Packing a frame costs the phone about 1.4 ms of a big core for a 960 x 960 half; Receive › Settings ›
Compression (shown with the PC decoder) turns it off for a phone too weak or too warm, and the frames then go raw. Start and Pause on either end start and pause both, and either end stops when it has not heard from the other
for 3 seconds.

**Over a USB tether** (no driver on Linux or Windows):

1. Connect the phone to the PC with a USB data cable and open LIZARD's Receive on the phone (the PC's Start reaches the
   app there).
2. Turn on USB tethering (the phone's Settings, or the button under Receive › Settings › PC link in the app).
3. On the PC, open Receive › Settings › Camera: the phone is listed by its name. Press Start. The phone's decoder
   switches to PC and its camera starts.

The phone announces itself on the tether alone (UDP 47231) and serves the stream on TCP 47230. Where the PC does not
hear it, Camera › Phone by address takes the address the phone's PC link field shows.

**Over the cable alone, as an Android Open Accessory.** The PC switches the phone into accessory mode and reads the
stream over USB bulk transfers, with no network at all. The desktop app loads libusb-1.0 at run time: the Windows and
macOS packages carry it, and the .deb depends on Debian's and Ubuntu's `libusb-1.0-0`. The phone then shows under
Camera as USB; Start switches it (the phone asks once whether LIZARD may open the accessory) and the phone reappears on
the bus as Google's accessory device, 18d1:2d00 or 18d1:2d01.

- **Linux**: the .deb installs a udev rule (`/lib/udev/rules.d/70-lizard.rules`) that gives the logged-in user the
  phone, by its MTP, PTP or adb interface, and Google's accessory ids; plug the phone in again after installing.
- **Windows**: libusb reaches a device only through the WinUSB driver. A phone with no such driver shows under Camera
  as "(no USB driver)"; choosing it offers Install USB driver, which binds WinUSB to the phone and prepares it for the
  accessory the phone becomes (one administrator's prompt; the app's `lizard_usb.exe`, built on
  [libwdi](https://github.com/pbatard/libwdi), Zadig's library). While WinUSB holds the phone, Explorer does not show
  its files on that PC; Receive › Settings › Remove USB driver gives the phone its own driver back. With USB debugging
  on, the phone's adb interface already has WinUSB and the accessory alone needs the driver.
- **macOS**: nothing to install; not tried yet.

On a link of 42 MB/s, what a USB 2 cable carries, a 2:1 crop at 1080p and 60 captures a second (110 MB/s raw) arrives at
about 31 captures a second, where raw luma got about 22 (measured over a throttled loopback); a USB 3 cable and port
carry all of them.

## Replays (.lizard files)

A replay is a run of captures as a receiver's decoder was handed them, kept for playing again into a decoder. It is
one `.lizard` file: a ZIP archive of stored entries, each frame's luma as JPEG-LS's median prediction residuals
compressed with zstd (about three quarters of the raw bytes, lossless), with the run's `meta.json` (sizes, capture
times, camera axes, the crop) and its statistics. Any ZIP tool lists and tests one.

- **Recording.** Receive › Developer Tools › Save replays, in the Android app and the desktop app, keeps the newest
  frames while the camera runs, as many as fit in Replay size (256 MB to 8 GB of raw frames, 1 GB unless set; the
  earliest dropped as new ones come), and writes the `.lizard` when it stops. The Android app's Download puts it in the
  phone's Downloads folder; the desktop app's is in its data folder (Show in folder).
- **Playing.** The desktop app's Receive › Settings › Camera › Upload asks for a `.lizard` and plays it as a camera at
  its recorded times, a 2:1 run's halves put side by side again; the crop is the file's. Headless:
  `lizard_receive --camera upload:<file.lizard> --layout <its crop>`.
- **Looking inside.** `lizard_receive unpack <file.lizard> <folder>` writes the frames as raw `NNNN.gray` files with
  `meta.json`, and `lizard_receive pack <folder> <file.lizard>` makes a `.lizard` of such a folder.

A stream file ([Tuning a sender](#tuning-a-sender)) is the same container holding a sender's frames, its ZIP comment
saying which of the two a file is.

## The pilots and the phase lock, in algebra

**The problem.** The screen shows a new picture every $`T_d`$ (16.67 ms at 60 Hz), and the camera starts a capture
every $`T_c`$. The two clocks run independently, so each capture's exposure window slides across the screen's picture
changes; on the Samsung S26, $`T_c = 16.650`$ ms against $`T_d = 16.667`$ ms, a slide of about 1 ms a second. A capture
whose window crosses a change holds a share $`a`$ of the previous picture or a share $`b`$ of the next one, and reads
fewer blocks. The pilots let the receiver measure $`a`$ and $`b`$ on every capture, and the Android app moves its camera's
timing to keep both near zero.

**What the sender paints.** The sender counts its pictures modulo 4, $`c = 0, 1, 2, 3, 0, \dots`$, with low bit $`c_0`$
and high bit $`c_1`$. In every sub-channel $`j`$ two frequencies hold known symbols instead of data: frequency 0 a count
pilot, which the sender flips (multiplies by $`-1`$) when the sub-channel's bit is 1, bit $`c_0`$ in the even-numbered
sub-channels and bit $`c_1`$ in the odd ones, and frequency 160 a reference pilot, the same in every picture. So the even
sub-channels' count pilots flip on every picture, and the odd ones' on every second picture:

| picture $`c`$ | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| $`c_0`$, even sub-channels | 0 | 1 | 0 | 1 |
| $`c_1`$, odd sub-channels | 0 | 0 | 1 | 1 |

No block carries a pilot, so a block held from one picture to the next (Refresh) never touches them.

**What a capture reads.** For each sub-channel $`j`$, the receiver correlates the received count pilot and reference with
their known symbols, $`p_j`$ and $`q_j`$, and divides the count pilots by the references of every sub-channel, so the
signal's level cancels (the even and odd sub-channels interleave over the same frequencies, half of them each):

```math
r = \frac{\sum_{j \text{ even}} p_j}{\tfrac{1}{2} \sum_j q_j}
\qquad
r_2 = \frac{\sum_{j \text{ odd}} p_j}{\tfrac{1}{2} \sum_j q_j}
```

A capture of a single picture reads $`r = \pm K`$ and $`r_2 = \pm K`$, where $`K`$ is 1 where the two pilots see the same
channel (the receiver fits it anyway), and the two signs give the count of the picture it holds:

```math
\hat c = [\, r < 0 \,] + 2 \, [\, r_2 < 0 \,]
```

**What a blended capture reads.** Suppose a capture of picture $`c`$ also holds a share $`a`$ of picture $`c - 1`$ and a
share $`b`$ of picture $`c + 1`$. A neighbour whose bit differs contributes flipped count pilots, which cancel part of the
correlation, while the references add up whole:

```math
|r| = K \, (1 - 2a - 2b)
\qquad
|r_2| = \begin{cases} K \, (1 - 2a) & c \text{ even} \\ K \, (1 - 2b) & c \text{ odd} \end{cases}
```

Bit $`c_0`$ differs from both neighbours. Bit $`c_1`$ differs only from the previous picture when $`c`$ is even, and only
from the next one when $`c`$ is odd (see the table). Two readings, two unknowns: for $`c`$ even,

```math
a = \frac{1}{2} \left( 1 - \frac{|r_2|}{K} \right) \qquad b = \frac{|r_2| - |r|}{2K}
```

and the same with $`a`$ and $`b`$ exchanged for $`c`$ odd. So a capture tells not only how much it is blended but with
which neighbour, which is what a controller needs to know: whether to move later or earlier. A single flipping bit
would only give $`|r| = K(1 - 2a - 2b)`$, the sum.

**Fitting over many captures.** One capture's readings are noisy, so the app fits $`K`$, $`a`$ and $`b`$ over the last
second of captures by weighted least squares. For each capture and each bit $`\beta`$ (0 or 1):

```math
|r_\beta| = K - 2Ka \, d^-_\beta - 2Kb \, d^+_\beta + \varepsilon
```

Here $`d^-_\beta`$ is 1 when bit $`\beta`$ of this capture's count differs from the previous capture's count, and
$`d^+_\beta`$ the same against the next capture. The counts are read from the neighbouring captures' own signs, so a
picture the screen showed twice (no bit differs) or skipped is accounted for as it happened, not assumed. Each
reading is weighted by $`1/\sigma^2`$, its standard error from the sub-channels' spread about it (the residuals
$`p_j - r \, q_j`$, by the delta method).

**The correction.** A capture that starts too early holds some of the previous picture ($`a > b`$); one that starts
too late holds some of the next ($`b > a`$). The error is $`e = a - b`$, with standard error
$`\sigma_e = \sqrt{\sigma_a^2 + \sigma_b^2}`$. When both neighbours show and $`|e| \ge 3 \sigma_e`$, the app moves its
captures later by

```math
h = G \, e
```

where $`G`$, in milliseconds per unit of $`e`$, is learned as the lock runs (below). The only timing control the camera
API gives is to make one frame longer: a single capture request with frame duration $`T_c + h`$ shifts every capture
after it by $`h`$. A move earlier by $`x`$ is therefore made as a move later by $`T_d - x`$, one picture less $`x`$. The
camera reports whether it took each such request, so one it refused or aborted is known at once, not waited for.

- Neither neighbour shows (both shares under 2%): the captures are clean, and the hold stands.
- Only one shows: the captures sit at the edge of a clean region; the hold steps out of that edge and 2 ms in.
- No capture is mostly one picture (the median $`|r|`$ under 0.35): there is no sign to trust, so the hold jumps a
  quarter of a picture later and looks again.

**Learning the gain and the drift.** Take two fits a time $`\tau`$ apart, with a move $`h`$ made between them. The error
changed by what the move and the clocks' slide did between them:

```math
G \, \Delta e - p \, \tau = -h - p_{\mathrm{line}} \, \tau
```

where $`p`$ is the display's pace against the camera (its slide per second) and $`p_{\mathrm{line}}`$ is the pace the
hold assumed over that interval. Each such pair of fits, and each return to a clean region's edge, is one observation
of $`G`$ and $`p`$. The two are kept as one estimate with its covariance and updated observation by observation, as a
Kalman filter does: each observation weighted by the variance its readings, the gain's own error and the wander of the
camera's view give it; one far from what is expected moving the estimate only a bounded step (a jerk of the hand is
not a drift of the clocks); both allowed to drift by their own process noise between observations. The newest
observations also re-check the pace: where their median disagrees with the estimate beyond both errors, the estimate
takes their value, so a bad start, or a pace kept from another screen, heals within seconds. The hold cancels the
measured slide as it goes instead of waiting for it to show up as an error.

The pilots do one more job in both decoders: the known symbols sit at every frequency, so they also measure any
offset of a fraction of a sample left in the sampling grid (a grid offset turns each coefficient by an angle that
grows with its frequency), which is turned back before decoding.

## Why it is built this way

- **Grey only, never colour.** Colour passes through the camera's colour filter mosaic, demosaicing and colour
  processing, and every screen shows colours differently. Brightness is what any camera reports most reliably.
- **Frequencies rather than cells.** In the frequency domain, blur simply weakens each frequency by some amount,
  which the receiver measures and allows for, and it takes the finest frequencies first. A code made of cells needs
  every cell resolved, and below that resolution it reads nothing. Measured side by side, a cell code carried more
  while every cell was sharp and nothing past that point; LIZARD keeps reading, with fewer blocks.
- **Code rate by frequency.** The lower frequencies arrive cleaner than the higher ones, so they carry more data and
  less protection, and the higher ones the reverse.
- **The sender decides; the word states integers.** Each frame's word gives its version and how many blocks each
  code rate has, as broadcast signalling states each stream's blocks: no receiver repeats a sender's choice to find
  the layout, so every implementation reads the same one, and a sender can change its split without any receiver
  changing. The word carries only what decoding needs, enumerated into one index that fits its 48 bits, with no CRC
  and no magic byte of its own: a false read costs a frame, never data, since every block carries its own CRC, and
  every byte that would only check goes to Reed-Solomon. A fixed mask over the word keeps a blank band from reading as
  a word, and the picture has no extension: a format that changes it is another format, masking its word with a
  sequence of its own, and what extends LIZARD goes in the session header's CBOR map.
- **Soft-decision LDPC.** The decoder uses how sure it is of each bit, not just its value, which lets the same parity
  correct far more errors.
- **One large code with many blocks**, rather than many small codes side by side: each small code would need its own
  finder marks and quiet zone, while one code spends its border once.
- **The border outside, only small anchors inside.** The picture is a sum of waves that each span all of it, so a
  hole cut in it costs more than the hole's area. Finding the code and its perspective use the border alone. The
  border cannot see how a lens bends the picture between its edges, though, so small anchors (9, 25 or 49 by the
  ring, about 1% of the picture) are painted inside it and erased before the data is read: over 69 published lens
  calibrations, simulated, the GPU decoder keeps about two thirds of its lens-free blocks without them and about 97%
  with them.
- **A fountain and hashes, no back channel.** The camera can miss any frames; the file still arrives, and it is
  verified end to end.
- **The decoder on the GPU.** Each frame needs finding, registering, a 2D FFT of up to 1536 x 1536 samples and LDPC
  decoding, up to 120 frames a second on a phone; a phone's GPU does that in a few milliseconds a frame. A C decoder
  is the reference and runs where there is no suitable GPU, and in the web receiver.

## Words used here

| term | meaning | usual name elsewhere |
|---|---|---|
| frame | one picture shown on the screen | symbol |
| module | the border's unit square | module (as in QR) |
| picture | the grey square inside the border | data area |
| coefficient | one 2D spatial frequency of the picture, carrying two bits as one of four phases (three as one of eight on the extended rates) | subcarrier carrying a QPSK or 8-PSK symbol |
| sub-channel | 322 consecutive coefficients, ordered from coarse to fine: 320 carrying blocks and the two pilots | group of subcarriers |
| block | 376 bytes (a 12-byte id and 364 of payload) plus a 64-bit CRC, sent as one LDPC codeword over 1,280 to 3,072 consecutive frequencies by its code rate | codeword, packet |
| code rate | the share of the sent bits that is data | code rate |
| rate profile | which code rate each block gets, by its frequencies | unequal error protection |
| version | how much a frame holds: a code with k sub-channels (16 to 1,536, in steps of 16) is version k / 16, 1 to 96; 592 sub-channels hold 90 blocks at the default split, about 32.8 KB of payload | QR version (capacity) |
| ring, LIZARD-64, -128, -256 | the border's size, and the code's name: 64, 128 or 256 band modules a side, LIZARD-128 by default. It does not depend on the version: any ring can carry any picture. A larger ring gives the picture more of the screen but asks for a steadier camera | none (a QR code's size follows its version) |
| format word | the short Reed-Solomon-coded header in the border: the frame's version, its block counts and the sender's clock (pictures a second and the largest refresh delay), as one index | format information |
| timing track | the known pattern in the border's band | timing pattern |
| corner mark | the square at each corner of the border | finder pattern |
| guard | the picture's edges wrapped round it | cyclic prefix |
| pilots | two known symbols in every sub-channel, apart from the blocks: a count pilot flipped by the picture's count and a reference | pilot symbols |
| bit map, whitening | the fixed permutation and the scrambling of a codeword's bits | interleaver, scrambler |
| registration | working out where each point of the code falls in the camera image | deskewing, geometric correction |
| soft values | how confident the receiver is of each bit | log-likelihood ratios (LLRs) |
| source block | a piece of the file, 16 MiB unless the sender chooses a smaller power of two, with its own fountain; a chunk in the apps | source block |
| symbol | one 364-byte piece of a source block, made by its fountain, the payload of one block | encoding symbol |
| TOI | the 48-bit number each block names its file by, hashed from the file's description less the sender's name, so the same file from any sender is one transfer and the same content under another name or compression another | transport object identifier |
| fountain | an erasure code that rebuilds a source block from any set of symbols slightly larger than it | fountain (rateless) code |
| session header | the one control block, which describes the send's one file: its length, source block size, BLAKE3 root, name and compression, and the sender's name where given | |
| refresh delay | how many pictures a block place keeps its block before taking a new one | |
| 2:1 | two codes side by side, read as the two halves of each camera frame | |
| test stream | frames of known content, used for measuring | |

## Prior work

- **PixNet** (Perli, Ahmed and Katabi, MobiCom 2010) sent OFDM from an LCD to a camera: many small codes tiled across
  the screen, each with a cyclic prefix, and error correction set by how strongly blur weakens each frequency. It
  used DSLR cameras with optical zoom.
- **FOCUS** (Hermans et al., MobiSys 2016) made one OFDM code whose spectrum is split into sub-channels ordered by
  frequency, so a weaker camera decodes the inner ones; each sub-channel carried its own Reed-Solomon-coded fragment.

LIZARD keeps FOCUS's modulation (frequency-ordered sub-channels of QPSK) and adds the self-describing border, the
anchors, soft LDPC with a code rate that follows the frequency, the interleaving, the pilots and the camera's phase
lock, the transfer in the light, and the GPU decoder.

## The format

The C codec in `liblizard/src/` is the reference: what it paints is the format, and its test vectors
(`liblizard/test/vectors.mjs`) are its own regression check. Another encoder conforms by painting a symbol that
decodes: the border exactly, the picture by the format's arithmetic.

The format is not frozen: a sender and a receiver need the same release.

## The pipelines

The technical detail behind the two step-by-step lists above. Two decoders read the format, one on the CPU and one
on the GPU, and each sender paints on either. Every frame is decoded on its own, at the layout its own word states;
nothing carries from one frame to the next, and a frame whose own word cannot be read is not decoded.

### Receiving on the CPU (`liblizard/src/`)

The reference decoder, in C. It runs as WebAssembly with SIMD on threads over one shared memory (the web receiver's
one decoder), and natively in the Android and desktop apps on a pool of threads (NEON on arm64; on x86-64, x86-64-v2 with AVX2 where the
processor has it):

1. **Find.** The image goes to luma, and a local threshold makes a black and white copy for the finder alone. The
   corner marks are searched for at full, half and quarter scale. Each candidate quad is scored by reading the timing
   track against every ring and orientation. The fallback is fitting the border's lines.
2. **Register.** A homography from the quad, then every border node refined by correlation against the border as
   painted. The anchors are found through that map, and where 12 or more hold, the lens is fitted again with them
   inside the border.
3. **Read the word** in the ring that registered, and take the picture size and each code rate's blocks it states.
4. **Sample and transform.** The n x n picture is sampled through the registration and detrended, then goes through
   a 2D FFT (radix 2, with radix-3 and radix-5 stages for the sizes that are not powers of two).
5. **Decode.** Align the grid from the pilots, make soft values for each block's sub-channels, skip blocks too weak to
   try, run layered min-sum LDPC, and check the CRC.

### Receiving on the GPU (`liblizard/gpu/`)

Designed from the format for the GPU, not ported from the C. Its kernels are written in Slang and compiled by slangc
to SPIR-V and to the Metal Shading Language; a C++ host (`liblizard/core/`) makes its setup (the kernels' sizes,
tables and nets) from the C codec and runs it in the Android and desktop apps, on Vulkan, or on Metal on macOS; in the
Android app it takes camera frames with no copy. The web receiver decodes with the C alone. Frames go in batches: one
batch is one submission and one readback. The nets and kernels run in int8 where a device supports it, else f16, else
f32.

1. **Front half: find and register.**
   - A pyramid of each frame feeds a trained fully convolutional proposer, which marks likely corner marks.
   - A trained classifier says, for each candidate, whether it is a mark, which way is out, and how big a module is.
   - Votes along the symbol's diagonals find each centre.
   - Every quad, orientation and ring is scored against the timing track.
   - The border nodes are fitted to the ring that won, each side's curve chosen by its own evidence.
   - The anchors are found through that fit, a mesh is laid through their middles, and the border is searched again
     from what they say.
   - The format word is read.
2. **Back half: decode, per picture size.** Sample the picture and take its 2D DFT on the device, align the grid
   from the pilots, and make soft values for each code rate's blocks. Then run layered min-sum LDPC, one dispatch per
   code, each stopping a hopeless codeword early by a small trained net, and check the CRC.

Both decoders count a block only when every parity check holds and its CRC passes.

### Sending

A sender turns a file (packed first where that helps) into each frame's blocks: source blocks, the fountain's symbols
and the session header. It then paints each frame:
- Encode each block with LDPC and spread its bits over its slots, with whitening and pilots.
- Place them as QPSK on the picture's coefficients and take the inverse transform.
- Clip to grey and resample onto whole pixels per module.
- Paint the anchors over it and put the border round it.

The C paints on the CPU: in a web worker, or on threads in the native senders. The GPU encoder paints the same
symbol in WebGPU on the web page, and as the same kernels on Vulkan in the Android app and the desktop sender (Metal
on macOS). The
native senders paint about a second of frames ahead on the GPU and present them on a fixed schedule. A symbol from
either painter decodes the same; the GPU's picture is within a grey level of the C's.

## Status

A beta since 0.1 (0.0.1 and the builds before it were alphas); the format may still change until 1.0
([Roadmap](#roadmap)). Measured by hand on a Samsung S26 Ultra and office monitors:

| receiver | rate |
|---|---|
| Android app, two codes side by side (2:1), 1080p capture, on a tripod | 4.4 to 4.8 MB/s second by second over 6 s (2026-11-18): two codes of 736 sub-channels at 60 pictures a second from the desktop app, the GPU decoder, 115 to 126 of about 120 captures a second clean |
| the same, hand-held | 4.3 MB/s median (2026-11-01): two codes of 672 sub-channels in LIZARD-256 |
| Android app, 2:1, 4K capture (3840 x 2160) | 6.2 MB/s median over 24 s (2026-11-07): two codes of 1,024 sub-channels in LIZARD-256 |
| desktop app, the Surface Pro 9's own camera | about 1 MB/s (reported, not logged): 2:1, the sender at 15 pictures a second |
| desktop app, a 2013 Logitech C930e webcam (a worst case: MJPEG, its focus set by hand) | 75 to 127 KB/s median (2026-11-16, logged) |

No current figure exists for one code alone (1:1), nor for the web receiver on a phone. The runs above predate the
current format (its word, its pilots apart from the blocks, the block's id and CRC, its size); a block then carried 471
or 460 bytes of payload, 364 now.

Once the Android app's phase lock holds, the rate stays. What moves it from there is the camera and the screen, not
the decoder: the app asks the camera for its picture with no sharpening, noise reduction or other enhancement (each is
a filter over the code), and the sending screen has to show every picture once, at a steady rate. The receiving
camera matters most: phone cameras through a native app work best, browser cameras on laptops and webcams poorly.

Built and measured mostly on Linux x86-64; the desktop app has also run on Windows hardware. On macOS (Apple Silicon,
on Metal) it is built and checked on a build service's machine, not yet on a real Mac. The desktop app's
receiver (UVC cameras through V4L2, Media Foundation or AVFoundation) is checked against fake camera devices and a
simulated camera filming a simulated screen, and has read the real cameras above. A webcam cannot delay a single frame,
so no phase lock helps one (Settings' Phase lock is greyed for it): a sender for one paints at most half the webcam's
rate, or holds its places for several pictures ([Tuning a sender](#tuning-a-sender)), and a webcam capturing at twice
the screen's rate or more reads every picture.
It also takes a phone as its camera ([A phone as a PC's camera](#a-phone-as-a-pcs-camera)): the phone sends its
camera's crop as `.lizard` frames over a USB tether or, as an Android Open Accessory, over the cable alone. The
accessory has run over a USB 2 cable on Linux (the link steady at 41 to 42 MB/s); the tether and the accessory on
Windows and macOS have not run on a cable yet. Machine vision cameras (GenICam: USB3 Vision and GigE Vision) are read
through [Aravis](https://github.com/AravisProject/aravis), which the Windows and macOS packages carry and the Debian
package recommends; with Settings' Phase lock on (the default) the host's trigger holds their phase at up to 60 frames a
second, and with it off they run at any rate the camera offers, past 60 included. They are checked
against Aravis's simulated GigE camera on loopback (60 and 120 frames a second on Linux) and have not run on a real
camera yet. On Windows a USB3 Vision camera, like a phone on the cable, needs the WinUSB driver, which the app's
Install USB driver binds.

## Roadmap

Released in 0.2.4 and 0.3.0:

- **zstd out of the transfer** (0.2.4). A chunk's fountain carries the chunk's own bytes, so every block count follows
  from the file's length, and the manifest carries the chunks' hashes alone.
- **RaptorQ as the fountain** (0.3.0). RFC 6330's code, one source block a chunk, in place of Wirehair: it decodes
  from the chunk's own count of pieces or a piece or two more, with no rare long wait, and the header no longer
  carries a seed. A file compressed before it enters LIZARD leaves the code and the transfer untouched. The error
  correction (the LDPC codes, the fountain) and the transfer's layouts stay sealed into the format.
- **A 40-bit block id** (0.3.0): 16 bits of chunk and RaptorQ's whole 24-bit piece number, for one byte of every block. A
  chunk's pieces repeat only once a receiver has missed 99.8% of them (86% before), two senders of one file seldom
  send the same pieces, and a file may reach 1 TiB. The format carries no version number before 1.0.
- **The format word's two kinds** (0.3.0). The word became RS(n, 5) with two magic bytes: a static word (then the
  version, the frame rate and two extension bytes) and an animated word carrying one piece of a longer header, three
  Reed-Solomon codewords over 255 positions, any enough of which rebuild it, checked by its CRC-32C.

Released in 0.4.0 (its senders and receivers read none of 0.3.0's words):

- **Each frame's word states its layout and the sender's clock.** The word is 40 bits under RS(n, 6): one index of
  the configuration (the version, 1 to 67, up to 1,072 sub-channels, and the 6/7, 3/4, 2/3 and 1/2 block counts: any
  counts whose blocks fit, the rest padding), the frame rate (0 to 240, 0 a still) and the largest Refresh delay (1 to
  30). The sender chooses the counts and every receiver reads and checks them. A frame whose word cannot be read is
  not decoded.
- **One kind of word, and no extension of the picture.** The animated word and its header carousel (0.3.0) are out:
  every frame carries the one word (magic 0x4C) and is decoded at it alone, with nothing held from frame to frame.
  Its magic, 0xB3, is no longer reserved: a format that changes the picture is another format with a magic of its
  own, which a LIZARD receiver refuses, and what extends LIZARD goes in the session header. The senders' Header
  setting went with the carousel.
- **Every block names its file.** The block id is 96 bits, three 32-bit words: the 16-bit source block number, the
  24-bit symbol number, a 48-bit object number (the TOI) taken from the file's own content, and a reserved byte (460
  bytes of payload, 471 in 0.3.0). A receiver files each block under its TOI, so blocks seen before their header wait for it, two
  senders in view stay apart, and the same file shown by two screens is one transfer. Past 1 TiB a file goes as parts,
  each its own transfer.
- **One session header per send.** A send's one plain block carries its description as one CBOR map (RFC 8949): its
  one file's name, length, BLAKE3 root, source block size and compression, keys in any order (no media type: the name's
  extension says it, and a name past 255 bytes loses part of its stem, never its extension); an unknown negative key
  is skipped and an unknown positive one makes a receiver set the file aside (RFC 9581's rule); at most 309 of its 460
  bytes, read from that one block. Each send is one file, several files one tar. Nothing is reserved: anything more,
  several files in one send among it, comes as keys of its own.
- **A 64-bit CRC on every block.** CRC-64/LIZARD, from a BCH code of length 4,095 bits (CRC-32C in 0.3.0): every
  error of up to 11 bits, every odd number of errors and every burst of up to 64 bits is caught, so a block wrong past
  its check is out of reach even when every decode is wrong.
- **The file checked at its root.** The receiver hashes each source block as it rebuilds it, in any order (BLAKE3's
  tree), and checks the file against its root at the end; a file that fails is collected again. No list of the source
  blocks' hashes is sent, so the session header is the one control block, about one block in 190.
- **The web receiver decodes with the C.** Its WebGPU decoder (0.3.0) is out: the page decodes with the C on
  WebAssembly threads over one shared memory, and a file's transfer, its storage in the browser and its check run on
  the same C as the apps' (the pages are cross-origin isolated). The installed web app is about 4 MB smaller. The
  Android and desktop apps keep the GPU decoder; the web sender keeps its WebGPU encoder.
- **Metal on macOS.** The desktop app draws and decodes through Metal itself, in place of MoltenVK. Every GPU kernel
  is written once in Slang and compiled for Vulkan, Metal and the web sender's WebGPU.
- **Pilots apart from the blocks.** Every sub-channel's count pilot and reference sit on two coefficients of their
  own, so no block carries a pilot and every block place's Refresh delay is free (1 to 30, a slider each code rate).
- **Senders tuned per deployment:** Refresh's delays, stream files and the split ([Tuning a sender](#tuning-a-sender));
  the native senders make the fountain's symbols on the GPU, and the desktop sender can scale its picture with
  Lanczos-3.

Released in 0.5.0 (its senders and receivers read none of 0.4.0's words or blocks):

- **The border on whole modules.** The rim, the dark ring, the gap and the band are a module deep each and the corner
  marks 7 modules a side, so the border is 8 modules deep and a code is its ring plus 16 modules a side (80, 144 and
  272). The guard stays the picture's own wrap, 1.5 modules, stretched with it; the picture and its anchors are
  painted as before, half a module further in. The GPU decoder's patch classifier is retrained on it.
- **A smaller block and six code rates.** The block is 376 bytes (a 12-byte id and 364 of payload) plus its CRC, one
  LDPC codeword of 24 columns, so each decodes with more of its work in parallel. Beside the four QPSK rates (6/7,
  3/4, 2/3, 1/2) come two extended rates, 8-PSK at the 4/5 and 2/3 codes, three bits a frequency, for a close, clean
  screen and camera; the default senders paint QPSK alone.
- **Every layout fills the frame exactly.** Each block takes a whole number of 512-slot units and the word's counts
  fill the frame's data slots with nothing left over: no padding. The word is 48 bits under RS(n, 6): the version (1
  to 96, up to 1,536 sub-channels, pictures to 1728 samples), the six counts and the sender's clock enumerated into one
  index.
- **A file's TOI from its description.** The TOI is a BLAKE3 hash of the file's whole description (its length, source
  block size, root, name and compression), so the same content under another name or compression is another transfer
  and never mixes its blocks with the first. An optional sender's name (an elective key) stays out of the hash, so the
  same file from two senders is still one transfer; it takes the room the file's name leaves, up to 255 bytes, the two
  names 307 bytes together.
- **The apps.** Pause in place of Stop on Send and Receive (a pause keeps everything, and Start goes on); Send's Band
  with a box for each rate, its share typed, and Refresh's delays typed beneath; the format's size titled Bandwidth; Send's settings in the folds Control,
  Band, Layout and Performance; the file's name, size and count shown before Start; Smart decoding (the LDPC's learned
  stop, or the classical decode); a finished file no longer reopened as an empty transfer at the next Start, nor held
  at 100% by another file seen in part earlier (that one waits under Unfinished). The desktop packages carry JetBrains Runtime, on which full screen leaves
  cleanly, and full screen's settings column opens at once.

Before 1.0: the format's test vectors for 1.0; then the format freezes.

Compression, encryption and signing are not part of LIZARD, as they are not part of QR: the apps and the web page pack
a file that compresses as zstd frames before it enters, and an application that carries files over it may add its own.

## Layout

| folder | what it is |
|---|---|
| `liblizard/` | the library: the C codec (`src/`, the format's reference), the GPU decoder's and sender's Slang kernels and the sender's WebGPU encoder (`gpu/`), the native engine (`core/`: the GPU decoder's setup and its host on Vulkan or Metal, the C on the CPU, the transfer, the sender), the generator that compiles the Slang kernels to SPIR-V, the Metal Shading Language and the web sender's WGSL (`gen/`), and a C API with WebAssembly and Kotlin bindings (`include/`, `api/`, `bindings/`) |
| `lizard-web/` | the web app: sender and receiver pages, installable as a PWA |
| `lizard-android/` | the Android app: receiver and sender, native Vulkan decoding |
| `lizard-ui/` | the Android and desktop apps' screens, in Compose Multiplatform, written once: Home, Send and Receive, their theme, icons and parts, each screen over an interface the app implements with its own platform views; built by each app's own Gradle build as its `:lizard-ui` |
| `lizard-desktop/` | the desktop app: sender and receiver, a Compose Desktop app drawing the code through a native presenter (Vulkan; Metal on macOS) and reading a camera (V4L2, Media Foundation or AVFoundation), a phone's stream or a `.lizard` replay into the native decoders |

Comments and docs also cite the project's lab files (`scripts/`, `archive/`, `research/` with the written
specification `SPEC.md` and `STATUS.md`, the per-folder notes, and its phone and rig tools), which are not published; the checks that need its recordings
or reference files say so.

## Building

Commands run from the repository's root unless they `cd`. The web pages start from the codec built to WebAssembly;
the Android app and the desktop app need the GPU kernels, which the generator compiles from their Slang as the native
host lists them. Node 22 or later (the web checks drive Chrome through Node's own WebSocket); tested with Node 22,
CMake 3.28 and emsdk 6.0.9.

**The codec** ([Emscripten](https://emscripten.org) and CMake 3.22 or later):

```
source <emsdk>/emsdk_env.sh
liblizard/build.sh             # liblizard/bindings/wasm/dist/lizard.mjs and lizard.wasm: the codec, the transfer, RaptorQ and zstd
liblizard/build.sh mvp         # the same module as WebAssembly 1.0 (lizard-mvp.*), the library's fallback without SIMD
```

`liblizard/build/ob.mjs`, the path the pages and tools import the codec by, re-exports the module. The web pages
load its SIMD build, which needs WebAssembly SIMD and wasm exception handling (the library's `init()` falls back to
the MVP build elsewhere; [liblizard/README.md](liblizard/README.md)).

**The web app.** Serve the repository's root over HTTP and open `lizard-web/index.html`; a camera needs HTTPS or
localhost. `node lizard-web/server.mjs` serves it on 8080 and, with a self-signed certificate made by openssl, on 8443
for a phone on the same network (`RIG_HTTP` and `RIG_HTTPS` name other ports); it serves the repository, apart from
dot folders, to that network. `node lizard-web/pwa/build.mjs` builds the installable app into `lizard-web/app/`, a
static site. Its checks (`lizard-web/check_send.mjs`, `check_ui.mjs`, `check_app.mjs`, `check_rates.mjs`) drive
Google Chrome, as `google-chrome` on the PATH.

**The GPU kernels**, into `liblizard/out/`, need [Slang](https://github.com/shader-slang/slang) 2026.22: every kernel
(the decoder's, the sender's and the engine's own shaders) is Slang, compiled by slangc to SPIR-V and the Metal
Shading Language for the native apps and, for the sender's, to the WGSL the web encoder runs. `lizard-android/build.sh tools` downloads Slang's release build
into `liblizard/.tools/` on Linux x86-64 and macOS on Apple Silicon, checked by its SHA-256 (elsewhere, the same
version on the PATH); the build refuses any other version. No GPU is needed.

```
lizard-android/build.sh tools  # Slang 2026.22, once
lizard-android/build.sh gen    # the GPU decoder's and encoder's kernels, and the index the host makes their setup from
```

Every Gradle build below runs on JDK 17, which Gradle finds among the JDKs installed (each project's
`gradle/gradle-daemon-jvm.properties`): `JAVA_HOME` is not needed. The desktop app's packages carry their own Java
runtime, JDK 25, which Gradle downloads where none is installed (its toolchain resolver); a system that cannot run
JDK 25 uses the web app.

**The Android app** needs the Android SDK, through `ANDROID_HOME` or `sdk.dir` in `lizard-android/local.properties`,
with the packages `platforms;android-36`, `build-tools;35.0.0`, `ndk;27.1.12297006` and `cmake;3.22.1`.
`lizard-android/build.sh apk` writes `lizard-android/app/build/outputs/apk/debug/app-debug.apk` (arm64, Android 10
or later).

**The desktop app** needs CMake 3.22 or later (with `JAVA_HOME` naming a JDK where CMake does not find one for its
JNI headers) and, on Linux, the X11 and XRandR development files. Its Gradle build includes the shared UI
(`lizard-ui/`), whose Android target it configures but never builds: Gradle fetches the Android Gradle plugin, and no
Android SDK is needed; `packageDeb`
also needs `dpkg-deb` and `fakeroot`. On Linux its receiver loads TurboJPEG (`libturbojpeg.so.0`) at run time for
cameras that send MJPEG; Windows and macOS decode MJPEG themselves.

```
cd lizard-desktop
cmake -S native -B build/native && cmake --build build/native
./gradlew run                  # or ./gradlew packageDeb: a .deb with its own Java runtime
```

The receiver's checks run against fake camera devices and a simulated camera, never a real one:
`cmake --build build/native --target cam_check lizard_receive`, then `build/native/cam_check all` (with
`LIZ_V4L2_NODES=` set empty on Linux, so no camera node is probed). `lizard_receive` is the receiver without the
window: `lizard_receive list`, or `lizard_receive --camera <id>` with a line of figures a second (`upload:<file.lizard>`
plays a replay), and `lizard_receive pack` and `unpack` turn a `.lizard` into a folder of frames and back.

On Windows the native library is built with MinGW-w64, most simply from Linux with its posix-thread compilers
(`x86_64-w64-mingw32-gcc-posix` and `g++-posix`, as Debian names them) and `JAVA_HOME` a JDK, for its JNI headers. From
`lizard-desktop/`:
`cmake -S native -B build/win -DCMAKE_TOOLCHAIN_FILE=$PWD/../liblizard/cmake/mingw-w64.cmake && cmake --build build/win --target lizard_desktop`.
The Windows build must hold no C++ `thread_local` with a destructor: MinGW-w64's emulated thread-local storage
corrupts the heap when a thread holding one exits (`x86_64-w64-mingw32-nm` finds `__cxa_thread_atexit` where one is).
Then, on Windows, with `build/win/lizard_desktop.dll` copied to `build/native/`, `gradlew.bat packageMsi` writes an
installer (WiX, which Gradle fetches) with its own Java runtime. Windows needs a GPU driver with Vulkan.

On macOS (Apple Silicon, macOS 13.3 or later) the GPU work and the presents are Metal's, with no translation layer: the
library CMake builds in `build/native/` (Xcode's command line tools) links the system's Metal, and the app carries the
kernels as Metal Shading Language (`liblizard/out/msl/`, which gen writes beside the SPIR-V), compiled by the system
at run time; then `./gradlew packageDmg`.

`.github/workflows/desktop.yml` builds all three packages from a clean checkout.

**The library**: CMake presets for Linux, Windows, Android, WebAssembly and the JVM, in
[liblizard/README.md](liblizard/README.md).

## License

Mozilla Public License 2.0 (LICENSE). The copyleft is per file: changes to LIZARD's own files are shared under the
MPL, while LIZARD can be built into a larger work under any license, closed source included. Releases up to 0.6 were
published under the Apache License 2.0. Third-party code and attributions are listed in NOTICE.
