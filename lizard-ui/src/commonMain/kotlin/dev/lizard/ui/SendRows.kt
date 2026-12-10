package dev.lizard.ui

import dev.lizard.lib.Ladder
import dev.lizard.readout.Readout
import java.util.Locale
import kotlin.math.floor

// ai: The sender's format rows as Show statistics names them (2026-11-07; the receiver's switch, one for both screens,
// ai: shown in Send's Developer Tools too). The format's size is Bandwidth either way (2026-11-28; Blocks with Show
// ai: statistics on and Density with it off before), its value the occupied subchannels (16 a version) either way,
// ai: "480 subchannels" (a fact of the format, not a debugging figure; the bytes a frame stand beside the Band's blocks,
// ai: kbOf). Show statistics on: the ring by its cells, 64, 128, 256; off, by its border's look, Thin (the
// ai: 256, its border 3% of the symbol's side), Medium (the 128) and Thick (the 64, 9%), in that order. Codes 1 and 2
// ai: either way. A choice stays a ring index, so a kept ring reads alike in both. The web sender's are send.mjs
// ai: showStatsLabels and blocksText.
object SendRows {
    // ai: the senders' pictures a second offered as chips under VSync: 60 and its divisors to 10, every picture a whole
    // ai: number of refreshes at 60 Hz; a rate kept from a slider read as the nearest offered, a tie to the higher
    val FPS = listOf(60, 30, 20, 15, 10)
    fun fpsOf(v: Int) = FPS.minWith(compareBy<Int> { kotlin.math.abs(it - v) }.thenByDescending { it })

    const val BANDWIDTH = "Bandwidth"

    // ai: Bandwidth's value: the format's subchannels
    fun bandwidthText(subch: Int) = "${String.format(Locale.ROOT, "%,d", subch)} subchannels"

    // ai: what a frame's blocks hold, 1 KB = 1000 B (Readout's): the Band's line beside its blocks
    fun kbOf(blocks: Int) = "${String.format(Locale.ROOT, "%.1f", blocks * Ladder.PAYLOAD / 1000.0)} KB"

    private val LOOK = mapOf(64 to "Thick", 128 to "Medium", 256 to "Thin")
    fun rings(stats: Boolean): List<Pair<Int, String>> =
        if (stats) Ladder.RINGS.indices.map { it to "${Ladder.RINGS[it]}" }
        else Ladder.RINGS.indices.reversed().map { it to LOOK.getValue(Ladder.RINGS[it]) }

    val CODES = listOf(1 to "1", 2 to "2")

    // ai: What goes, as elements (2026-11-07; "Sending x, 2.4 GB (4.4 GB raw)" over "1.69 MB/s, pass 2, 7.6 s a pass"
    // ai: before): the file's name with its size at the line's end (a spinner there while it is prepared), then Files (a bundle's), Speed (the
    // ai: rate the pictures shown carry, "" while none show or not yet measured) and with Show statistics on Compressed (the
    // ai: bytes that go), Pass and Pass time (a pass's data blocks, cycle, over the blocks a second); the test stream its
    // ai: name and Speed with Show statistics on alone (2026-11-27; the Control tab says the test
    // ai: stream goes), none otherwise.
    // ai: Every row from Start, a value "" until known, so the block does not move; before Start the hosts pass what Start
    // ai: would send with every figure 0 (2026-11-28), so the same rows show blank. Both apps'; the web's twin is send.mjs
    // ai: showDetails.
    fun details(name: String, test: Boolean, preparing: Boolean, size: Long, sent: Long, files: Int, speedKBs: Double,
                pass: Double, cycle: Double, stats: Boolean): Details? {
        val speed = if (speedKBs > 0) Readout.rate(speedKBs) else ""
        if (test) return if (stats) Details("Test stream", test = true, spinning = preparing, rows = listOf("Speed" to speed)) else null
        // ai: the size at the right end of the name's line (2026-11-28; a Size row before), where a receive shows its percentage; the spinner there while it is made
        val rows = buildList {
            if (stats) add("Compressed" to if (sent > 0) Readout.bytes(sent) else "")
            if (files > 1) add("Files" to "$files")
            add("Speed" to speed)
            if (stats) {
                add("Pass" to if (pass >= 1) "${floor(pass).toInt()}" else "")
                add("Pass time" to if (cycle > 0 && speedKBs > 0) "${String.format(Locale.ROOT, "%.1f", cycle / (speedKBs * 1000 / Ladder.PAYLOAD))}\u00a0s" else "")
            }
        }
        return Details(name, end = Readout.bytes(size), spinning = preparing, rows = rows)
    }

    // ai: An export (2026-11-18, Send's Export): the stream file's name, its share written at the head and as the meter,
    // ai: Frames (written of all, "" until the cycle is known), Size (the file's bytes so far), Folder (where it goes)
    fun exportDetails(name: String, written: Int, frames: Int, bytes: Long, folder: String, done: Boolean): Details {
        val frac = if (done) 1.0 else if (frames > 0) written.toDouble() / frames else 0.0
        return Details(name, end = "${(frac * 100).toInt()}%", spinning = !done && frames <= 0, frac = frac,
            rows = listOf("Frames" to if (frames > 0) "${String.format(Locale.ROOT, "%,d", written)} of ${String.format(Locale.ROOT, "%,d", frames)}" else "",
                "Size" to if (bytes > 0) Readout.bytes(bytes) else "", "Folder" to folder))
    }

    // ai: a stream file's format as its line says it, "Version 30 · 2:1 · 15 fps" (its meta.json's format's version, layout, fps)
    fun streamLabel(blocks: Int, codes: Int, fps: Int): String = "Version $blocks \u00b7 ${if (codes > 1) "2:1" else "1:1"} \u00b7 $fps fps"

    // ai: an export's file size before it is made (Laps' value): its frames (cycles of the file's blocks over a picture's,
    // ai: odd) at a frame's raw bytes (frameBytes, the native side's: its squares) x 0.73, what MED and zstd at level 1
    // ai: leave of these frames (72 to 74%, 2026-11-18)
    fun exportEstimate(cycles: Double, fileBytes: Long, pictureBlocks: Int, frameBytes: Long): Long {
        if (fileBytes <= 0 || pictureBlocks <= 0 || frameBytes <= 0) return 0
        val cycle = (fileBytes + Ladder.PAYLOAD - 1) / Ladder.PAYLOAD
        val frames = kotlin.math.ceil(cycles * cycle / pictureBlocks).toLong() or 1L
        return (frames * frameBytes * 0.73).toLong()
    }
}
