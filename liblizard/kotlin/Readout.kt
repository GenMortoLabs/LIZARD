package dev.lizard.readout

import dev.lizard.lib.Ladder
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.roundToInt

// ai: The receive screen's words and figures, the web receiver's (lizard-web/recv.mjs showState, ui.mjs bytes, rate,
// ai: left) in Kotlin: one wording on every surface (2026-10-01). The user's figures are progress, size, speed and time
// ai: left; the format's name and the registered
// ai: share are the lab line's, in Developer Tools. 1 KB = 1000 B, a figure kept on its line (a no-break space), digits as the
// ai: web prints them whatever the phone's locale. Pure: no Android in here. The Android app and the desktop app both
// ai: use this file, compiled with their shared UI (lizard-ui; each app compiled liblizard/kotlin itself from 2026-10-25).
object Readout {
    // ai: A name's stem and the ending kept whole when the line cuts it (2026-10-23, Parts.kt NameLine): a bundle's
    // ai: " and N more.tar" (the bundle's name, lizard.h liz_bundle_name), else an extension of at most 10 characters, else nothing; the web's
    // ai: ui.mjs nameParts the same
    fun nameParts(name: String): Pair<String, String> {
        Regex("^(.+)( and \\d+ more\\.tar)$", RegexOption.DOT_MATCHES_ALL).find(name)?.let { return it.groupValues[1] to it.groupValues[2] }
        val dot = name.lastIndexOf('.')
        return if (dot > 0 && name.length - dot <= 10) name.substring(0, dot) to name.substring(dot) else name to ""
    }

    private const val NB = ' '

    // ai: "812 B", "7.4 MB", "31 MB": the unit chosen after rounding, so 999,500 B reads "1.0 MB" (ui.mjs bytes)
    fun bytes(n: Long): String {
        if (n < 1000) return "$n${NB}B"
        val (v, u) = when { n < 999_500 -> n / 1e3 to "KB"; n < 999_500_000 -> n / 1e6 to "MB"; else -> n / 1e9 to "GB" }
        return "${at(v)}$NB$u"
    }
    private fun at(v: Double) = if (v < 9.95) String.format(Locale.ROOT, "%.1f", v) else v.roundToInt().toString()

    // ai: "6.3 of 12.9 MB": the part in the unit bytes() gives the whole (recv.mjs partOf; the apps' lab readouts)
    fun partOf(n: Double, whole: Long): String {
        val all = bytes(whole)
        val unit = all.substringAfter(NB)
        val v = n / when (unit) { "KB" -> 1e3; "MB" -> 1e6; "GB" -> 1e9; else -> 1.0 }
        return "${if (unit == "B") v.roundToInt().toString() else at(v)} of $all"
    }

    // ai: "640 KB/s", "1.57 MB/s" (ui.mjs rate)
    fun rate(kbs: Double): String = if (kbs < 999.5) "${kbs.roundToInt()}${NB}KB/s" else "${String.format(Locale.ROOT, "%.2f", kbs / 1000)}${NB}MB/s"

    // ai: a time left, "4 s", "2 min" from 100 s (ui.mjs left), the value of a Time left row
    fun left(secs: Double): String {
        val s = maxOf(1, ceil(secs).toInt())
        return if (s < 100) "$s${NB}s" else "${(s / 60.0).roundToInt()}${NB}min"
    }

    enum class Tone { Plain, Good, Bad }

    // ai: What the column shows of a transfer, as elements (2026-11-07; a sentence of state and figures before, "Receiving
    // ai: x" over "49%, 147 of 300 KB, 2 s left"): text the name shown, or an error (Tone.Bad), "" for nothing; name the
    // ai: file's (null for the test stream, test); frac the meter (null hides it) and pct its percentage at the head's end;
    // ai: rows its facts, a label and a value each ("" a value not yet known, its row kept); size a received file's own (its
    // ai: size, or a bundle's count of files) and files how many it holds (a bundle's, else 1; 0 none in), for Receive.kt's card
    // ai: spin (2026-11-14): the file's work after the light, the head's spinner in the percentage's place
    // ai: (Details.spinning) and the rail's DecodingSquare in the percentage square's, this its figure: every source block in hand
    // ai: and the solves finishing, the source blocks verified of all ("52/64"); then the filing, the share saved ("50%",
    // ai: 2026-11-15), or the source blocks again where the app counts none
    data class Line(val text: String, val tone: Tone = Tone.Plain, val frac: Double? = null, val pct: String = "",
                    val name: String? = null, val test: Boolean = false, val rows: List<Pair<String, String>> = emptyList(),
                    val size: String = "", val files: Int = 0, val spin: String? = null)

    // ai: A filing's progress as the app counts it (2026-11-15, Android's Received.kt): the bytes read into Downloads of
    // ai: all (a packed file's unpacked bytes, a tar's whole stream) and the folder there ("" Downloads itself)
    data class Saving(val done: Long, val total: Long, val folder: String)

    // ai: What the native receiver says (its stats JSON: liblizard/core/rx/receiver.h stats) that the screen reads.
    data class Rx(
        val state: String = "", val error: String = "", val goodputKBs: Double = 0.0, val foundShare: Double = 0.0,
        val bandVersion: Int = 0, val hasFile: Boolean = false, val name: String = "a file",
        // ai: received: the file's bytes in (a verified source block's all, another's blocks in hand to its length)
        val size: Long = 0, val received: Long = 0, val verified: Boolean = false,
        // ai: the transfer's own seconds, its first data block to its last source block verified (the receiver's clock,
        // ai: XferProgress.secs, 2026-10-10; the screen's poll clock until then carried one file's start into the next)
        val secs: Double = 0.0,
        // ai: the file's source blocks, those verified, and inHand: every source block verified or its solve under way, the list checked
        // ai: (XferProgress.inHand, 2026-11-14): the light's part over
        val sourceBlocks: Int = 0, val sourceBlocksVerified: Int = 0, val inHand: Boolean = false,
    )

    // ai: One state at a time, the first that holds, as recv.mjs showState: error, starting, getting ready (no answer
    // ai: from the receiver yet), receiving, received, camera off, the test stream, or looking (a word read with no file
    // ai: yet says "Looking" too since 2026-10-05: the receiver's "found" is its last word read, which stays once read, so
    // ai: "Found the code, waiting for the file" stood after the code had left the view). on: the camera runs; ready: the receiver has planned (its state past "starting").
    // ai: no answer from the receiver yet: the line's "Getting ready", and the preview's cover with its spinner (Receive.kt)
    fun gettingReady(on: Boolean, starting: Boolean, loading: Boolean, rx: Rx) =
        starting || loading || (on && (rx.state.isEmpty() || rx.state == "starting" || rx.state == "loading"))
    // ai: how much of the file is in: the meter, the figures' percentage and the rail's (Parts.kt PctSquare)
    fun fraction(rx: Rx): Double = if (rx.size > 0) (rx.received.toDouble() / rx.size).coerceIn(0.0, 1.0) else 0.0
    // ai: files: a received bundle's count once it is unpacked (2026-10-16), named in the received line; filed: the
    // ai: received file listed (in Downloads, or kept where Downloads refused it) or a note saying why not, the apps' own
    // ai: (2026-11-14: until then the spinner holds, Saving)
    fun line(on: Boolean, starting: Boolean, loading: Boolean, error: String?, rx: Rx, files: Int = 0, filed: Boolean = true,
             saving: Saving? = null): Line = when {
        error != null -> Line(error, Tone.Bad)
        // ai: nothing while the camera starts or the receiver has not answered: the preview's cover says "Getting ready"
        // ai: with its spinner (Receive.kt); "Starting the camera" and "Getting ready" stood beside it until 2026-11-02
        starting || gettingReady(on, false, loading, rx) -> Line("")
        rx.state == "error" -> Line("Reading stopped", Tone.Bad)
        // ai: the test stream first while the camera reads it (2026-10-05): it takes over from a file received or in
        // ai: progress, which shows again once the camera is back on its frames (receiver.cpp's state the same)
        on && rx.state == "test" -> Line("Test stream", test = true, rows = listOf("Speed" to rate(rx.goodputKBs)))
        // ai: every source block in hand, the solves finishing (2026-11-14): with the camera on or after its stop, which leaves the
        // ai: receiver solving; the head's spinner, the meter full, Decoding in Time left's place, no speed (the camera's
        // ai: part over)
        rx.hasFile && !rx.verified && rx.inHand -> Line(rx.name, frac = 1.0, name = rx.name, spin = "${rx.sourceBlocksVerified}/${rx.sourceBlocks}",
            rows = listOf("Received" to bytes(rx.received), "Size" to bytes(rx.size), "Decoding" to "${rx.sourceBlocksVerified} of ${rx.sourceBlocks}", "Speed" to ""))
        rx.hasFile && !rx.verified && on -> {
            val frac = fraction(rx)
            val now = rx.goodputKBs
            Line(rx.name, frac = frac, pct = "${floor(100 * frac).toInt()}%", name = rx.name, rows = listOf(
                "Received" to bytes(rx.received), "Size" to bytes(rx.size),
                "Time left" to (if (now > 0) left((rx.size - rx.received) / (now * 1000)) else ""), "Speed" to (if (now > 0) rate(now) else "")))
        }
        // ai: verified, not yet filed (2026-11-14): the session's take and the app's placing into Downloads, seconds for a
        // ai: large bundle: the spinner and the full meter held until the received card's check. Where the app counts its
        // ai: placing (saving, 2026-11-15, the phone's: one pass from the take's file into Downloads), Saving the bytes in
        // ai: of all, To the folder, the rail the share; else Saving's row blank (the desktop's, which unpacks first)
        rx.hasFile && rx.verified && !filed ->
            if (saving != null && saving.total > 0) {
                val share = floor(100.0 * saving.done.coerceIn(0, saving.total) / saving.total).toInt()
                Line(rx.name, frac = 1.0, name = rx.name, spin = "$share%", rows = listOf("Received" to bytes(rx.size),
                    "Saving" to partOf(saving.done.toDouble(), saving.total),
                    "To" to (if (saving.folder.isEmpty()) "Downloads" else "Downloads/${saving.folder}"), "Speed" to ""))
            } else Line(rx.name, frac = 1.0, name = rx.name, spin = "${rx.sourceBlocks}/${rx.sourceBlocks}",
                rows = listOf("Received" to bytes(rx.size), "Size" to bytes(rx.size), "Saving" to "", "Speed" to ""))
        rx.hasFile && rx.verified -> {
            // ai: the file's facts once in: its size, a bundle's files, the transfer's own time and speed (the column's
            // ai: block with Show statistics on, Receive.kt; the card says it arrived)
            Line(rx.name, Tone.Good, frac = 1.0, pct = "100%", name = rx.name, rows = buildList {
                    add("Size" to bytes(rx.size))
                    if (files > 1) add("Files" to "$files")
                    if (rx.secs >= 0.05) add("Time" to "${String.format(Locale.ROOT, "%.1f", rx.secs)}${NB}s")
                    received(rx).let { if (it.isNotEmpty()) add("Speed" to it) }
                },
                size = if (files > 0) "$files ${if (files == 1) "file" else "files"}" else bytes(rx.size), files = maxOf(files, 1))
        }
        // ai: nothing while the camera is off (2026-10-02); the screen draws no empty line
        !on -> Line("")
        // ai: nothing while looking (2026-10-05: "Looking for a code" until then; the rate under the buttons says it)
        else -> Line("")
    }

    // ai: A received file's speed (2026-10-10): the bytes the light carried over the transfer's own time, "3.17 MB/s". A file in under a second ends before the
    // ai: receiver's one-second window closes, so the live rate never showed it. None where the time reads 0.0 s (a file
    // ai: inside a frame or two).
    private fun received(rx: Rx): String {
        return if (rx.secs >= 0.05 && rx.size > 0) rate(rx.size / rx.secs / 1000) else ""
    }

    // ai: The lab line (Developer Tools): the last second's rate, the registered share and, while a word is read, the format,
    // ai: the web's #lab ("1571 KB/s, 97% registered, 480 sub-channels", or "no code yet").
    fun lab(on: Boolean, rx: Rx): String {
        if (!on) return ""
        if (rx.foundShare <= 0 && rx.goodputKBs <= 0) return "no code yet"
        val named = if (rx.bandVersion > 0 && rx.state != "looking") ", ${Ladder.STEP * rx.bandVersion} sub-channels" else ""
        return "${rx.goodputKBs.roundToInt()}${NB}KB/s, ${(100 * rx.foundShare).roundToInt()}% registered$named"
    }
}
