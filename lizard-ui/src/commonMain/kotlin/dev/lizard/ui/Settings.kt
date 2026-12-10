package dev.lizard.ui

import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt

// ai: A fold's content as an app describes it (2026-10-31): each setting what it shows and what a change does, the app
// ai: deciding which there are and their order (a camera's own controls, a platform's own fields), the shared screens
// ai: drawing them in the fields' rhythm (Fields).
sealed interface Setting

// ai: How a setting is drawn (2026-11-09): a few fixed choices as chips, a spectrum of many as a slider; no menus since
// ai: 2026-11-27 (no menus): the camera's list chips, a webcam's
// ai: resolutions a slider over its sizes

// ai: a choice among a few as chips under its title (Chips: Send's FPS with VSync on, Ring, Codes, GPU acceleration
// ai: (Encoder until 2026-11-16), VSync, and Control's Test stream (Developer Tools' Payload until 2026-11-19), Source,
// ai: Export and Hide codes; Receive's GPU acceleration (Decoder until 2026-11-16) and the phone's Decode on, Crop (1:1,
// ai: 2:1; named Codes, 1 and 2, from 2026-11-09 to 11-13), Format, Phase lock, Frame rate, Save replays; Show
// ai: statistics on both; the phone's Resolution and Compression; the Camera since 2026-11-27, a menu before); `enabledFor`
// ai: greys a choice the device does not offer; `onShow` runs as the chips are first drawn (the desktop's Camera: its
// ai: list read then, as the menu read it as it opened)
class ChipChoice<T>(val title: String, val value: T, val options: List<Pair<T, String>>, val enabled: Boolean = true,
                    val enabledFor: (T) -> Boolean = { true }, val onShow: () -> Unit = {}, val choose: (T) -> Unit) : Setting

// ai: a slider (Bar) under its title and the value as it reads: each value while dragged, `done` at the release
class Slide(val title: String, val label: String, val value: Float, val range: ClosedFloatingPointRange<Float>, val steps: Int,
            val done: (() -> Unit)? = null, val enabled: Boolean = true, val choose: (Float) -> Unit) : Setting

// ai: a line of text (TextInput), done at Enter or as the focus leaves it changed
class Typed(val title: String, val value: String, val placeholder: String, val enabled: Boolean = true, val done: (String) -> Unit) : Setting

// ai: a field of lines (the PC link's: its state on the right, its lines muted under it, one action under them)
class Lines(val title: String, val value: String, val lines: List<String>, val act: Act? = null) : Setting

// ai: the lab's text (CodeBlock); a button across the fold (a run's Download, Show in folder)
class Code(val text: String, val size: Int = 13) : Setting
class Press(val act: Act, val enabled: Boolean = true) : Setting

// ai: Grey, never hide (2026-11-18): a setting that does not apply now (one another choice turns on: Export's Laps,
// ai: Maximum size and Hide codes while it is off, what a stream fixes while it plays, Spacing with one code, Batch
// ai: size on the CPU decoder, Replay size with Save replays off, a fixed camera's mode) keeps its row, greyed at the
// ai: value it holds, so nothing jumps as choices change; hidden only where a row would show nothing (a button with
// ai: nothing to act on, another device's field, an empty fold). The setting as it is, inert.
fun greyed(s: Setting): Setting = when (s) {
    is ChipChoice<*> -> greyedChips(s)
    is Slide -> Slide(s.title, s.label, s.value, s.range, s.steps, null, false) {}
    is Typed -> Typed(s.title, s.value, s.placeholder, false) {}
    is Press -> Press(s.act, false)
    is Band -> Band(greyed(s.fps), s.every, s.version, s.shares, false, null, s.density?.let { greyed(it) }) { _, _ -> }
    is Lines, is Code, is Colours -> s   // ai: (text; and the colours, which only say how a code is shown: live on any)
}
fun greyed(items: List<Setting>): List<Setting> = items.map(::greyed)
// ai: s as it is where `on`, else greyed
fun greyedUnless(on: Boolean, s: Setting): Setting = if (on) s else greyed(s)
private fun <T> greyedChips(c: ChipChoice<T>): Setting = ChipChoice(c.title, c.value, c.options, false, c.enabledFor) {}

// ai: The settings folds by topic (2026-11-12; one Settings fold a screen before; the inspector's tabs on 2026-11-27,
// ai: the folds again since 2026-11-28): each a fold's key and title in the column's order, before Experimental and
// ai: Developer Tools. Receive's: the camera (its choice, its mode, Phase lock, Crop
// ai: after Frame rate, its controls; Crop in a Code fold of its own, named Codes, until 2026-11-13), the decoder's performance
// ai: (GPU acceleration, Batch size, the phone's Decode on, PC link and Compression; titled Decoder until 2026-11-13),
// ai: the files (Largest file, in Performance since 2026-11-28). Send's: the code and its place on the screen (Ring, Codes,
// ai: then Size or the phone's Brightness, Spacing, Margin, Colours; a Layout fold of their own until 2026-11-13; Density
// ai: or Blocks its first row until 2026-11-28), its band (Density or Blocks, then FPS, a delay a code rate), its control
// ai: (controlSettings), the painter (GPU acceleration, VSync). The web pages the same (lizard-web) but where said. Send's
// ai: Refresh is the Band since 2026-11-27 (since 2026-11-28 Density over FPS over the band, then the Refresh boxes, a
// ai: delay typed a code rate: Band.kt Band, RefreshBoxes), its fold titled Band.
// ai: Receive's: Camera, Performance (Largest file at its end since 2026-11-28, as the size
// ai: bounds what the receiver holds; a Files fold of its own from 2026-11-15)
val RECV_FOLDS = listOf(FoldKey.RecvCamera to "Camera", FoldKey.RecvPerformance to "Performance")
// ai: Send's, in this order since 2026-11-28 (Code, Band, Control
// ai: before): Control, Band, Layout (the code's place: FoldKey.SendCode, titled Code until then), Performance
val SEND_FOLDS = listOf(FoldKey.SendControl to "Control", FoldKey.SendRefresh to "Band", FoldKey.SendCode to "Layout", FoldKey.SendPerformance to "Performance")

// ai: Send's Control fold (2026-11-18, both apps; named Stream that day before; the mockups
// ai: research/build/ui-proposal-2026-11-18-streams): Test stream, Off or On (2026-11-19; Developer Tools' Payload, File
// ai: or Test stream, before): On sends the test stream whatever else the fold says, every other row greyed at its
// ai: value; Source, Files (what is picked, painted as it goes) or Stream (a stream file played: frames
// ai: painted ahead, sender.h play); Export, Off or On (Start writes the frames into a stream file too: Laps of the
// ai: file's blocks, 1 to 5 in halves, 2.5 by default, its value the cycles and the file's size where known; Maximum
// ai: size; Hide codes, below). Export greyed while a stream plays or for the test stream (a stream is painted already;
// ai: the test stream has no cycle), Laps, Maximum size and Hide codes while Export is off, the whole fold but Hide
// ai: codes while a run goes (its settings are the run's).
const val CYCLES_MIN = 1.0
const val CYCLES_MAX = 5.0
const val CYCLES_DEFAULT = 2.5
fun cyclesOf(v: Double): Double = (Math.round(v.coerceIn(CYCLES_MIN, CYCLES_MAX) * 2) / 2.0)
fun cyclesText(v: Double): String = if (v % 1.0 == 0.0) "${v.toInt()}" else String.format(java.util.Locale.ROOT, "%.1f", v)

// ai: Maximum size (2026-11-18; named Largest file for an hour before): the
// ai: biggest file an export takes, by its own size as picked (before the default client's compression), Receive's
// ai: slider and stops (fileLimitSetting); an export of a larger one refused at Start ("File too large: 5 GB, over
// ai: the 1 GB limit"). EXPORT_GB_DEFAULT 1 GB: a stream holds about 90 bytes a byte of file at 2.5 cycles.
const val EXPORT_GB_DEFAULT = 1
fun exportTooLarge(fileBytes: Long, gb: Int): String? =
    if (gb != FILE_GB_NONE && fileBytes > fileLimitBytes(gb)) "File too large: ${dev.lizard.readout.Readout.bytes(fileBytes)}, over the ${fileGbText(gb)} limit" else null

// ai: Hide codes (2026-11-18, Display before; it saves the display's and the painter's work): On, an export
// ai: shows nothing, the painter running as fast as it goes; Off (the default) the frames shown are the frames written.
// ai: Greyed with Export off; live while an export runs (the sender's exportShow), every other setting of the fold
// ai: greyed then.
fun controlSettings(test: Boolean, source: String, export: Boolean, cycles: Double, size: String, limitGb: Int, hideCodes: Boolean, canExport: Boolean,
                   running: Boolean, chooseSource: (String) -> Unit, chooseExport: (Boolean) -> Unit,
                   chooseCycles: (Double) -> Unit, chooseLimit: (Int) -> Unit, chooseHideCodes: (Boolean) -> Unit): List<Setting> {
    val files = source != "stream"
    // ai: Export's rows (Laps, Maximum size, Hide codes) shown only while an export applies: Export On, Files the source,
    // ai: not the test stream (canExport false for it); hidden otherwise (2026-11-28; greyed at their values
    // ai: before, the rule's exception); Export itself greyed where it does not apply
    val exporting = files && canExport && export
    val rest = listOfNotNull(
        greyedUnless(!test, ChipChoice("Source", source, listOf("files" to "Files", "stream" to "Stream")) { chooseSource(it) }),
        greyedUnless(files && canExport, ChipChoice("Export", export, listOf(false to "Off", true to "On")) { chooseExport(it) }),
        if (exporting) Slide("Laps", cyclesText(cycles) + if (size.isNotEmpty()) " \u00b7 $size" else "", cycles.toFloat(),
            CYCLES_MIN.toFloat()..CYCLES_MAX.toFloat(), ((CYCLES_MAX - CYCLES_MIN) * 2).toInt() - 1) { v -> val l = cyclesOf(v.toDouble()); if (l != cycles) chooseCycles(l) } else null,
        if (exporting) fileLimitSetting(limitGb, "Maximum size") { chooseLimit(it) } else null)
    // ai: Hide codes live while a run goes (switched mid-export), the rest greyed then
    val hide = if (exporting) ChipChoice("Hide codes", hideCodes, listOf(false to "Off", true to "On")) { chooseHideCodes(it) } else null
    return (if (running) greyed(rest) else rest) + listOfNotNull(hide)
}

// ai: Test stream (Off, On), Developer Tools' since 2026-11-27 evening (Control's
// ai: first row from 2026-11-19; the web's Payload there already): on, the test stream goes whatever
// ai: Source says, Control's rows greyed at their values (controlSettings' `test`); greyed itself while a run goes
fun testStreamSetting(test: Boolean, running: Boolean, choose: (Boolean) -> Unit): Setting =
    greyedUnless(!running, ChipChoice("Test stream", test, listOf(false to "Off", true to "On")) { choose(it) })

// ai: each fold of `order` that the app gives a setting, open as `folds` keeps it
@Composable
fun SettingFolds(folds: Folds, order: List<Pair<FoldKey, String>>, settings: Map<FoldKey, List<Setting>>) {
    for ((k, title) in order) {
        val items = settings[k].orEmpty()
        if (items.isNotEmpty()) Fold(title, folds.open(k), { folds.toggle(k) }) { Settings(items) }
    }
}

// ai: The receivers' Phase lock (2026-11-08, both apps; the web's #lockRow the same row): On or Off where the camera
// ai: can delay a capture (the session's camera "lockBar" ""), else one greyed chip "Not supported"; above Frame rate. With it
// ai: on such a camera runs at most LOCK_FPS captures a second (session.h phaseLock), so Frame rate offers no more
// ai: (lockedRates); off, every rate the camera lists.
const val LOCK_FPS = 60.0

fun phaseLockSetting(on: Boolean, supported: Boolean, choose: (Boolean) -> Unit): Setting =
    if (supported) ChipChoice("Phase lock", on, listOf(true to "On", false to "Off")) { choose(it) }
    else ChipChoice("Phase lock", 1, listOf(0 to "Not supported"), enabled = false) {}  // ai: none chosen: the chip greyed

// ai: Save replays' Replay size (2026-11-09, both apps; the session's replayBytes): a run's cap, the raw bytes of the
// ai: frames it keeps (the newest that fit, the earliest dropped as new ones come), a slider from REPLAY_MB_MIN to
// ai: REPLAY_MB_MAX in REPLAY_MB_STEP; the apps show it while Save replays is on. MB are MiB, as the session counts.
const val REPLAY_MB_MIN = 256
const val REPLAY_MB_MAX = 8192
const val REPLAY_MB_STEP = 256
const val REPLAY_MB_DEFAULT = 1024

fun replayMb(v: Int): Int = (v.coerceIn(REPLAY_MB_MIN, REPLAY_MB_MAX) + REPLAY_MB_STEP / 2) / REPLAY_MB_STEP * REPLAY_MB_STEP

// ai: 256 MB, 512 MB, 768 MB, 1 GB, 1.25 GB ... 8 GB
fun replaySizeText(mb: Int): String = if (mb < 1024) "$mb MB"
    else "${mb / 1024}" + when (mb % 1024) { 256 -> ".25"; 512 -> ".5"; 768 -> ".75"; else -> "" } + " GB"

// ai: Send's Seed (Developer Tools, both apps, 2026-11-14): a file's schedule drawn from it (lizard.h liz_sender_seed:
// ai: each source block's first symbol, each round's order of the source blocks, each frame's shuffle), so a send can be repeated;
// ai: empty, a random one each send. Kept as typed: seedText takes what is a seed or empty and refuses the rest (null);
// ai: seedOf reads it, an unsigned 32-bit value carried in an Int, null for none.
fun seedSetting(text: String, choose: (String) -> Unit): Setting = Typed("Seed", text, "Random") { t -> seedText(t)?.let(choose) }
fun seedText(t: String): String? = t.trim().let { v -> if (v.isEmpty() || v.toUIntOrNull() != null) v else null }
fun seedOf(text: String): Int? = text.trim().toUIntOrNull()?.toInt()

// ai: Receive's Largest file (2026-11-15, both apps, the Files fold; session.h fileLimit): a transfer whose file is over it is
// ai: refused at its session header, the camera stopped, the popup saying so. GB of 10^9 bytes, as the apps' figures; the stops a
// ai: slider's, FILE_GB_NONE (0) the last, "No limit" (the format's own, 65,535 source blocks of 16 MiB); 50 GB by default.
const val FILE_GB_NONE = 0
const val FILE_GB_DEFAULT = 50
val FILE_GB_STOPS = listOf(1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, FILE_GB_NONE)
// ai: a kept value held to a stop (one that is none of them: the default)
fun fileGb(v: Int): Int = if (v in FILE_GB_STOPS) v else FILE_GB_DEFAULT
fun fileGbText(gb: Int): String = when (gb) { FILE_GB_NONE -> "No limit"; 1000 -> "1 TB"; else -> "$gb GB" }
// ai: the bytes the session takes (0 none)
fun fileLimitBytes(gb: Int): Long = gb.toLong() * 1_000_000_000L
fun fileLimitSetting(gb: Int, title: String = "Largest file", choose: (Int) -> Unit): Setting {
    val at = FILE_GB_STOPS.indexOf(fileGb(gb))
    return Slide(title, fileGbText(fileGb(gb)), at.toFloat(), 0f..(FILE_GB_STOPS.size - 1).toFloat(), FILE_GB_STOPS.size - 2) { v ->
        val g = FILE_GB_STOPS[v.roundToInt().coerceIn(0, FILE_GB_STOPS.size - 1)]
        if (g != gb) choose(g)
    }
}

fun replaySizeSetting(mb: Int, choose: (Int) -> Unit): Setting =
    Slide("Replay size", replaySizeText(mb), mb.toFloat(), REPLAY_MB_MIN.toFloat()..REPLAY_MB_MAX.toFloat(),
        (REPLAY_MB_MAX - REPLAY_MB_MIN) / REPLAY_MB_STEP - 1) { v -> val m = replayMb(v.roundToInt()); if (m != mb) choose(m) }

// ai: the bytes the session takes for Replay size's MB
fun replayBytes(mb: Int): Long = replayMb(mb).toLong() shl 20

// ai: Send's Refresh (2026-11-17; Rate refresh of 2026-11-12 before, a slider a code rate, 1 to 4): FPS sets the clock,
// ai: and each group's delay is the pictures between its blocks' new ids, a whole number 1 (every picture, the default) to
// ai: REFRESH_MAX (liblizard/core/tx/sender.h Sender::setRefresh), so a group's rate is FPS over a whole number. A group a
// ai: code rate from the picture's inside out (REFRESH_GROUPS): 8-PSK 4/5, 8-PSK 2/3, 6/7, 3/4, 2/3, 1/2, each its own
// ai: delay (the 8-PSK tier's since 2026-11-26, the two 8-PSK tiers' since 2026-11-27; 2026-11-22: the
// ai: pilots apart from the blocks, so no rate carries them; 6/7 and 3/4 tied on one slider from 2026-11-17, their tails
// ai: the phase lock's). A box a group under its column of the Band (Band.kt RefreshBoxes, 2026-11-28; a region of a dragged
// ai: Refresh band from 2026-11-27, a fader, and a slider in the Refresh fold, before), each value applied as it is taken (the sender takes it from its next frame, no configure); kept as the sender's six, "e,g,a,b,c,d" (refreshText, refreshOf; a kept five
// ai: from before the 8-PSK 4/5 tier the other five's, a kept four the QPSK rates', the missing 8-PSK tiers' 1), as the
// ai: sender's stats carry them.
const val REFRESH_MAX = 30   // ai: the library's (liblizard/include/lizard.h LIZ_REFRESH_MAX), the word's largest delay
val REFRESH_GROUPS = listOf("8-PSK 4/5", "8-PSK 2/3", "6/7", "3/4", "2/3", "1/2")   // ai: a region a code rate, its index the rate's

// ai: a kept text to the six delays: a missing or unreadable one 1, each held to 1..REFRESH_MAX; fewer values (kept
// ai: before the 8-PSK tiers: five, four) the inner tiers' missing, each 1
fun refreshOf(text: String?): IntArray {
    val v0 = text?.split(',')?.map { it.trim().toIntOrNull() }
    val v = if (v0 != null && v0.size in 4 until REFRESH_GROUPS.size) List<Int?>(REFRESH_GROUPS.size - v0.size) { 1 } + v0 else v0
    return IntArray(REFRESH_GROUPS.size) { r -> (v?.getOrNull(r) ?: 1).coerceIn(1, REFRESH_MAX) }
}

fun refreshText(every: IntArray): String = every.joinToString(",")

// ai: A sender's own shares (2026-11-27, the Band's hints): six thousandths of the slots (tenths of a percent), 8-PSK 4/5
// ai: to 1/2, each as typed (a set past or short of 1000 in all kept as typed, mid-edit: a send takes six making
// ai: 1000, sharesWhole), kept as their percents "a,b,c,d,e,f" ("39.5"; whole percents as kept before read the
// ai: same); null (none kept, or a text that is not six such) the default senders' layout. The sender takes them as
// ai: they are (core/tx/sender.h TxFormat shares, lizard_tiers_shares).
fun sharesOf(text: String?): IntArray? {
    val v = text?.split(',')?.map { hintOf(it) ?: return null } ?: return null
    return if (v.size == 6 && v.sum() > 0) v.toIntArray() else null
}
fun sharesText(p: IntArray?): String = p?.joinToString(",") { hintText(it) }.orEmpty()
// ai: a hint (thousandths) as its percent: whole, or one decimal ("39", "39.5")
fun hintText(t: Int): String = if (t % 10 == 0) "${t / 10}" else "${t / 10}.${t % 10}"
// ai: a percent typed (any decimals, a comma for the point, a "%" after it) to thousandths, kept to tenths (half up);
// ai: null for no number from 0 to under 1000 (a hint's three digits; 100 at most until 2026-11-28)
fun hintOf(text: String): Int? {
    val d = text.trim().removeSuffix("%").trim().replace(',', '.').toDoubleOrNull() ?: return null
    return if (d.isNaN() || d < 0.0 || d >= 1000.0) null else kotlin.math.floor(d * 10 + 0.5).toInt()
}

// ai: Receive's Focus (2026-11-16, both apps' Camera fold, after Zoom; the camera's "focus" control, the session's set
// ai: and cameras.json): Auto first, the camera's own autofocus and the default (the session turns it on at each open
// ai: where no focus is kept: the phone's continuous autofocus on the code, a UVC camera's focus_automatic_continuous),
// ai: then the lens by hand over the camera's range in FOCUS_STEPS steps, low to high: a phone's focus distance in
// ai: dioptres (0 infinity) shown as a distance, a PC camera's focus in its own units as they are (a UVC camera's
// ai: focus_absolute; which end is near is the camera's). Moved live. A camera with no automatic focus starts at its low end.
const val FOCUS_STEPS = 100

fun focusSetting(lo: Double, hi: Double, value: Double?, canAuto: Boolean, dioptres: Boolean, choose: (Double?) -> Unit): Setting {
    val span = maxOf(hi - lo, 1e-9)
    val first = if (canAuto) 1 else 0
    val v = value ?: if (canAuto) null else lo
    val x = if (v == null) 0 else first + ((v.coerceIn(lo, hi) - lo) / span * (FOCUS_STEPS - first)).roundToInt()
    val label = when {
        v == null -> "Auto"
        !dioptres -> String.format(java.util.Locale.ROOT, "%.0f", v)
        v <= 0.005 -> "Infinity"
        v <= 1.0 -> String.format(java.util.Locale.ROOT, "%.1f m", 1 / v)
        else -> String.format(java.util.Locale.ROOT, "%.0f cm", 100 / v)
    }
    return Slide("Focus", label, x.toFloat(), 0f..FOCUS_STEPS.toFloat(), FOCUS_STEPS - 1) { f ->
        val k = f.roundToInt()
        choose(if (k < first) null else lo + span * (k - first) / (FOCUS_STEPS - first))
    }
}

// ai: the rates Frame rate offers: none past LOCK_FPS while a camera that can lock has the lock on
fun lockedRates(rates: List<Double>, locks: Boolean): List<Double> = if (locks) rates.filter { it <= LOCK_FPS * 1.005 } else rates

@Composable
fun Settings(items: List<Setting>) = Fields { for (s in items) SettingView(s) }

@Composable
internal fun ColumnScope.SettingView(s: Setting) {
    when (s) {
        is ChipChoice<*> -> ChipsView(s)
        is Slide -> Field(s.title, s.label, s.enabled) { Bar(s.value, s.range, s.steps, s.done, s.enabled, s.choose) }
        is Typed -> Field(s.title, enabled = s.enabled) { TextInput(s.value, s.placeholder, s.enabled, s.done) }
        is Lines -> Field(s.title, s.value) {
            for (l in s.lines) Text(l, style = MaterialTheme.typography.bodyMedium, color = Muted)
            s.act?.let { a -> Btn(a.label, modifier = Modifier.fillMaxWidth().padding(top = 8.dp)) { a.run() } }
        }
        is Code -> CodeBlock(s.text, s.size)
        is Press -> Btn(s.act.label, enabled = s.enabled, modifier = Modifier.fillMaxWidth()) { s.act.run() }
        is Colours -> ColoursView(s)
        is Band -> BandView(s)
    }
}

@Composable
private fun <T> ChipsView(c: ChipChoice<T>) = Field(c.title, enabled = c.enabled) {
    LaunchedEffect(Unit) { c.onShow() }
    Chips { for ((k, label) in c.options) Chip(label, k == c.value, c.enabled && c.enabledFor(k)) { if (k != c.value) c.choose(k) } }
}

// ai: A slider whose leftmost step is auto (2026-10-05): the setting `value` (0 auto), `shown` what auto takes now (0
// ai: while unknown), `range` the values by hand; its value "Auto, <text>" while what auto takes is known (`auto` names
// ai: the leftmost step: the phone's Brightness "System")
fun autoSlide(title: String, value: Int, shown: Int, range: IntRange, text: (Int) -> String, done: (() -> Unit)?, auto: String = "Auto",
              choose: (Int) -> Unit): Slide {
    val isAuto = value == 0
    val b = if (isAuto) shown else value
    val lo = range.first - 1
    return Slide(title, if (isAuto) (if (b > 0) "$auto, ${text(b)}" else auto) else text(b), (if (isAuto) lo else value).toFloat(),
        lo.toFloat()..range.last.toFloat(), range.last - lo - 1, done) { val v = it.roundToInt(); choose(if (v < range.first) 0 else v) }
}
