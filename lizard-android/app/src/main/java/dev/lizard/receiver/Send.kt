package dev.lizard.receiver

import dev.lizard.lib.Ladder
import dev.lizard.readout.Readout
import android.content.Context
import androidx.compose.ui.unit.Dp
import androidx.compose.material3.Icon
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.text.style.TextAlign
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.os.Build
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import dev.lizard.lib.Bundle
import dev.lizard.lib.Stoppable
import dev.lizard.lib.Stopped
import dev.lizard.lib.TarEntry
import android.util.Log
import android.view.Choreographer
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.WindowManager
import androidx.annotation.RequiresApi
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import org.json.JSONObject
import java.io.File
import kotlin.concurrent.thread
import kotlin.math.floor
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.roundToInt
import java.util.Locale
import dev.lizard.ui.*
import androidx.compose.ui.unit.DpSize

// ai: Send (2026-10-01): the web sender's job on the phone, the C on the CPU or the GPU painting (`painter` below;
// ai: liblizard/core/tx/sender.h). A file chosen here or shared to LIZARD from another app is copied into the cache and
// ai: mapped by the sender; the
// ai: format is Code's Blocks (a version, 30 unless chosen) in its Ring (the 128 unless chosen), at Settings'
// ai: FPS (60 unless set; until 2026-10-02 "Receiving with" named it, the app 60, a browser 24); frames go onto a
// ai: SurfaceView at that pace (a Choreographer callback each vsync posting the next painted frame when one is due; the
// ai: surface asks the display for that rate, the switch always made), the screen kept on, at the Brightness set (the phone's own unless moved), its
// ai: bars hidden. The test stream is Control's (Test stream; Developer Tools' Payload until 2026-11-19). Vsync-locked since 2026-10-02: on
// ai: Android 13 and up each frame is due by its frame timeline's expected presentation time and posted for that vsync
// ai: (jni.cpp GpuRing, Ring), not into the window's queue at whatever refresh it is latched for; below 13, and for the
// ai: rest of a send where the device or the surface refuses that present (toWindowQueue), the window's queue.
class SendState(private val a: MainActivity) {
    sealed interface Phase { data object Idle : Phase; data object Preparing : Phase; data object On : Phase; data class Error(val why: String) : Phase }
    data class Stats(val label: String = "", val shownFps: Double = 0.0, val offeredKBs: Double = 0.0, val paintMs: Double = 0.0, val pass: Double = 0.0,
                     val painter: String = "", val gpuWhy: String = "",
                     // ai: the GPU ring's tally over the last second (2026-10-07, jni.cpp txPostStats): posted, held by
                     // ai: vsyncs, late, behind, buffers filled of the ring's
                     val gpuRing: Boolean = false, val posted: Long = 0, val held: String = "", val late: Long = 0, val behind: Long = 0, val filled: Int = 0, val slots: Int = 0,
                     // ai: the blocks a code carries (2026-10-07); cycle: a pass's data blocks (Pass time, 2026-11-07);
                     // ai: fresh: the share of a frame's blocks new in each frame under Refresh (2026-11-12)
                     val blocks: Int = 0, val cycle: Double = 0.0, val fresh: Double = 1.0,
                     val seed: Long = -1)   // ai: the file's schedule's seed (2026-11-14), -1 none (the test stream)

    private val prefs = a.getSharedPreferences("lizard", Context.MODE_PRIVATE)
    // ai: What Start sends (2026-10-16): one file as itself, or several files or a folder as one tar
    // ai: (liblizard/kotlin/Lib.kt Bundle, the C's, the web sender's rule); `reading` while a pick wanted is walked and sized or
    // ai: the bundle is made
    var choice by mutableStateOf<Bundle?>(null)
    var reading by mutableStateOf(false)
    var name by mutableStateOf("")
    var size by mutableStateOf(0L)
    val ready get() = choice != null && !reading
    // ai: The transfer made at Start (2026-11-01; at the pick and again at each stop from 2026-10-19, every source block
    // ai: compressed for picks never sent): the file copied (or the bundle's tar written) into the cache and packed where
    // ai: that pays (txCreate, liblizard/core/tx/pack.h) on a thread of its own, the line "Preparing" meanwhile.
    // ai: compressed: the bytes the transfer carries (the packed file's, else the file's), 0 until a run makes it, kept
    // ai: through the run and after it until the choice changes.
    var compressed by mutableStateOf(0L)
    private var made = 0L                 // ai: the transfer made for the choice, not yet sending (0: none)
    private var madeFile: File? = null    // ai: the cache file it maps
    private var runFile: File? = null     // ai: the one the run's transfer maps
    @Volatile private var making = 0      // ai: the make under way's number: a newer make or pick orphans it (its copy's write reads it)
    private var makingNow = false
    private var startWhenMade = false     // ai: Start pressed while the transfer was being made
    // ai: Control's Test stream (2026-11-19, kept as "sendTest"; Developer Tools' Payload before, off at every start): on,
    // ai: the test stream goes whatever Source says; a pick or a stream opened turns it off
    var test by mutableStateOf(prefs.getBoolean("sendTest", false))
    fun chooseTest(on: Boolean) { test = on; prefs.edit().putBoolean("sendTest", on).apply() }
    // ai: Send's Control fold (2026-11-18, lizard-ui controlSettings, the desktop's alike): Source, files (the picks, painted
    // ai: as they go) or stream (a stream file played: its document chosen in the code's box or opened with LIZARD from
    // ai: another app, MainActivity.handle, read in place through /proc/self/fd, never copied); Export (Start writes the
    // ai: frames into a stream file too, in the cache, copied to Downloads under a free name when whole), Laps,
    // ai: Hide codes (On: no screen, the frames made as fast as the painter goes, the run ending with the file). Kept
    // ai: ("sendSource", "sendExport", "sendLaps", "sendHideCodes"). exportNow: the run's export as the sender says it,
    // ai: kept after the run until the next Start or change, so its block says where the file went.
    class StreamPick(val uri: Uri, val name: String, val size: Long, val pfd: ParcelFileDescriptor, val meta: StreamMeta) {
        val path get() = "/proc/self/fd/${pfd.fd}"
    }
    var source by mutableStateOf(if (prefs.getString("sendSource", "files") == "stream") "stream" else "files")
    var stream by mutableStateOf<StreamPick?>(null)
    var export by mutableStateOf(prefs.getBoolean("sendExport", false))
    var cycles by mutableStateOf(cyclesOf(prefs.getFloat("sendLaps", CYCLES_DEFAULT.toFloat()).toDouble()))
    var hideCodes by mutableStateOf(prefs.getBoolean("sendHideCodes", false))
    // ai: Largest file an export takes, GB ("sendExportLimit"; lizard-ui EXPORT_GB_DEFAULT unless set)
    var exportLimit by mutableStateOf(fileGb(prefs.getInt("sendExportLimit", EXPORT_GB_DEFAULT)))
    fun chooseExportLimit(gb: Int) { exportLimit = fileGb(gb); prefs.edit().putInt("sendExportLimit", exportLimit).apply() }
    var exportNow by mutableStateOf<JSONObject?>(null)
    var exportFolder by mutableStateOf("")   // ai: where the finished file went ("Download"), "" until copied
    private var exportFile: File? = null
    private var runPlay = false     // ai: the run plays `stream`
    private var runExport = false   // ai: the run exports
    private var runDisplay = true   // ai: the run shows its frames
    private val sendingNow get() = phase == Phase.On || phase == Phase.Preparing
    // ai: the run exports with no screen: no surface, nothing posted, its state polled (exportPoll)
    val blind get() = sendingNow && runExport && !runDisplay
    val canExport get() = source != "stream" && !test
    // ai: a stream file is what plays: Source Stream with the test stream off
    val playing get() = source == "stream" && !test
    // ai: the stream the box is shaped for and a run plays: Source Stream's
    private val playMeta get() = if (playing) stream?.meta else null
    fun chooseSource(v: String) { if (sendingNow) stop(); source = if (v == "stream") "stream" else "files"; prefs.edit().putString("sendSource", source).apply(); exportNow = null }
    fun chooseExport(on: Boolean) { export = on; prefs.edit().putBoolean("sendExport", on).apply(); exportNow = null }
    fun chooseCycles(v: Double) { cycles = cyclesOf(v); prefs.edit().putFloat("sendLaps", cycles.toFloat()).apply() }
    // ai: Hide codes (lizard-ui controlSettings): kept ("sendHideCodes"), and mid-export the screen turned off or on at once
    // ai: (txExportShow: the sender's intake switched, the export going on): off, the posting stopped first, the screen's
    // ai: bars back and its state polled; on, the sender switched first, then the posting begun as at a Start
    fun chooseHideCodes(on: Boolean) {
        hideCodes = on; prefs.edit().putBoolean("sendHideCodes", on).apply()
        if (!sendingNow || !runExport || runDisplay == !on) return
        if (exportFile == null || exportNow?.optBoolean("done") == true) { runDisplay = !on; return }
        if (on) {
            Choreographer.getInstance().removeFrameCallback(frame)
            if (Build.VERSION.SDK_INT >= 33) Choreographer.getInstance().removeVsyncCallback(vsync)
            screenFor(false)
            a.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
        val e = Native.txExportShow(h, !on)
        if (e.isNotEmpty()) { stop(); phase = Phase.Error("Export failed: $e"); return }
        runDisplay = !on
        if (on) { a.main.removeCallbacks(exportPoll); a.main.post(exportPoll); return }
        a.main.removeCallbacks(exportPoll)
        shown = false
        vsynced = Build.VERSION.SDK_INT >= 33
        screenFor(true)
        reconfigure()
        due = 0; lastStats = 0; lastTimeline = 0; vsyncNs = 0
        if (vsynced && Build.VERSION.SDK_INT >= 33) Choreographer.getInstance().postVsyncCallback(vsync)
        else Choreographer.getInstance().postFrameCallback(frame)
    }
    // ai: a document as a stream: its descriptor kept open for the run (the native reader opens /proc/self/fd/<n> on each
    // ai: of its threads), its meta.json read; false (the descriptor closed) where it is not one. quiet: no error said (a
    // ai: replay opened from another app goes to Receive)
    fun openStream(u: Uri, quiet: Boolean = false): Boolean {
        val pfd = runCatching { a.contentResolver.openFileDescriptor(u, "r") }.getOrNull()
        val meta = pfd?.let { p -> runCatching { JSONObject(Native.lizardInfo("/proc/self/fd/${p.fd}")) }.getOrNull() }
            ?.takeIf { it.optString("kind") == "stream" }?.optJSONObject("meta")?.let { streamMetaOf(parse(it.toString())) }
        if (pfd == null || meta == null) {
            pfd?.close()
            if (!quiet) phase = Phase.Error("Not a stream: ${nameOf(u)}${if (nameOf(u).endsWith(".lizard", true)) " is a replay (Receive's Upload decodes it)" else ""}")
            return false
        }
        if (sendingNow) stop()
        if (phase is Phase.Error) phase = Phase.Idle
        stream?.pfd?.close()
        stream = StreamPick(u, nameOf(u), runCatching { pfd.statSize }.getOrDefault(0L), pfd, meta)
        source = "stream"; prefs.edit().putString("sendSource", source).apply()
        if (test) chooseTest(false)
        exportNow = null
        return true
    }
    fun clearStream() { if (sendingNow) stop(); stream?.pfd?.close(); stream = null }
    private fun nameOf(u: Uri): String = runCatching {
        a.contentResolver.query(u, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c -> if (c.moveToFirst()) c.getString(0) else null }
    }.getOrNull() ?: u.lastPathSegment.orEmpty()
    // ai: the export's block (lizard-ui SendRows.exportDetails)
    val exportDetails: Details? get() {
        val e = exportNow ?: return null
        val f = exportFile ?: return null
        return SendRows.exportDetails(f.name, e.optInt("written"), e.optInt("frames"), e.optLong("bytes"), exportFolder, e.optBoolean("done") && exportFolder.isNotEmpty())
    }
    // ai: Laps' value: the stream file's size before it is made (SendRows.exportEstimate), its bytes once written
    val exportSize: String get() {
        exportNow?.takeIf { it.optBoolean("done") }?.let { return Readout.bytes(it.optLong("bytes")) }
        val bytes = if (compressed > 0) compressed else size
        val subch = Ladder.STEP * blocks
        val side = runCatching { Native.frameSide(subch, Ladder.span(ringIndex)) }.getOrDefault(0)
        val est = SendRows.exportEstimate(cycles, bytes, codes * runCatching { Native.blocksFor(subch) }.getOrDefault(0), codes.toLong() * side * side)
        return if (est > 0) Readout.bytes(est) else ""
    }
    // ai: The format's size (2026-10-02), the web sender's slider (send.html #blocks): a version 1 to 96 (16
    // ai: sub-channels a step, Ladder.STEP), painted as set whatever the square (the web's too), Ladder.VERSION_DEFAULT
    // ai: (30, 480 sub-channels) unless chosen; no auto since 2026-11-07 (0 was the largest the square held: a kept 0 reads as the
    // ai: default); kept, as the web's #subch is ("sendVersion" since the versions went to 16 sub-channels, 2026-10-29:
    // ai: the "sendBlocks" before counted 8). picked: the sub-channels the last configure took.
    var blocks by mutableStateOf(prefs.getInt("sendVersion", Ladder.VERSION_DEFAULT).let { if (it in Ladder.VERSION_MIN..Ladder.VERSION_MAX) it else Ladder.VERSION_DEFAULT })
    var picked by mutableStateOf(0)
    // ai: VSync (2026-10-23, on by default, the desktop sender's): the rate voted on both surfaces (the window's and the
    // ai: ring's, jni.cpp), so the panel moves to a mode the rate divides; off, no vote, the system's choice. Kept.
    var vsyncOn by mutableStateOf(prefs.getBoolean("sendVsync", true))
    // ai: Pictures a second (2026-10-02), the web's #fps: 60 unless set (the word states it; a rate the display's refresh
    // ai: does not divide holds pictures unevenly); kept, as the web's is. "Receiving with" (the app 60, a browser 24) went
    // ai: the same day. Under VSync SendRows.FPS's chips (2026-10-23; a kept rate read as the nearest), without it a 1 to 60
    // ai: slider; VSync turned on takes a slider's rate to the nearest of the chips'.
    var rate by mutableStateOf(prefs.getInt("sendFps", 60).let { if (vsyncOn) SendRows.fpsOf(it) else it.coerceIn(1, 60) })
    // ai: The screen's brightness while sending (2026-10-02): 0 the phone's own (System, at every launch since
    // ai: 2026-10-27: forcing 100 at each Start, the default from 2026-10-03, was a nuisance and did not always hold), or
    // ai: 1 to 100% once the slider is moved, the window's own override, so the phone's setting is left as it was once
    // ai: sending stops; set at Start (screenFor), the settings being the idle screen's.
    var brightness by mutableStateOf(0)
    private val brightnessOverride get() = if (brightness > 0) brightness / 100f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
    // ai: Painting with (2026-10-02; the web's encoder switch): auto (the GPU
    // ai: where it builds and its first frames are the C's, else the CPU), the GPU (liblizard/core/tx/gpu_painter.h) or the CPU's
    // ai: painters; kept.
    var painter by mutableStateOf(prefs.getString("sendPainter", "auto") ?: "auto")
    // ai: Codes (2026-10-05, the web's #codes and #gap): one, or two side by side for a receiver's 2:1 crop, `gap` modules
    // ai: apart (0 to 64, 12 unless set); kept. Each code is painted in its share of the box (roomOf).
    var codes by mutableStateOf(prefs.getInt("sendCodes", 1).coerceIn(1, 2))
    var gap by mutableStateOf(prefs.getInt("sendGap", 12).coerceIn(0, 64))
    // ai: the ring (2026-10-31, as the desktop's): an index into Ladder.RINGS, -1 the default (the 128); kept
    var ring by mutableStateOf(prefs.getInt("sendRing", -1).let { if (it in Ladder.RINGS.indices) it else -1 })
    val ringIndex get() = if (ring in Ladder.RINGS.indices) ring else Ladder.RING_DEFAULT
    // ai: Margin (2026-10-27; the web's and the desktop's since 2026-10-23):
    // ai: the light between a code's ring and the box's edge, modules, its quiet zone (Ladder.QUIET) at least and
    // ai: MARGIN_MAX at most, MARGIN_DEFAULT unless set; kept (sendMargin). Not painted: the box keeps it round the code's
    // ai: surface (CodeBox), as the desktop's presenter keeps it round the frame.
    var margin by mutableStateOf(prefs.getInt("sendMargin", MARGIN_DEFAULT).coerceIn(Ladder.QUIET, MARGIN_MAX))
    // ai: Refresh (2026-11-17, the desktop's; lizard-ui Band since 2026-11-27, rateRefreshSettings before; Rate refresh of 2026-11-12 before): each code
    // ai: rate's delay, its blocks new every n-th picture, 6/7, 3/4, 2/3, 1/2, 1 to REFRESH_MAX; handed
    // ai: to the sender as it is made and at each change, kept
    // ai: (sendRates, "a,b,c,d"; sendRefresh until 2026-11-16, the Refresh fold's key too, unread since)
    var refresh by mutableStateOf(refreshOf(prefs.getString("sendRates", null)))
    // ai: the Band's shares (2026-11-27, lizard-ui Band's hints; the desktop's): six thousandths, null the default
    // ai: senders' layout, kept ("sendShares"); taken at the next configure, at once while sending
    // ai: the typed ones kept even mid-edit, taken once they make the whole (lizard-ui sharesWhole), sharesSent the set
    // ai: the send took, held meanwhile (2026-11-28)
    var shares by mutableStateOf(sharesOf(prefs.getString("sendShares", null)))
    private var sharesSent: IntArray? = null
    fun chooseShares(p: IntArray?) {
        if (p?.contentEquals(shares) == true || (p == null && shares == null)) return
        shares = p?.copyOf(); prefs.edit().putString("sendShares", sharesText(p)).apply()
        if (sharesWhole(p)) { unsettled = true; settle() }
    }
    // ai: Developer Tools' Seed (2026-11-14, lizard-ui seedSetting): a file's schedule drawn from it at each Start (txSeed,
    // ai: before the first frame), so a send can be repeated; "" a random one each send; kept (sendSeed)
    var seed by mutableStateOf(prefs.getString("sendSeed", null) ?: "")
    fun chooseSeed(t: String) { seed = t; prefs.edit().putString("sendSeed", t).apply() }
    // ai: Code's Colours (2026-11-16, lizard-ui Colours): the code's ink and its paper, 0xRRGGBB, kept ("sendInk",
    // ai: "sendPaper"); handed to each sender made and at each change (Sender::setColours: the ring's expand and the
    // ai: window's take paint them), the box round the code the paper
    var ink by mutableStateOf(prefs.getInt("sendInk", INK_DEFAULT) and 0xFFFFFF)
    var paper by mutableStateOf(prefs.getInt("sendPaper", PAPER_DEFAULT) and 0xFFFFFF)
    fun chooseColours(i: Int, p: Int) {
        ink = i and 0xFFFFFF; paper = p and 0xFFFFFF
        prefs.edit().putInt("sendInk", ink).putInt("sendPaper", paper).apply()
        if (h != 0L) Native.txColours(h, ink, paper)
    }
    private val sideModules get() = Ladder.modules(playMeta?.ring ?: ringIndex) + 2.0 * Ladder.QUIET   // ai: a painted symbol's side, its quiet zone in
    private val past get() = (margin - Ladder.QUIET).toDouble()           // ai: the margin past that quiet zone, modules
    // ai: the painted frame's width over its height: the codes and the gaps between them, each code as tall as the frame
    // ai: (a gap of `gap` modules a share of one code's side: the web's gapFrac)
    private val frameAspect get() = playMeta?.aspect ?: (codes + (codes - 1) * gap / sideModules)
    // ai: the code box's: the frame and the margin past its quiet zone at each edge
    val aspect get() = (frameAspect * sideModules + 2 * past) / (sideModules + 2 * past)
    // ai: that margin a share of the box's height (CodeBox's padding round the surface)
    val edgeShare get() = past / (sideModules + 2 * past)
    var phase by mutableStateOf<Phase>(Phase.Idle)
    var stats by mutableStateOf(Stats())

    private var h = 0L
    private var surface: Surface? = null
    var shown by mutableStateOf(false)   // ai: a picture has been presented on this surface (Send.kt CodeBox's overlay)
    private var room = 0
    private var configured = 0          // ai: the room the sender was last configured for
    private var due = 0L
    private var lastStats = 0L
    private var vsynced = false         // ai: this send's frames posted for their vsync (Android 13 on, unless refused: toWindowQueue)
    var refused by mutableStateOf("")   // ai: why the vsync present was refused in this send, for the lab line ("" none)
    private var assets = ""             // ai: the generated tree (Assets.ensure), the GPU painter's kernels and tables
    private var vw = 0                  // ai: the view's size in pixels, the vsync-locked present's destination
    private var vh = 0
    // ai: the pictures a second shown: a stream's own while it plays, else FPS
    val fps get() = if (runPlay && sendingNow) playMeta?.fps ?: rate else rate

    // ai: The selection (2026-10-23; until then a pick replaced the last): items added by each pick, share or photo pick,
    // ai: in order, each a file or a folder with its entries under its own name, so files and folders mix; the choice is
    // ai: their Bundle (one file alone is itself, else one tar). An item already listed (its document's URI) is not
    // ai: added again. A walk runs off the main thread, and one that fails leaves the list as it was and says why. Every
    // ai: change stops a run first, then the bundle is made off the main thread and its transfer made again (make), as
    // ai: the web's does.
    class Item(val key: String, val name: String, val dir: Boolean, val files: Int, val size: Long, val entries: List<TarEntry>)
    val items = mutableStateListOf<Item>()
    // ai: A pick's document or folder being read (2026-11-16): its tile on the card at once, its name once the provider
    // ai: says it and what the walk has found so far (its thread's fields, which the card's ticking reads), its x
    // ai: cancelling it (the walk stops at its next entry, the item dropped). Start waits only on the walks still wanted:
    // ai: a whole volume picked by mistake held it until the walk ended before, with no way to stop it.
    class Walking(val key: String, val dir: Boolean) {
        @Volatile var name = ""
        @Volatile var files = 0
        @Volatile var bytes = 0L
        @Volatile var cancelled = false
    }
    val walking = mutableStateListOf<Walking>()
    private var walkSeq = 0
    fun pick(us: List<Uri>) = add(us.map { u -> Walking("walk:${++walkSeq}", false) to { w: Walking ->
        fileEntry(u, w).let { e -> w.name = e.path; w.files = 1; w.bytes = e.size; Item(u.toString(), e.path, false, 1, e.size, listOf(e)) }
    } })
    fun pickTree(tree: Uri) = add(listOf(Walking("walk:${++walkSeq}", true) to { w: Walking ->
        val es = treeEntries(tree, w)
        if (es.isEmpty()) null else Item(tree.toString(), es[0].path, true, es.count { !it.dir }, es.filter { !it.dir }.sumOf { it.size }, es)
    }))
    // ai: an item removed, or a read under way cancelled (its tile's x)
    fun remove(key: String) {
        val w = walking.firstOrNull { it.key == key }
        if (w != null) { w.cancelled = true; walking.remove(w); readingNow(); return }
        items.removeAll { it.key == key }; changed()
    }
    fun clear() { walking.forEach { it.cancelled = true }; walking.clear(); items.clear(); changed() }
    // ai: a pick's reads, its tiles shown meanwhile: one cancelled is left out; one that fails drops the pick and says why
    private fun add(picks: List<Pair<Walking, (Walking) -> Item?>>) {
        if (phase == Phase.On || phase == Phase.Preparing) stop()
        if (test) chooseTest(false)
        if (phase is Phase.Error) phase = Phase.Idle
        val ws = picks.map { it.first }
        walking.addAll(ws); readingNow()
        thread(name = "lizard-send-pick") {
            val got = try {
                picks.mapNotNull { (w, read) -> try { if (w.cancelled) null else read(w) } catch (e: Exception) { if (w.cancelled) null else throw e } }
            } catch (e: Exception) { a.runOnUiThread { walking.removeAll(ws); readingNow(); phase = Phase.Error("Files unreadable: ${e.message}") }; return@thread }
            a.runOnUiThread {
                walking.removeAll(ws); readingNow()
                val have = items.mapTo(HashSet()) { it.key }
                val fresh = got.filter { have.add(it.key) }
                if (fresh.isNotEmpty()) { items.addAll(fresh); changed() }
            }
        }
    }
    private var bundling = 0     // ai: the newest bundle asked for, and the newest one made: equal while none is being made
    private var bundled = 0
    // ai: the items the choice was made from: one added since shows loading while the bundle is made
    var madeFrom by mutableStateOf<Set<String>>(emptySet())
        private set
    private fun readingNow() { reading = walking.isNotEmpty() || bundling != bundled }
    // ai: a bundle that fails is said (2026-11-16: its thread died silently before, Start greyed for good)
    private fun changed() {
        if (phase == Phase.On || phase == Phase.Preparing) stop()
        dropMade()
        if (phase is Phase.Error) phase = Phase.Idle
        choice = null; name = ""; size = 0; compressed = 0
        val list = items.toList()
        val my = ++bundling
        if (list.isEmpty()) { bundled = my; madeFrom = emptySet(); readingNow(); return }
        readingNow()
        thread(name = "lizard-send-bundle") {
            val got = runCatching { Bundle(list.flatMap { it.entries }) }
            a.runOnUiThread {
                if (my != bundling) return@runOnUiThread
                bundled = my; readingNow(); madeFrom = list.mapTo(HashSet()) { it.key }
                got.onSuccess { b -> choice = b; name = b.name; size = b.size }
                    .onFailure { phase = Phase.Error("Not sendable: ${it.message}") }
            }
        }
    }
    // ai: A document's name, size and time; a provider that says no size is read through once to count it (a tar
    // ai: header needs the exact size before the bytes), stopped where w (the read's) is cancelled.
    private fun fileEntry(u: Uri, w: Walking? = null): TarEntry {
        val cr = a.contentResolver
        var nm = "file"; var sz = -1L; var t: Long? = null
        cr.query(u, null, null, null, null)?.use { c ->
            if (c.moveToFirst()) {
                c.getColumnIndex(OpenableColumns.DISPLAY_NAME).takeIf { it >= 0 && !c.isNull(it) }?.let { nm = c.getString(it) }
                c.getColumnIndex(OpenableColumns.SIZE).takeIf { it >= 0 && !c.isNull(it) }?.let { sz = c.getLong(it) }
                c.getColumnIndex(DocumentsContract.Document.COLUMN_LAST_MODIFIED).takeIf { it >= 0 && !c.isNull(it) }?.let { t = c.getLong(it) / 1000 }
            }
        }
        if (sz < 0) sz = cr.openInputStream(u)!!.use { i ->
            var n = 0L; val b = ByteArray(1 shl 16)
            while (true) { if (w?.cancelled == true) throw Stopped(); val k = i.read(b); if (k < 0) break; n += k }
            n
        }
        return TarEntry(plainName(nm), sz, t) { cr.openInputStream(u) ?: throw java.io.IOException("$nm could not be opened") }
    }
    // ai: A folder chosen through the system's tree picker, walked by DocumentsContract's child queries: its folders
    // ai: (an empty one too) and files under its own name. 64 levels at most, so a provider's loop cannot run on. Its
    // ai: name and what it holds counted into w as they are found; a cancelled w stops it at the next entry.
    private fun treeEntries(tree: Uri, w: Walking): List<TarEntry> {
        val cr = a.contentResolver
        val cols = arrayOf(DocumentsContract.Document.COLUMN_DOCUMENT_ID, DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE, DocumentsContract.Document.COLUMN_SIZE, DocumentsContract.Document.COLUMN_LAST_MODIFIED)
        val out = ArrayList<TarEntry>()
        fun time(c: android.database.Cursor) = if (c.isNull(4)) null else c.getLong(4) / 1000
        fun walk(id: String, path: String, t: Long?, depth: Int) {
            if (depth > 64) throw java.io.IOException("$path: too deeply nested")
            if (w.cancelled) throw Stopped()
            out.add(TarEntry(path, mtimeSec = t))
            val dirs = ArrayList<Triple<String, String, Long?>>()
            cr.query(DocumentsContract.buildChildDocumentsUriUsingTree(tree, id), cols, null, null, null)?.use { c ->
                while (c.moveToNext()) {
                    if (w.cancelled) throw Stopped()
                    val kid = c.getString(0); val nm = plainName(c.getString(1) ?: kid)
                    if (c.getString(2) == DocumentsContract.Document.MIME_TYPE_DIR) { dirs.add(Triple(kid, nm, time(c))); continue }
                    val u = DocumentsContract.buildDocumentUriUsingTree(tree, kid)
                    val sz = if (c.isNull(3)) -1L else c.getLong(3)
                    val e = if (sz >= 0) TarEntry("$path/$nm", sz, time(c)) { cr.openInputStream(u) ?: throw java.io.IOException("$nm could not be opened") }
                            else fileEntry(u, w).let { TarEntry("$path/$nm", it.size, time(c), it.open) }
                    out.add(e); w.files++; w.bytes += e.size
                }
            }
            for ((kid, nm, kt) in dirs) walk(kid, "$path/$nm", kt, depth + 1)
        }
        val rootId = DocumentsContract.getTreeDocumentId(tree)
        cr.query(DocumentsContract.buildDocumentUriUsingTree(tree, rootId), cols, null, null, null)?.use { c ->
            if (c.moveToFirst()) { val nm = plainName(c.getString(1) ?: "folder"); w.name = nm; walk(rootId, nm, time(c), 0) }
        }
        return out
    }
    // ai: a provider's name as one part of a path: no separator, none empty
    private fun plainName(n: String) = n.replace('/', '_').ifEmpty { "file" }
    // ai: a slider's value is kept as it moves and applied to a running send when it is let go (settle): each
    // ai: configure is a new format, its first frames tens of ms away, and one a drag step kept the code flashing
    private var unsettled = false
    fun settle() { if (unsettled) { unsettled = false; if (phase == Phase.On) reconfigure() } }
    fun chooseBlocks(b: Int) { if (b !in Ladder.VERSION_MIN..Ladder.VERSION_MAX || b == blocks) return; blocks = b; prefs.edit().putInt("sendVersion", blocks).apply(); unsettled = true }
    fun chooseRate(r: Int, now: Boolean = true) { rate = r.coerceIn(1, 60); prefs.edit().putInt("sendFps", rate).apply(); unsettled = true; if (now) settle() }
    fun chooseVsync(on: Boolean) {
        vsyncOn = on
        if (on && rate !in SendRows.FPS) rate = SendRows.fpsOf(rate)
        prefs.edit().putBoolean("sendVsync", on).putInt("sendFps", rate).apply()
        if (phase == Phase.On) reconfigure()
    }
    // ai: the window holds the brightness while sending (screenFor), so a move mid-send is applied at once
    fun chooseBrightness(b: Int) {
        brightness = if (b <= 0) 0 else b.coerceAtMost(100)
        if (phase == Phase.On) a.window.let { w -> w.attributes = w.attributes.apply { screenBrightness = brightnessOverride } }
    }
    // ai: what the code offers at most, KB/s: blocks a frame x 460 B x pictures a second x the share of blocks new in a
    // ai: frame (Refresh's repeats carry none: the stats' fresh, 1 before them); null before the first configure
    val capacityKBs get() = if (picked > 0) codes * (if (stats.blocks > 0) stats.blocks else Native.blocksFor(picked)) * Ladder.PAYLOAD.toDouble() * rate * stats.fresh / 1000 else null
    fun choosePainter(p: String) { painter = p; prefs.edit().putString("sendPainter", p).apply(); if (phase == Phase.On) reconfigure() }
    fun chooseCodes(c: Int) { codes = c.coerceIn(1, 2); prefs.edit().putInt("sendCodes", codes).apply(); if (phase == Phase.On) reconfigure() }
    fun chooseRing(v: Int) { ring = if (v in Ladder.RINGS.indices) v else -1; prefs.edit().putInt("sendRing", ring).apply(); if (phase == Phase.On) reconfigure() }
    fun chooseGap(g: Int) { gap = g.coerceIn(0, 64); prefs.edit().putInt("sendGap", gap).apply(); unsettled = true }
    // ai: at the slider's release (the box resized once: a resize mid-send reconfigures where the room changed)
    fun chooseMargin(m: Int) { margin = m.coerceIn(Ladder.QUIET, MARGIN_MAX); prefs.edit().putInt("sendMargin", margin).apply() }
    // ai: a group's delay (its code rates), applied at once (the sender's next frame; no configure)
    fun chooseRefresh(rate: Int, v: Int) {
        if (refresh[rate] == v) return
        refresh = refresh.copyOf().also { e -> e[rate] = v.coerceIn(1, REFRESH_MAX) }
        prefs.edit().putString("sendRates", refreshText(refresh)).apply()
        refreshNow()
    }
    private fun refreshNow() { if (h != 0L) { Native.txRefresh(h, refresh[0], refresh[1], refresh[2], refresh[3], refresh[4], refresh[5]); Native.txColours(h, ink, paper) } }
    // ai: one code's room in the view, px: the box's height, or its width's share where that is less
    private fun roomOf() = min((vw / frameAspect).toInt(), vh)   // ai: the surface holds the frame alone
    // ai: the column's edge let go (2026-10-05): configured again for the box it left
    fun resized() { if (phase == Phase.On && roomOf() != configured) reconfigure() }

    // ai: The choice's transfer made off the main thread: the file into the cache (a document is a stream; the sender maps
    // ai: a file), or the bundle's tar written there from each document in turn, then txCreate (the file packed there
    // ai: where that pays, its root hashed) and the bytes it carries (txBytes). The cache keeps the made one's file and the
    // ai: run's (a packed file the run maps goes on being read after its name is removed). One let go (dropMade: Stop, a
    // ai: change) stops where it is (2026-11-16; it ran to its end before): the copy at its next MiB (Stoppable), the
    // ai: pack and the hash at their next piece (txCancelMakes).
    private fun make() {
        val b = choice ?: return
        dropMade()
        val my = making
        val ep = Native.txCancelMakes()
        makingNow = true
        val nm = name
        val keep = runFile?.name
        thread(name = "lizard-send-make") {
            val dir = File(a.cacheDir, "send").apply { mkdirs() }
            if (my == making) dir.listFiles()?.forEach { if (it.name != keep) it.delete() }   // ai: a make let go touches nothing there
            val f = File(dir, "file-$my")
            val wrote = try {
                val one = b.single
                if (one != null) one.open!!().use { i -> Stoppable(f.outputStream()) { my == making }.use { o -> i.copyTo(o, 1 shl 20) } }
                else Stoppable(f.outputStream()) { my == making }.buffered(1 shl 20).use { o -> b.write(o) }
                null
            } catch (e: Exception) { e }
            val hnd = if (wrote != null || my != making) 0L else Native.txCreate(f.path, nm, dir.path, ep)
            val err = if (wrote != null) "File unreadable: ${wrote.message}" else if (hnd == 0L) "Not sendable: ${Native.txError()}" else ""
            val sent = if (hnd != 0L) Native.txBytes(hnd) else 0L
            a.runOnUiThread {
                if (my != making) { if (hnd != 0L) Native.txDestroy(hnd); f.delete(); return@runOnUiThread }   // ai: let go meanwhile
                makingNow = false
                if (hnd == 0L) { f.delete(); startWhenMade = false; phase = Phase.Error(err); return@runOnUiThread }
                made = hnd; madeFile = f; compressed = sent
                if (startWhenMade) { startWhenMade = false; go() }
            }
        }
    }
    // ai: the made transfer let go, and any make under way stopped
    private fun dropMade() {
        if (makingNow) Native.txCancelMakes()
        making++; makingNow = false; startWhenMade = false
        if (made != 0L) { Native.txDestroy(made); made = 0L }
        madeFile?.delete(); madeFile = null
    }

    fun start() {
        if (phase == Phase.Preparing || phase == Phase.On) return
        runPlay = playing
        runExport = !runPlay && export && !test
        runDisplay = !runExport || !hideCodes
        exportNow = null; exportFile = null; exportFolder = ""
        if (runPlay) {
            val st = stream ?: return
            phase = Phase.Preparing
            shown = false
            goPlay(st)
            return
        }
        val b = choice
        if (!test && (b == null || reading)) return
        // ai: Largest file: an export of a file past it refused, by the file's own size (before compression)
        if (runExport && b != null) exportTooLarge(b.size, exportLimit)?.let { phase = Phase.Error(it); return }
        phase = Phase.Preparing
        shown = false
        // ai: the file's transfer still being made (or its make let go): Start waits for it
        if (!test && made == 0L) { if (!makingNow) make(); startWhenMade = true; return }
        go()
    }
    // ai: Sending begins: the made transfer taken (the test stream's made here), the GPU painter's device and pipelines
    // ai: made off the main thread, then the format and the posting
    private fun go() {
        val pre = if (test) 0L else made
        if (!test) { made = 0L; runFile = madeFile; madeFile = null }
        val my = making
        val sd = if (test) null else seedOf(seed)
        thread(name = "lizard-send-prep") {
            val hnd = if (pre != 0L) pre else Native.txCreate("", "", "", -1L)
            if (hnd != 0L && sd != null) Native.txSeed(hnd, sd)   // ai: before the first frame, which the configure makes
            val err = if (hnd == 0L) Native.txError() else ""
            // ai: the GPU painter's device and pipelines made here, off the main thread that configures
            if (hnd != 0L && painter != "cpu") {
                assets = Assets.ensure(a).path
                val why = Native.txPrepare(hnd, assets)
                if (why.isNotEmpty()) Log.i(TAG, "send: no GPU painter: $why")
            }
            a.runOnUiThread {
                if (hnd == 0L) { phase = Phase.Error("Not sendable: $err"); return@runOnUiThread }
                if (phase != Phase.Preparing || my != making) { Native.txDestroy(hnd); return@runOnUiThread }   // ai: stopped meanwhile
                begin(hnd)
            }
        }
    }
    // ai: A stream played (Source Stream): its sender made off the main thread (txPlay; the GPU's device for the frame
    // ai: ring, txPrepare), then as go's
    private fun goPlay(st: StreamPick) {
        val my = making
        thread(name = "lizard-send-play") {
            val hnd = Native.txPlay(st.path)
            val err = if (hnd == 0L) Native.txError() else ""
            if (hnd != 0L) { assets = Assets.ensure(a).path; Native.txPrepare(hnd, assets) }
            a.runOnUiThread {
                if (hnd == 0L) { phase = Phase.Error("Not playable: $err"); return@runOnUiThread }
                if (phase != Phase.Preparing || my != making) { Native.txDestroy(hnd); return@runOnUiThread }
                begin(hnd)
            }
        }
    }
    // ai: the run begun on its sender: the format, then the posting; an export with no screen posts nothing, its state
    // ai: polled instead (exportPoll), the screen kept on
    private fun begin(hnd: Long) {
        h = hnd; configured = 0; phase = Phase.On
        vsynced = Build.VERSION.SDK_INT >= 33 && !blind
        refused = ""
        if (blind) a.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) else screenFor(true)
        refreshNow()
        reconfigure()
        due = 0; lastStats = 0; lastTimeline = 0; vsyncNs = 0
        if (blind) { a.main.post(exportPoll); return }
        Log.i(TAG, "send: ${if (vsynced) "frames posted for their vsync" else "frames into the window's queue"}")
        if (vsynced && Build.VERSION.SDK_INT >= 33) Choreographer.getInstance().postVsyncCallback(vsync)
        else Choreographer.getInstance().postFrameCallback(frame)
    }
    // ai: the export's state (twice a second with no screen, else each second with the stats): an error ends the run;
    // ai: whole, the file copied to Downloads (MainActivity.toDownloads) and, with no screen, the run ended
    private val exportPoll: Runnable = object : Runnable {
        override fun run() {
            if (h == 0L || !runExport) return
            exportCheck()
            if (h != 0L && blind) a.main.postDelayed(this, 500)
        }
    }
    private fun exportCheck() {
        if (exportFile == null || exportNow?.optBoolean("done") == true) return
        val e = runCatching { JSONObject(Native.txExportState(h)) }.getOrNull() ?: return
        exportNow = e
        if (e.optString("error").isNotEmpty()) { val why = e.optString("error"); stop(); phase = Phase.Error("Export failed: $why"); return }
        if (!e.optBoolean("done")) return
        val f = exportFile ?: return
        if (blind) stop()
        a.toDownloads(f, f.name) { r -> r.fold({ exportFolder = it; f.delete() }, { phase = Phase.Error("Export not saved to Downloads: ${it.message}") }) }
    }

    fun stop() {
        a.main.removeCallbacks(exportPoll)
        // ai: an export stopped short leaves no block (a whole one's stays, saying where it went)
        if (exportNow?.optBoolean("done") != true) exportNow = null
        Choreographer.getInstance().removeFrameCallback(frame)
        if (Build.VERSION.SDK_INT >= 33) Choreographer.getInstance().removeVsyncCallback(vsync)
        if (h != 0L) { Native.txDestroy(h); h = 0 }
        runFile?.delete(); runFile = null
        if (makingNow) dropMade()   // ai: Stop while the file is made stops the make (2026-11-16; it ran on before)
        startWhenMade = false
        if (phase == Phase.On || phase == Phase.Preparing) phase = Phase.Idle
        shown = false
        stats = Stats()
        screenFor(false)
    }

    // ai: the format the code's square holds now (a turn of the phone re-picks it; the transfer goes on)
    private fun reconfigure() {
        room = roomOf()
        if (h == 0L || (room <= 0 && !blind)) return
        // ai: a stream's format is its own (the native side takes it from the file)
        val pm = if (runPlay) playMeta else null
        if (sharesWhole(shares)) sharesSent = shares?.copyOf()
        val subch = Ladder.STEP * (pm?.blocks ?: blocks)
        val threads = min(4, maxOf(1, Runtime.getRuntime().availableProcessors() - 2))
        val err = Native.txConfigure(h, subch, Ladder.span(pm?.ring ?: ringIndex), fps, threads, if (pm != null) 0 else when (painter) { "cpu" -> 0; "gpu" -> 1; else -> 2 },
            assets, pm?.codes ?: codes, gap, vsynced, vsyncOn, if (pm != null) null else sharesSent?.copyOf())
        if (err.isNotEmpty()) { phase = Phase.Error(err); stop(); return }
        configured = maxOf(1, room)
        picked = subch
        // ai: Export: started at the run's first configure, into the cache (a later configure, a change of format, ends
        // ai: it: the sender's error says so)
        if (runExport && exportFile == null) {
            val dir = File(a.cacheDir, "export").apply { mkdirs(); listFiles()?.forEach { it.delete() } }
            val out = File(dir, (name.substringBeforeLast('.').ifEmpty { name }.ifEmpty { "LIZARD" }) + ".lizard")
            val e = Native.txExport(h, out.path, cycles, runDisplay, 0, name, blocks, ringIndex, fps, codes, codes * Native.blocksFor(subch))
            if (e.isNotEmpty()) { phase = Phase.Error("Export failed: $e"); stop(); return }
            exportFile = out
            exportNow = runCatching { JSONObject(Native.txExportState(h)) }.getOrNull()
        }
        // ai: the window's queue's vote (the vsync-locked present votes on its own surface, jni.cpp): the switch always
        // ai: made from Android 12 (the default makes it only where seamless, which can leave the panel at another rate);
        // ai: VSync off, 0, no vote
        runCatching {
            val vote = if (vsyncOn) fps.toFloat() else 0f
            if (Build.VERSION.SDK_INT >= 31) surface?.setFrameRate(vote, Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE, Surface.CHANGE_FRAME_RATE_ALWAYS)
            else if (Build.VERSION.SDK_INT >= 30) surface?.setFrameRate(vote, Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE)
        }
        val st = runCatching { JSONObject(Native.txStats(h)) }.getOrNull()
        Log.i(TAG, "send: $subch sub-channels${if (codes > 1) " x $codes, $gap modules apart" else ""} in a $room px square at $fps a second, painting on the " +
            (if (st?.optString("painter") == "gpu") "GPU (${st.optString("device")})" else "CPU, $threads painters") +
            (st?.optString("gpuWhy").orEmpty().let { if (it.isNotEmpty()) ", not the GPU: $it" else "" }))
    }

    internal val holder = object : SurfaceHolder.Callback {
        override fun surfaceCreated(hd: SurfaceHolder) { surface = hd.surface }
        override fun surfaceChanged(hd: SurfaceHolder, format: Int, w: Int, hh: Int) {
            surface = hd.surface; vw = w; vh = hh
            // ai: not while the column's edge is being dragged: the code's box changes every frame of it (resized after)
            if (phase == Phase.On && roomOf() != configured && !a.sideDragging) reconfigure()
        }
        // ai: the view detached (the code's box moved between full screen and the page, 2026-10-27) destroys its surface,
        // ai: and the ring's child surface went with it while posts went on into it, the code black on the page
        override fun surfaceDestroyed(hd: SurfaceHolder) { surface = null; shown = false; if (h != 0L) Native.txSurfaceGone(h) }
    }

    // ai: each frame callback (the window's queue): the next painted frame when one is due at the asked rate (half a vsync
    // ai: early is on time). t: the callback's frame time, the window's queue showing it a refresh or two after.
    private fun tick(t: Long) {
        val period = 1_000_000_000L / fps
        val s = surface
        if (s != null && configured > 0 && t >= due - 4_000_000L) {
            if (Native.txPresent(h, s)) { due = if (due == 0L || t - due > period) t + period else due + period; shown = true }
        }
        pollStats(t)
    }
    // ai: The vsync path's schedule (2026-10-07: a fixed schedule, every picture on its due refresh): the display's period
    // ai: from the frame timelines' spacing; a picture every round(period / asked) vsyncs where that is whole within
    // ai: 1%, else on the asked rate's grid (the web's due rule); for every timeline the Choreographer offers (the
    // ai: preferred one and the ones after it) not yet passed, the next filled buffer is posted for it where a picture
    // ai: is due there (Native.txPost), so the compositor holds the pictures ahead. Nothing filled at a due vsync: the
    // ai: picture on screen stays (counted behind in the ring's tally) and the next picture takes the next due vsync. A
    // ai: refusal (no GPU ring, child surface or buffers here, or the ring's filler failed) takes the window's queue.
    private var vsyncNs = 0L
    private var lastTimeline = 0L
    @RequiresApi(33)
    private fun tickVsync(d: Choreographer.FrameData) {
        val tls = d.frameTimelines.sortedBy { it.expectedPresentationTimeNanos }
        if (tls.size >= 2) { val p = tls[1].expectedPresentationTimeNanos - tls[0].expectedPresentationTimeNanos; if (p > 1_000_000L) vsyncNs = p }
        val s = surface
        val askedNs = 1_000_000_000L / fps
        val perV = if (vsyncNs > 0) askedNs.toDouble() / vsyncNs else 0.0
        val per = Math.round(perV)
        val periodNs = if (per >= 1 && vsyncNs > 0 && abs(perV - per) <= 0.01 * per) per * vsyncNs else askedNs
        for (tl in tls) {
            val t = tl.expectedPresentationTimeNanos
            if (t <= lastTimeline) continue
            lastTimeline = t
            if (s == null || configured <= 0 || t + vsyncNs / 2 < due) continue
            when (Native.txPost(h, s, tl.vsyncId, t, vsyncNs, vw, vh)) {
                1 -> { due = if (due == 0L || t - due > periodNs) t + periodNs else due + periodNs; shown = true }
                0 -> due = t + periodNs
                else -> { toWindowQueue(runCatching { JSONObject(Native.txPostStats(h)).optString("error") }.getOrDefault("")); return }
            }
        }
        pollStats(tls.firstOrNull()?.expectedPresentationTimeNanos ?: System.nanoTime())
    }
    private fun pollStats(t: Long) {
        if (t - lastStats <= 1_000_000_000L) return
        lastStats = t
        runCatching {
            val j = JSONObject(Native.txStats(h))
            val p = if (vsynced) JSONObject(Native.txPostStats(h)) else null
            val held = p?.optJSONObject("held")?.let { o -> o.keys().asSequence().sortedBy { it.toIntOrNull() ?: 0 }.joinToString(", ") { "$it: ${o.opt(it)}" } }.orEmpty()
            stats = Stats(j.optString("label"), j.optDouble("shownFps"), j.optDouble("offeredKBs"), j.optDouble("paintMs"), j.optDouble("pass", 0.0),
                j.optString("painter"), j.optString("gpuWhy"),
                p?.optBoolean("gpu") ?: false, p?.optLong("posted") ?: 0, held, p?.optLong("late") ?: 0, p?.optLong("behind") ?: 0, p?.optInt("filled") ?: 0, p?.optInt("slots") ?: 0,
                j.optInt("blocks", 0), j.optDouble("cycle", 0.0), j.optDouble("fresh", 1.0).takeIf { it > 0 } ?: 1.0, j.optLong("seed", -1))
            if (p?.optBoolean("gpu") == true) Log.i(TAG, "send: posted ${stats.posted}, held {${held}}, late ${stats.late}, behind ${stats.behind}, ${stats.filled} of ${stats.slots} buffers filled, ${j.optInt("ahead")} of ${j.optInt("depth")} frames painted ahead")
            if (j.optString("error").isNotEmpty()) phase = Phase.Error(j.optString("error"))
        }
        if (runExport) exportCheck()
    }
    // ai: The vsync present refused for this send (jni.cpp txPost -1; its child surface let go): the frames go into the
    // ai: window's own queue from here, by the frame callback, the painters keeping host frames again (the configure
    // ai: with vsynced off). Why goes to the log and the lab line.
    private fun toWindowQueue(why: String) {
        if (!vsynced) return
        Log.i(TAG, "send: the vsync present refused (${why.ifEmpty { "no reason given" }}): frames into the window's queue")
        refused = why.ifEmpty { "refused" }
        vsynced = false
        if (Build.VERSION.SDK_INT >= 33) Choreographer.getInstance().removeVsyncCallback(vsync)
        due = 0
        reconfigure()
        if (h != 0L) Choreographer.getInstance().postFrameCallback(frame)
    }
    private val frame = object : Choreographer.FrameCallback {
        override fun doFrame(t: Long) {
            if (h == 0L) return
            tick(t)
            Choreographer.getInstance().postFrameCallback(this)
        }
    }
    // ai: Android 13 on: the preferred frame timeline, the one the system expects a frame started now to make
    private val vsync: Choreographer.VsyncCallback by lazy @RequiresApi(33) {
        object : Choreographer.VsyncCallback {
            override fun onVsync(d: Choreographer.FrameData) {
                if (h == 0L || !vsynced) return
                tickVsync(d)
                if (vsynced) Choreographer.getInstance().postVsyncCallback(this)
            }
        }
    }

    // ai: while sending: the screen on, at the Brightness set, its bars hidden; all put back after
    private fun screenFor(on: Boolean) {
        val w = a.window
        val c = WindowCompat.getInsetsController(w, w.decorView)
        if (on) {
            w.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            w.attributes = w.attributes.apply { screenBrightness = brightnessOverride }
            c.hide(WindowInsetsCompat.Type.systemBars())
        } else {
            w.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            w.attributes = w.attributes.apply { screenBrightness = WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE }
            c.show(WindowInsetsCompat.Type.systemBars())
        }
    }
}

// ai: Send on the phone (the screen is ../lizard-ui's SendScreen): the sender's state (SendState), the phone's settings
// ai: (Brightness, no Fullscreen: a send running is the whole screen, a tap at the left edge its rail, Back or the
// ai: rail's Stop stops it),
// ai: the code's box (CodeBox: the code painted into a SurfaceView, or the upload in Compose), the power-saving question
internal class AndroidSend(private val a: MainActivity) : SendHost {
    private val s get() = a.send
    override val folds = a.receiveUi.folds
    override val width = a.receiveUi.width
    override val canPortrait = true
    override val swapInColumn = false
    override fun goHome() = a.go(Screen.Home)
    override fun goOther() = a.go(Screen.Receive)
    override val on get() = s.phase == SendState.Phase.On
    override val busy get() = on || s.phase == SendState.Phase.Preparing
    override val canStart get() = s.phase != SendState.Phase.Preparing && (if (s.playing) s.stream != null else (sharesWhole(s.shares) && (s.test || s.ready)))
    override fun start() { columnShown = false; s.start() }
    override fun stop() = s.stop()
    // ai: what goes as elements from Start until Stop (lizard-ui SendRows.details, 2026-11-07; the state line "Sending
    // ai: <name>, <compressed> (<raw> raw)" over the rate before): the name, a spinner while it is made, Size, Files,
    // ai: Speed (the rate the code carries), and with Show statistics on (Receive's setting)
    // ai: Compressed, Pass and Pass time; what went wrong in red; a spinner while a pick is walked
    override val details: Details? get() {
        s.exportDetails?.let { return it }
        val preparing = s.phase == SendState.Phase.Preparing
        // ai: before Start too (2026-11-28): what Start would send, the stream file's or the pick's (the bundle's
        // ai: name, its size and files, made at the pick), every figure blank until a run
        val run = preparing || on
        // ai: a stream's file is the one it carries (its meta.json's), its rate the sender's
        val st = s.stream?.meta?.takeIf { s.playing }
        // ai: no block for the test stream on the phone, Show statistics or not (2026-11-27)
        if (st?.test ?: s.test) return null
        val stats = a.settings.stats == "on"
        val pass = if (run) s.stats.pass else 0.0
        val cycle = if (run) s.stats.cycle else 0.0
        if (st != null) return SendRows.details(st.name, st.test, preparing, st.length, 0, 1, if (on) s.stats.offeredKBs else 0.0, pass, cycle, stats)
        if (!run && s.choice == null) return null
        return SendRows.details(s.name, s.test, preparing, s.size, if (run) s.compressed else 0, s.choice?.takeIf { it.single == null }?.files ?: 1,
            if (on) s.stats.offeredKBs else 0.0, pass, cycle, stats)
    }
    override val error get() = (s.phase as? SendState.Phase.Error)?.why ?: ""
    override fun clearError() { if (s.phase is SendState.Phase.Error) s.phase = SendState.Phase.Idle }
    override val heat get() = heatText(a.heat, a.clocks)
    override val railCapacity get() = if (on) s.capacityKBs else null
    // ai: the settings by topic (2026-11-12, lizard-ui SEND_FOLDS; one list from 2026-11-01, headed Code and Display from
    // ai: 2026-10-23): what the symbol carries and where it sits (Layout's own fold until 2026-11-13), how often its blocks
    // ai: change, how this phone paints it
    override val settings: Map<FoldKey, List<Setting>> get() {
        // ai: what a stream fixes (Source Stream: its format and rate, greyed at its own; lizard-ui greyed) and what an
        // ai: export holds while it runs (the format: a configure ends it)
        val sm = if (s.playing) s.stream?.meta else null
        val streamed = s.playing
        val held = streamed || (s.exportDetails != null && busy)
        val vBlocks = sm?.blocks ?: s.blocks
        val vCodes = sm?.codes ?: s.codes
        val vFps = sm?.fps ?: s.rate
        // ai: the slider sets the format's size (its version, sub-channels / 16), Bandwidth; its value and the ring's names
        // ai: by Show statistics (lizard-ui SendRows); in the Band since 2026-11-28 (Code's first row before), over the band
        // ai: its blocks split
        val density = greyedUnless(!held, Slide(SendRows.BANDWIDTH, SendRows.bandwidthText(Ladder.STEP * vBlocks), vBlocks.toFloat(),
            Ladder.VERSION_MIN.toFloat()..Ladder.VERSION_MAX.toFloat(), Ladder.VERSION_MAX - Ladder.VERSION_MIN - 1, { s.settle() }) { v -> s.chooseBlocks(v.roundToInt()) })
        return mapOf(
        FoldKey.SendCode to listOfNotNull(
            greyedUnless(!held, ChipChoice("Ring", sm?.ring ?: s.ringIndex, SendRows.rings(stats)) { s.chooseRing(it) }),
            // ai: one code, or two side by side for a receiver's 2:1 crop (the web's #codes)
            greyedUnless(!held, ChipChoice("Codes", vCodes, SendRows.CODES) { s.chooseCodes(it) }),
            autoSlide("Brightness", s.brightness, 0, 1..100, { "$it%" }, {}, auto = "System") { if (it != s.brightness) s.chooseBrightness(it) },
            // ai: the space between two codes' rings, modules (the web's #spacing): the painter's gap and the two quiet zones;
            // ai: greyed with one code and for a stream (lizard-ui greyed)
            greyedUnless(vCodes == 2 && !held, Slide("Spacing", "${s.gap + SPACING_PAST} modules", (s.gap + SPACING_PAST).toFloat(), SPACING_PAST.toFloat()..(64f + SPACING_PAST), 63, { s.settle() }) { v ->
                val g = v.roundToInt() - SPACING_PAST; if (g != s.gap) s.chooseGap(g) }),
            // ai: the light round the code (SendState.margin), its label live and the box resized at the release
            Slide("Margin", "${marginDrag ?: s.margin} modules", (marginDrag ?: s.margin).toFloat(), Ladder.QUIET.toFloat()..MARGIN_MAX.toFloat(), MARGIN_MAX - Ladder.QUIET - 1,
                { marginDrag?.let { s.chooseMargin(it) }; marginDrag = null }) { v -> marginDrag = v.roundToInt() },
            // ai: the code's ink and paper (lizard-ui Colours, 2026-11-16), applied at once (a stream's too)
            Colours(s.ink, s.paper) { i, p -> s.chooseColours(i, p) }),
        // ai: the Band (lizard-ui Band, 2026-11-27, the desktop's; Refresh's FPS and six sliders before): FPS (chips with
        // ai: VSync on, a slider off) over the frame's band, each code rate's region its share of the layout painted (the
        // ai: default senders' or the shares typed, SendState.shares), its hints typed in tenths of a percent, its Refresh
        // ai: delay a region of the Refresh band under it; a stream's greyed at its own
        FoldKey.SendRefresh to listOf(Band(
            if (s.vsyncOn) ChipChoice("FPS", vFps, (SendRows.FPS + vFps).distinct().map { it to "$it" }) { s.chooseRate(it) }
            else Slide("FPS", "$vFps", vFps.toFloat(), 1f..60f, 58, { s.settle() }) { v -> val r = v.roundToInt(); if (r != s.rate) s.chooseRate(r, now = false) },
            s.refresh, vBlocks, if (sm != null) null else s.shares, chooseShares = { s.chooseShares(it) }, density = density) { r, v -> s.chooseRefresh(r, v) }
            .let { if (held) greyed(it) else it }),
        // ai: Control (2026-11-18; Stream that day until renamed; lizard-ui controlSettings; its Test stream Developer
        // ai: Tools' since 2026-11-27)
        FoldKey.SendControl to controlSettings(s.test, s.source, s.export, s.cycles, if (s.export && s.canExport) s.exportSize else "", s.exportLimit, s.hideCodes, s.canExport, busy,
            { s.chooseSource(it) }, { s.chooseExport(it) }, { s.chooseCycles(it) }, { s.chooseExportLimit(it) }, { s.chooseHideCodes(it) }),
        FoldKey.SendPerformance to listOf(
            // ai: GPU acceleration (2026-11-16; Encoder, GPU and CPU, before: the CPU prepares a file's source blocks either way, the
            // ai: GPU paints and makes each frame's blocks where it is on): with nothing chosen the setting stays auto and the
            // ai: painter running is the chip marked; a choice takes it outright; greyed Off for a stream, which paints
            // ai: nothing (its frames unpacked on the CPU)
            greyedUnless(!streamed, ChipChoice("GPU acceleration", if (streamed) "cpu" else if (s.painter == "auto") s.stats.painter.ifEmpty { "gpu" } else s.painter,
                listOf("gpu" to "On", "cpu" to "Off")) { s.choosePainter(it) }),
            ChipChoice("VSync", s.vsyncOn, listOf(true to "On", false to "Off")) { s.chooseVsync(it) }))
    }
    private var marginDrag by mutableStateOf<Int?>(null)
    // ai: lab arms a user may try: none today (the animated header, Header, in Refresh from 2026-11-15 to 11-19); the fold drawn only where
    // ai: it holds a setting
    override val experimental: List<Setting> get() = emptyList()
    // ai: Show statistics, Receive's setting (Settings.stats), one switch for both screens (2026-11-07)
    private val stats get() = a.settings.stats == "on"
    override val tools: List<Setting> get() = listOf(
        ChipChoice("Show statistics", a.settings.stats, listOf("on" to "On", "off" to "Off")) { a.change(a.settings.copy(stats = it)) },
        testStreamSetting(s.test, busy) { s.chooseTest(it) },
        seedSetting(s.seed) { s.chooseSeed(it) })
    override val readout get() = sendLab(s).takeIf { it.isNotEmpty() }?.let { Code(it) }
    // ai: While a send runs the code is the whole screen (2026-10-26): the code alone, the bars hidden (SendState.screenFor),
    // ai: a tap near its left edge showing the rail over it (lizard-ui Send.kt CodeAlone: the opener, Pause, the rate, Home); the page
    // ai: while none runs
    // ai: the column opened over a send (the rail's opener, leaveCodeAlone, 2026-11-28): the code beside it, the send
    // ai: going on, until the column is collapsed again (the code alone once more) or the next Start
    private var columnShown by mutableStateOf(false)
    override val alone get() = on && !s.blind && !(columnShown && !a.isOpen("collapsed"))
    override val leaveCodeAlone: (() -> Unit) = { columnShown = true; if (a.isOpen("collapsed")) a.toggle("collapsed") }
    override val edgeTap = true
    override val codePadding = 16.dp
    // ai: the code alone's page the code's paper while the code shows (its box is the paper in every layout; the
    // ai: landscape column's margin stays the page's white, as the 16 dp round the box)
    override val codeFill get() = if (alone && sending() && s.shown) colourOfRgb(s.paper) else Bg
    // ai: the code's box, its shape the code's; while it holds the file upload, at least UPLOAD_ONE_ROW tall, so a 2:1
    // ai: box never hides the selection's card under its tiles (the card always there since 2026-11-07, "0 items" empty;
    // ai: only while something was chosen before). In landscape, idle with the
    // ai: upload, the whole room (2026-10-31: the tiles stretched across it, at its top); from Start the code's shape,
    // ai: which the surface is made at
    override fun codeSize(maxWidth: Dp, maxHeight: Dp, portrait: Boolean): DpSize? {
        val ar = s.aspect.toFloat()
        val tall = uploading()
        if (portrait) { val h = maxWidth / ar; return DpSize(maxWidth, if (tall) maxOf(h, UPLOAD_ONE_ROW) else h) }
        if (uploading() && !sending()) return null
        val w = minOf(maxWidth, maxHeight * ar)
        return DpSize(w, if (tall && !alone) minOf(maxHeight, maxOf(w / ar, UPLOAD_ONE_ROW)) else w / ar)
    }
    override val rootModifier: Modifier = Modifier

    // ai: whether the code's box holds the file upload (or Source Stream's file): no picture shown yet and the test stream off. A pick being read
    // ai: shows there as its tile (CodeArea)
    private fun uploading() = !(sending() && s.shown) && !s.test
    private fun sending() = s.phase == SendState.Phase.On || s.phase == SendState.Phase.Preparing

    // ai: The code's box: while sending the code itself, painted into a SurfaceView the box's size (SendState.holder), the
    // ai: margin past its quiet zone the box's light round it; idle, the file upload; the test stream says so on the soft
    // ai: fill. The file's look stays over the surface until the first picture is presented (2026-10-07): a SurfaceView is
    // ai: black from its making until its first frame.
    @Composable
    override fun CodeArea(modifier: Modifier) {
        val sending = sending()
        val shown = sending && s.shown
        BoxWithConstraints(modifier.clipToBounds().background(if (shown) colourOfRgb(s.paper) else if (uploading()) Bg else Soft), contentAlignment = Alignment.Center) {
            // ai: an export with its codes hidden: no surface, the line in their place
            if (s.blind) { CodesHiddenNote(); return@BoxWithConstraints }
            if (sending) AndroidView({ ctx -> SurfaceView(ctx).apply { holder.addCallback(s.holder) } }, Modifier.fillMaxSize().padding(maxHeight * s.edgeShare.toFloat()))
            // ai: Source Stream (2026-11-18): the stream file chosen (one document), its size on its line (its format the greyed Code's)
            if (s.playing) {
                val st = s.stream
                if (uploading()) Upload(listOf(Act("File", icon = Icons.file) { a.pickStream() }),
                    listOfNotNull(st?.let { UploadItem("stream", it.name, Readout.bytes(it.size), false) }),
                    enabled = !sending, row = true, onRemove = { s.clearStream() }, onClear = { s.clearStream() },
                    total = st?.let { Readout.bytes(it.size) } ?: "")
                return@BoxWithConstraints
            }
            // ai: the items, then a tile a read under way (loading, its counts read each tick, its x cancelling it); an item
            // ai: added since the bundle was made loading too while it is made; the total the choice's once made, the
            // ai: bytes found so far while picks are read (2026-11-16)
            ticking(s.walking.isNotEmpty())
            val total = if (!s.reading && s.choice != null && s.size > 0) s.size
                else (s.items.sumOf { it.size } + s.walking.sumOf { it.bytes }).takeIf { s.items.isNotEmpty() || s.walking.isNotEmpty() }
            if (uploading()) Upload(listOf(Act("File", icon = Icons.file) { a.pickFile() }, Act("Folder", icon = Icons.folder) { a.pickFolder() },
                    Act("Media", icon = Icons.image) { a.pickMedia() }),
                s.items.map { UploadItem(it.key, it.name, if (it.dir) filesText(it.files) else Readout.bytes(it.size), it.dir,
                    loading = s.reading && it.key !in s.madeFrom) } +
                    s.walking.map { UploadItem(it.key, it.name, if (it.dir) filesText(it.files) else Readout.bytes(it.bytes), it.dir, loading = true) },
                enabled = !sending, row = true,
                onRemove = { s.remove(it) }, onClear = { s.clear() }, total = total?.let { Readout.bytes(it) } ?: "")
            else if (!shown) TestStreamNote()
        }
    }

    companion object {
        // ai: Spacing (2026-10-31, the desktop's and the web's name): the gap between two codes' rings plus their two quiet zones
        val SPACING_PAST get() = 2 * Ladder.QUIET
    }
}

// ai: Margin's bounds and default in modules, the web's (send.mjs marginOf) and the desktop's (Room.kt)
private const val MARGIN_MAX = 34
private const val MARGIN_DEFAULT = 8

// ai: The lab line (the web's #tx, its first lines): the format, where it is painted, the rate shown and a frame's paint,
// ai: and why not the GPU where auto fell back; for a file its own size and the bytes that go, and which pass shows;
// ai: empty before a first send.
private fun sendLab(s: SendState): String {
    val st = s.stats
    if (st.label.isEmpty()) return ""
    return "${st.label} on the ${if (st.painter == "gpu") "GPU" else "CPU"}, %.1f frames/s, paint %.1f ms a frame".format(Locale.ROOT, st.shownFps, st.paintMs) +
        (if (st.gpuRing) "\nposted ${st.posted}, held {${st.held}}, late ${st.late}, behind ${st.behind}, ${st.filled} of ${st.slots} buffers filled" else "") +
        (if (s.refused.isNotEmpty()) "\nthe window's queue: the vsync present refused (${s.refused})" else "") +
        (if (!s.test && s.size > 0) "\nfile ${s.size} B" + (if (s.compressed in 1 until s.size) ", ${s.compressed} B packed (zstd)" else "") +
            (if (st.pass > 0) ", pass ${floor(st.pass).toInt()}" else "") + (if (st.seed >= 0) ", seed ${st.seed}" else "") else "") +
        if (st.painter == "cpu" && s.painter != "cpu" && st.gpuWhy.isNotEmpty()) "\nnot the GPU: ${st.gpuWhy}" else ""
}
