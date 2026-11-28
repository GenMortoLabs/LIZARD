package dev.lizard.desktop

import androidx.compose.foundation.Image
import androidx.compose.runtime.withFrameNanos
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import dev.lizard.readout.Readout
import dev.lizard.ui.Access
import dev.lizard.ui.Act
import dev.lizard.ui.ChipChoice
import dev.lizard.ui.focusSetting
import dev.lizard.ui.Code
import dev.lizard.ui.ColumnWidth
import dev.lizard.ui.FoldKey
import dev.lizard.ui.fileLimitSetting
import dev.lizard.ui.Folds
import dev.lizard.ui.Icons
import dev.lizard.ui.Press
import dev.lizard.ui.RECV_FOLDS
import dev.lizard.ui.SEND_FOLDS
import dev.lizard.ui.ReceiveUpload
import dev.lizard.ui.UploadItem
import dev.lizard.ui.ReceiveHost
import dev.lizard.ui.RunState
import dev.lizard.ui.RxPhase
import dev.lizard.ui.Setting
import dev.lizard.ui.Slide
import dev.lizard.ui.Typed
import dev.lizard.ui.Warn
import dev.lizard.ui.lockedRates
import dev.lizard.ui.phaseLockSetting
import dev.lizard.ui.replaySizeSetting
import dev.lizard.ui.greyedUnless
import dev.lizard.ui.runLine
import java.util.Locale
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.roundToInt
import dev.lizard.ui.Screen

// ai: The tool screens' folds and rail on the desktop, under the keys Prefs kept them by; Home's lists' folds (its
// ai: narrow window's column, 2026-11-07) here, kept in Prefs as the others; the settings folds by topic (2026-11-12,
// ai: lizard-ui RECV_FOLDS and SEND_FOLDS) under their keys' names (Prefs.foldOpen)
class DesktopFolds(private val app: App) : Folds {
    private val r get() = app.recv
    private val s get() = app.send
    private var unfinishedOpen by mutableStateOf(Prefs.homeUnfinishedOpen)
    private var filesOpen by mutableStateOf(Prefs.homeFilesOpen)
    private val topics = mutableStateMapOf<FoldKey, Boolean>().apply { for ((k, _) in RECV_FOLDS + SEND_FOLDS) put(k, Prefs.foldOpen(k.name)) }
    override fun open(k: FoldKey) = when (k) {
        FoldKey.RecvExperimental -> r.experimentalOpen; FoldKey.RecvTools -> r.toolsOpen
        FoldKey.SendExperimental -> s.experimentalOpen; FoldKey.SendTools -> s.toolsOpen
        FoldKey.Collapsed -> s.collapsed   // ai: one for both screens (2026-11-07), kept as Send's was (Prefs.collapsed)
        FoldKey.HomeUnfinished -> unfinishedOpen; FoldKey.HomeFiles -> filesOpen
        else -> topics[k] == true
    }
    override fun toggle(k: FoldKey) = when (k) {
        FoldKey.RecvExperimental -> r.toggleExperimental(); FoldKey.RecvTools -> r.toggleTools()
        FoldKey.SendExperimental -> s.toggleExperimental(); FoldKey.SendTools -> s.toggleTools()
        FoldKey.Collapsed -> s.toggleRail()
        FoldKey.HomeUnfinished -> { unfinishedOpen = !unfinishedOpen; Prefs.homeUnfinishedOpen = unfinishedOpen; Unit }
        FoldKey.HomeFiles -> { filesOpen = !filesOpen; Prefs.homeFilesOpen = filesOpen; Unit }
        else -> { val v = topics[k] != true; topics[k] = v; Prefs.setFoldOpen(k.name, v) }
    }
}

// ai: The column's width on the desktop (2026-10-31: dragged as the phone's): the web's 20rem until its edge is dragged,
// ai: kept in Prefs (sideDp), one width for Receive and Send.
// ai: One floor for both too (columnFloor, 2026-11-07), counting Send's Fullscreen (fullscreen).
// ai: Its edge a sash (2026-11-01): pulled under half the floor it closes to the rail, out from the rail it opens; no
// ai: collapse button.
class DesktopColumn : ColumnWidth {
    override var dp by mutableStateOf(Prefs.sideDp)
    override var dragging by mutableStateOf(false)
    override val sash = true
    override val fullscreen = true
    override fun default(screen: Dp) = 320.dp
    override fun save() { Prefs.sideDp = dp }
}

// ai: Receive on the desktop (the screen is ../lizard-ui's ReceiveScreen): the receive session's state (ReceiveState),
// ai: the camera's settings as the camera lists them (its modes, its zoom, exposure and gain where it has them), a
// ai: phone by its address, an upload; the preview the session's crop pulled as a bitmap; a received file's Open and
// ai: Show in folder
class DesktopReceive(private val app: App) : ReceiveHost {
    private val r get() = app.recv
    // ai: Resolution's thumb while it is dragged (its index in the camera's sizes), the mode asked for at the release
    private var resAt by mutableStateOf<Int?>(null)
    override val folds = app.folds
    override val width = app.column
    override val canPortrait = false
    override val swapInColumn = true
    override fun goHome() = app.go(Screen.Home)
    override fun goOther() = app.go(Screen.Send)
    // ai: full screen, the window's (FullScreen.kt, 2026-11-13, as Send's): the camera alone, its edge strip and the
    // ai: column over it
    override fun toggleFull() = app.full.toggle()
    override val alone get() = app.full.on
    override val areaModifier get() = edgeModifier(app.full)
    override val line get() = r.line
    override val showStats get() = r.showStats
    override val heat: Warn? get() = r.testHeat   // ai: none of the desktop's own (the hook's stand-in alone)
    override val note get() = r.driverNote.ifEmpty { r.fileNote }
    override fun clearNote() { if (r.driverNote.isNotEmpty()) r.driverNote = "" else r.fileNote = "" }
    override val running get() = r.running
    override val starting get() = r.phase == RxPhase.Starting
    override val startable get() = r.startable
    // ai: the file camera's choice in the camera's place while it is idle (Send's File and Folder; a folder's line its
    // ai: files' count, as Send's)
    override val upload get() = if (!r.fileCamera || r.running) null else ReceiveUpload(
        listOf(Act("File", icon = Icons.file) { r.chooseFiles() }, Act("Folder", icon = Icons.folder) { r.chooseFolders() }),
        r.picks.map { UploadItem(it.key, it.file.name, if (it.dir) "${it.files} ${if (it.files == 1) "file" else "files"}" else Readout.bytes(it.size), it.dir) },
        if (r.picks.isEmpty()) "" else Readout.bytes(r.picks.sumOf { it.size }), true, { r.removeFile(it) }, { r.clearFiles() })
    override fun toggleCamera() = r.toggle()
    // ai: a phone with no USB driver chosen (Windows, UsbDriver): its one action in Start's place
    override val access get() = r.driverFor?.let { Access(Act(if (r.driverBusy) "Installing the USB driver" else "Install USB driver") { r.installDriver() }) }
    // ai: the file's actions from the moment the receiver holds it, acting on its entry once filed (2026-11-02: the row
    // ai: came a frame or more after the camera stopped, Start solid in between)
    override val kept get() = if (!r.holds) null else listOf(Act("Open", icon = Icons.open) { r.kept?.let { Received.open(it.file) } },
        Act("Show in folder", icon = Icons.folder) { r.kept?.let { Received.show(it.file) } })
    override val keptName get() = r.kept?.name ?: r.rx.name
    // ai: the rate only while the figures are this stream's (ReceiveState.live), none with the camera off
    private val reading get() = r.on && ((r.rx.hasFile && !r.rx.verified) || r.testing)
    override val railRate get() = if (reading && r.live) r.rx.goodputKBs else null
    override val railPct get() = if (reading && !r.testing) Readout.fraction(r.rx) else null
    override fun cropRatio(portrait: Boolean) = r.cropRatio
    override val twoToOne get() = r.layout == "2:1"
    override val off get() = if (r.phase == RxPhase.Idle || r.phase is RxPhase.Error) "Camera off" else ""
    override val waiting get() = Readout.gettingReady(r.on, r.phase == RxPhase.Starting, r.phase == RxPhase.Loading, r.rx)
    // ai: the crop as the decoder reads it (Session.preview, grey), fitted into the box
    @Composable
    override fun Picture(modifier: Modifier, portrait: Boolean) {
        // ai: the newest frame pulled at each frame the window draws, while the camera reads (none otherwise: the loop
        // ai: asks for a frame every refresh)
        LaunchedEffect(r.on) { if (r.on) while (true) { withFrameNanos { }; r.pull() } }
        r.preview?.let { Image(it, contentDescription = null, modifier, contentScale = ContentScale.Fit, filterQuality = FilterQuality.Low) }
    }

    // ai: Settings by topic (2026-11-12, lizard-ui RECV_FOLDS; one fold before, the web's #dev): the camera (with Crop since
    // ai: 2026-11-13, a Code fold's before), Performance (the decoder; titled Decoder until 2026-11-13); chips, a slider or a menu each (lizard-ui Settings.kt: the menus Camera and Resolution, a webcam's
    // ai: sizes a long list), the camera's controls where it has them
    override val settings: Map<FoldKey, List<Setting>> get() {
        val ci = r.info
        val m = r.mode
        val camera = mutableListOf<Setting>()
        val decoder = mutableListOf<Setting>()
        // ai: GPU acceleration (2026-11-16; Decoder, GPU and CPU, before): On the GPU decoder, Off the C; with neither chosen the
        // ai: decoder is auto's and the one it runs on is shown
        decoder += ChipChoice("GPU acceleration", if (r.decoder == "auto") r.autoRan.ifEmpty { "GPU" }.lowercase() else r.decoder, listOf("gpu" to "On", "cpu" to "Off")) { r.chooseDecoder(it) }
        // ai: the cameras as chips (2026-11-27, a menu before), the list read as they first
        // ai: show (the menu read it as it opened); the file camera's chip File (its files are the camera area's,
        // ai: ReceiveState.picks)
        camera += ChipChoice("Camera", r.driverFor?.id ?: if (r.fileCamera) "file:" else r.camera.ifEmpty { r.cameras.firstOrNull()?.id ?: "" }, r.cameraOptions,
            onShow = { r.refreshCameras() }) { r.chooseCameraOption(it) }
        if (r.usb?.installed == true) camera += Press(Act("Remove USB driver") { r.removeDriver() }, enabled = !r.driverBusy)
        // ai: a phone by its address (ReceiveState.askAddress): asked for, or the camera already one
        if (r.askAddress || r.typedPhone != null)
            camera += Typed("Phone address", r.typedPhone?.removePrefix("phone:")?.removeSuffix(":${ReceiveState.PHONE_PORT}").orEmpty(), "IP address") { r.choosePhoneAddress(it) }
        // ai: the sizes and rates the camera offers, once one has been opened. Greyed at the camera's own (lizard-ui
        // ai: greyed, 2026-11-18; hidden before) for a phone or an upload, whose frames are a camera's crop already
        // ai: (cam/phone.cpp, upload.cpp), not a UVC device's modes, and for a file, whose one mode is its frames' size
        if (ci != null && m != null) {
            val own = !r.fixed && !r.played
            // ai: Resolution a slider over the camera's sizes, smallest to largest (2026-11-27, a menu before: a spectrum is a
            // ai: slider), its value the size under the thumb while it moves, the mode asked for at the release alone
            // ai: (resAt: a camera's mode is a reopen, not a step a drag passes through)
            val sizes = ci.modes.distinctBy { it.size }.sortedBy { it.w.toLong() * it.h }
            val at = resAt ?: sizes.indexOfFirst { it.size == m.size }.coerceAtLeast(0)
            camera += greyedUnless(own && sizes.size > 1, Slide("Resolution", sizes.getOrNull(at)?.let { "${it.w} \u00d7 ${it.h}" } ?: "", at.toFloat(),
                0f..maxOf(1, sizes.size - 1).toFloat(), maxOf(0, sizes.size - 2), done = {
                    resAt?.let { i -> sizes.getOrNull(i)?.let { if (it.size != m.size) r.chooseRes(it.size) } }; resAt = null
                }) { v -> resAt = v.roundToInt().coerceIn(0, sizes.size - 1) })
            // ai: the pixel formats at this size, greyed where there is no choice (a webcam's uncompressed one against its
            // ai: Motion-JPEG is one)
            val formats = ci.modes.filter { it.size == m.size }.map { it.format }.distinct()
            camera += greyedUnless(own && formats.size > 1, ChipChoice("Format", m.format, formats.map { it to it }) { r.chooseFormat(it) })
            // ai: Phase lock (2026-11-08), above the rates: On or Off on a camera that can delay a capture (Aravis on its
            // ai: software trigger), greyed "Not supported" on one that cannot (UVC); with it on, the rates at most 60
            val locks = ci.lockBar.isEmpty()
            camera += greyedUnless(own, phaseLockSetting(r.lockOn, locks) { r.chooseLock(it) })
            val rates = lockedRates(ci.modes.filter { it.size == m.size && it.format == m.format }.map { it.fps }.distinctBy { ReceiveState.fpsText(it) }.sorted(),
                locks && r.lockOn)
            camera += greyedUnless(own, ChipChoice("Frame rate", ReceiveState.fpsText(m.fps), rates.map { ReceiveState.fpsText(it) to ReceiveState.fpsText(it) }) { v ->
                rates.firstOrNull { ReceiveState.fpsText(it) == v }?.let { r.chooseFps(it) }
            })
        }
        // ai: a phone crops on its side, an upload was cropped when recorded (the receiver takes their crop): Crop greyed
        // ai: at theirs (1:1, 2:1; Codes, 1 and 2, from 2026-11-09 to 11-13), and the camera's controls where it lists any
        camera += greyedUnless(!r.fixed, ChipChoice("Crop", r.layout, listOf("1:1" to "1:1", "2:1" to "2:1")) { r.chooseLayout(it) })
        ci?.control("zoom")?.let { camera += greyedUnless(!r.fixed, zoom(it)) }
        // ai: Focus (2026-11-16, lizard-ui focusSetting): Auto, the camera's own autofocus, then by hand in its units
        ci?.control("focus")?.takeIf { it.max > it.min }?.let { c ->
            camera += greyedUnless(!r.fixed, focusSetting(c.min, c.max, r.focus, c.canAuto, dioptres = false) { v -> r.focusTo(v?.let { snap(c, it) }) })
        }
        ci?.control("exposure")?.let { camera += greyedUnless(!r.fixed, exposure(it)) }
        ci?.control("gain")?.let { camera += greyedUnless(!r.fixed, gain(it)) }
        // ai: the most frames a GPU launch takes: greyed for the C, which decodes a frame at a time
        // ai: Smart decoding (2026-11-27): the LDPC's learned stop on either decoder, or off the classical decode
        decoder += ChipChoice("Smart decoding", if (r.smartOn) "on" else "off", listOf("on" to "On", "off" to "Off")) { r.chooseSmart(it == "on") }
        decoder += greyedUnless(!r.cpu, Slide("Batch size", "${r.batch}", r.batch.toFloat(), 1f..32f, 30, done = { r.commitBatch() }) { r.chooseBatch(it.roundToInt()) })
        // ai: Largest file (2026-11-15), Performance's last since 2026-11-28 (a Files fold of its own before)
        decoder += fileLimitSetting(r.fileGb) { r.chooseFileGb(it) }
        return mapOf(FoldKey.RecvCamera to camera, FoldKey.RecvPerformance to decoder)
    }

    // ai: Zoom (UVC zoom_absolute), live: shown as a ratio of its least ("1.5x") where it starts above 0
    private fun zoom(c: ReceiveState.Control): Slide {
        val z = (r.zoom ?: c.value).coerceIn(c.min, c.max)
        val label = when {
            c.unit == "x" -> String.format(Locale.ROOT, "%.1fx", z)
            c.min > 0 -> String.format(Locale.ROOT, "%.1fx", z / c.min)
            else -> String.format(Locale.ROOT, "%.0f", z)
        }
        return Slide("Zoom", label, z.toFloat(), c.min.toFloat()..c.max.toFloat(), stepsOf(c)) { r.zoomTo(snap(c, it.toDouble())) }
    }

    // ai: Exposure in us on a log scale (a camera's range spans decades: 10 us to seconds), live; its first step the
    // ai: camera's own (Auto) where the camera can expose by itself, which is the default
    private fun exposure(c: ReceiveState.Control): Slide {
        val lo = maxOf(c.min, 1.0); val hi = maxOf(c.max, lo + 1)
        val first = if (c.canAuto) 1 else 0
        val n = EXPOSURE_STEPS
        fun usAt(x: Int) = snap(c, lo * exp(ln(hi / lo) * (x - first).toDouble() / (n - first)))
        fun xOf(us: Double) = first + ((ln(us.coerceIn(lo, hi) / lo) / ln(hi / lo)) * (n - first)).roundToInt()
        val us = r.exposure
        val x = if (us == null) (if (c.canAuto) 0 else xOf(c.value)) else xOf(us)
        val label = if (us == null && c.canAuto) "Auto" else usText(us ?: c.value)
        return Slide("Exposure", label, x.toFloat(), 0f..n.toFloat(), n - 1) { v ->
            val k = v.roundToInt()
            if (k < first) r.exposureTo(null) else r.exposureTo(usAt(k))
        }
    }

    // ai: Gain (where the camera lists one: a UVC camera's, the simulated camera's; in its units, dB where it names none),
    // ai: live; its first step the camera's own (Auto) where it can set its gain by itself
    private fun gain(c: ReceiveState.Control): Slide {
        val g = r.gain
        val unit = c.unit.ifEmpty { "dB" }
        val label = if (g == null && c.canAuto) "Auto" else String.format(Locale.ROOT, "%.1f %s", g ?: c.value, unit)
        val span = c.max - c.min
        val n = 100
        val first = if (c.canAuto) 1 else 0
        val x = if (g == null) (if (c.canAuto) 0 else first + ((c.value - c.min) / span * (n - first)).roundToInt()) else first + ((g - c.min) / span * (n - first)).roundToInt()
        return Slide("Gain", label, x.toFloat(), 0f..n.toFloat(), n - 1) { v ->
            val k = v.roundToInt()
            if (k < first) r.gainTo(null) else r.gainTo(snap(c, c.min + span * (k - first) / (n - first)))
        }
    }

    override val experimental: List<Setting> get() = emptyList()

    // ai: Developer Tools: Show statistics, Save replays and its runs; under Show statistics the runs, the lab line and the
    // ai: readout
    override val tools: List<Setting> get() {
        val out = mutableListOf<Setting>()
        out += ChipChoice("Show statistics", r.showStats, listOf(true to "On", false to "Off")) { r.chooseStats(it) }
        // ai: greyed for a file (no light is captured); Replay size greyed while Save replays is off
        out += greyedUnless(!r.played, ChipChoice("Save replays", r.replays, listOf(true to "On", false to "Off")) { r.chooseReplays(it) })
        out += greyedUnless(!r.played && r.replays, replaySizeSetting(r.replayMb) { r.chooseReplayMb(it) })
        if (r.showStats) {
            for (run in r.runs) {
                out += Code(runLine(run), 12)
                if (run.state == RunState.Ready) out += Press(Act("Show in folder") { Received.show(run.file) })
            }
            r.lab.let { if (it.isNotEmpty()) out += Code(it, 13) }
            out += Code(r.readout, 12)
        }
        return out
    }

    companion object {
        private const val EXPOSURE_STEPS = 100
        // ai: a slider's steps over a control's range: its own step where that makes 200 or fewer, else a continuous slider
        private fun stepsOf(c: ReceiveState.Control): Int {
            if (c.step <= 0) return 0
            val n = ((c.max - c.min) / c.step).roundToInt() - 1
            return if (n in 0..200) n else 0
        }
        private fun snap(c: ReceiveState.Control, v: Double): Double {
            val x = if (c.step > 0) c.min + ((v - c.min) / c.step).roundToInt() * c.step else v
            return x.coerceIn(c.min, c.max)
        }
        private fun usText(us: Double) = when {
            us < 1000 -> "${us.roundToInt()} us"
            us < 1e6 -> String.format(Locale.ROOT, "%.2f ms", us / 1e3)
            else -> String.format(Locale.ROOT, "%.2f s", us / 1e6)
        }
    }
}
