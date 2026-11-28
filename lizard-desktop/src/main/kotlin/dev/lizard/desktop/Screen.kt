@file:OptIn(ExperimentalFoundationApi::class, ExperimentalComposeUiApi::class)

package dev.lizard.desktop

import dev.lizard.lib.Ladder
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.draganddrop.dragAndDropTarget
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.draganddrop.DragAndDropEvent
import androidx.compose.ui.draganddrop.DragAndDropTarget
import androidx.compose.ui.draganddrop.awtTransferable
import java.awt.datatransfer.DataFlavor
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Modifier
import androidx.compose.ui.awt.SwingPanel
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt
import dev.lizard.ui.*
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.onSizeChanged
import dev.lizard.readout.Readout
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize

// ai: Send on the desktop (the screen is ../lizard-ui's SendScreen): the sender's state (SendState), the desktop's
// ai: settings (Ring, Size), Fullscreen beside Start, the code area the presenter's
// ai: heavyweight AWT canvas (CodeCanvas: its idle look and the upload painted by AWT, since nothing of Compose draws
// ai: over it), drops anywhere in the window (2026-10-23); full screen and its edge strip are FullScreen.kt's
class DesktopSend(private val app: App) : SendHost {
    private val s get() = app.send
    override val folds = app.folds
    override val width = app.column
    override val canPortrait = false
    override val swapInColumn = true
    override fun goHome() = app.go(Screen.Home)
    override fun goOther() = app.go(Screen.Receive)
    override val busy get() = s.sending
    override val on get() = s.phase == SendState.Phase.On
    override val canStart get() = s.canStart
    override fun start() = s.start()
    override fun stop() = s.stop()
    // ai: none while an export runs with no screen (nothing shown to hold)
    override fun toggleFull() = app.full.toggle()
    // ai: what goes as elements (SendState.details: Show statistics, Receive's own setting, names the rows it adds), the
    // ai: error a popup (2026-11-07; the state line before); a pick being read is its tile's on the card (CodeArea)
    override val details get() = s.details(app.recv.showStats)
    override val error get() = (s.phase as? SendState.Phase.Error)?.why ?: ""
    override fun clearError() { if (s.phase is SendState.Phase.Error) s.phase = SendState.Phase.Idle }
    override val heat: Warn? = null
    override val railCapacity get() = s.capacityKBs
    // ai: the settings by topic (2026-11-12, lizard-ui SEND_FOLDS; one list from 2026-11-01, headed Code and Display from
    // ai: 2026-10-23): what the symbol carries and where it sits (Layout's own fold until 2026-11-13), how often its blocks
    // ai: change, how this machine paints it
    override val settings: Map<FoldKey, List<Setting>> get() {
        // ai: what a stream fixes (Source Stream: its format and rate, greyed at its own; lizard-ui greyed) and what an
        // ai: export holds while it runs (the format: a configure ends it)
        val sm = if (s.playing) s.stream?.meta else null
        val streamed = s.playing
        val held = streamed || s.exportDetails != null && s.sending
        val vBlocks = sm?.blocks ?: s.blocks
        val vRing = sm?.ring ?: (if (s.ring == -1) Ladder.RING_DEFAULT else s.ring)
        val vCodes = sm?.codes ?: s.codes
        val vFps = sm?.fps ?: s.fps
        // ai: Blocks a frame (send.html #blocks): a version 1 to 72, committed on release (its first step auto until
        // ai: 2026-11-07); Blocks or Density and the ring's names by Show statistics (lizard-ui SendRows, 2026-11-07); in the
        // ai: Band since 2026-11-28 (Code's first row before), over the band its blocks split
        val density = greyedUnless(!held, Slide(SendRows.blocksTitle(stats), SendRows.blocksText(Native.blocksFor(Ladder.STEP * vBlocks), stats), vBlocks.toFloat(),
            Ladder.VERSION_MIN.toFloat()..Ladder.VERSION_MAX.toFloat(), Ladder.VERSION_MAX - Ladder.VERSION_MIN - 1, done = { s.repick() }) { s.chooseBlocks(it.roundToInt()) })
        return mapOf(
        FoldKey.SendCode to listOfNotNull(
            // ai: the rings alone (2026-10-05): none chosen shows the default
            greyedUnless(!held, ChipChoice("Ring", vRing, SendRows.rings(stats)) { s.chooseRing(it) }),
            // ai: two codes side by side for the receiver's 2:1 crop (send.html #codes)
            greyedUnless(!held, ChipChoice("Codes", vCodes, SendRows.CODES) { s.chooseCodes(it) }),
            // ai: greyed with one code (lizard-ui greyed), and for a stream (its spacing its own)
            greyedUnless(vCodes == 2 && !held, Slide("Spacing", "${s.spacing} modules", s.spacing.toFloat(), Room.SPACING_MIN.toFloat()..Room.SPACING_MAX.toFloat(),
                Room.SPACING_MAX - Room.SPACING_MIN - 1, done = { s.repick() }) { s.chooseSpacing(it.roundToInt()) }),
            Slide("Margin", "${s.margin} modules", s.margin.toFloat(), Ladder.QUIET.toFloat()..Room.MARGIN_MAX.toFloat(), Room.MARGIN_MAX - Ladder.QUIET - 1,
                done = { s.repick() }) { s.chooseMargin(it.roundToInt()) },
            Slide("Size", "${s.size}%", s.size.toFloat(), 25f..100f, 74, done = { s.commitSize() }) { s.chooseSize(it.roundToInt()) },
            // ai: the code's ink and paper (lizard-ui Colours, 2026-11-16), applied at once (a stream's too)
            Colours(s.ink, s.paper) { i, p -> s.chooseColours(i, p) }),
        // ai: the Band (lizard-ui Band, 2026-11-27; Refresh's FPS and six sliders before): FPS (chips under VSync, a slider
        // ai: without it) over the frame's band, each code rate's region its share of the layout painted (the default
        // ai: senders' or the shares typed, SendState.shares), its hints typed in tenths of a percent
        // ai: (SendState.chooseShares), its Refresh delay a region of the Refresh band under it; a stream's greyed at its own
        FoldKey.SendRefresh to listOf(Band(
            if (s.vsync) ChipChoice("FPS", vFps, (SendRows.FPS + vFps).distinct().map { it to "$it" }) { s.chooseFps(it); s.commitFps() }
            else Slide("FPS", "$vFps", vFps.toFloat(), 1f..60f, 58, done = { s.commitFps() }) { s.chooseFps(it.roundToInt()) },
            s.refresh, vBlocks, if (sm != null) null else s.shares, chooseShares = { s.chooseShares(it) }, density = density) { r, v -> s.chooseRefresh(r, v) }
            .let { if (held) greyed(it) else it }),
        // ai: Control (2026-11-18; Stream that day until renamed; lizard-ui controlSettings; its Test stream Developer
        // ai: Tools' since 2026-11-27)
        FoldKey.SendControl to controlSettings(s.test, s.source, s.export, s.cycles, if (s.export && s.canExport) s.exportSize else "", s.exportLimit, s.hideCodes, s.canExport, s.sending,
            { s.chooseSource(it) }, { s.chooseExport(it) }, { s.chooseCycles(it) }, { s.chooseExportLimit(it) }, { s.chooseHideCodes(it) }),
        FoldKey.SendPerformance to listOf(
            // ai: GPU acceleration (2026-11-16; Encoder, GPU and CPU, before: the CPU prepares a file's source blocks either way, the
            // ai: GPU paints and makes each frame's blocks where it is on): with neither chosen the encoder is auto's and the
            // ai: painter running is the chip marked (On before a first send); a choice takes that one outright; greyed
            // ai: Off for a stream, which paints nothing (its frames unpacked on the CPU)
            greyedUnless(!streamed, ChipChoice("GPU acceleration", if (streamed) "cpu" else if (s.enc == "auto") s.painterNow.ifEmpty { "gpu" } else s.enc,
                listOf("gpu" to "On", "cpu" to "Off")) { s.chooseEnc(it) }),
            ChipChoice("VSync", s.vsync, listOf(true to "On", false to "Off")) { s.chooseVsync(it) },
            // ai: Scaling (2026-11-17): the blit's linear filter, Lanczos-3, or the picture's own pixels (SendState.chooseScaling)
            ChipChoice("Scaling", s.scaling, listOf("bilinear" to "Bilinear", "lanczos" to "Lanczos", "none" to "None")) { s.chooseScaling(it) }))
    }
    // ai: lab arms a user may try: none today (the animated header, Header, in Refresh from 2026-11-15 to 11-19; Exclusive fullscreen, the
    // ai: one before, deleted 2026-11-13); the fold drawn only where it holds a setting
    override val experimental: List<Setting> get() = emptyList()
    // ai: Show statistics, Receive's setting (ReceiveState.showStats, Prefs.Rx.stats), one switch for both screens (2026-11-07)
    private val stats get() = app.recv.showStats
    override val tools: List<Setting> get() = listOf(
        ChipChoice("Show statistics", app.recv.showStats, listOf(true to "On", false to "Off")) { app.recv.chooseStats(it) },
        testStreamSetting(s.test, s.sending) { s.chooseTest(it) },
        seedSetting(s.seed) { s.chooseSeed(it) })
    override val readout get() = s.readout.takeIf { it.isNotEmpty() }?.let { Code(it, 12) }
    // ai: full screen: the code alone (2026-10-23, as the web's and the app's; FullScreen.kt, Receive's too since
    // ai: 2026-11-13), the edge strip's collapser opening the column over it (FullScreen.sideOver)
    override val alone get() = app.full.on
    override val areaModifier get() = edgeModifier(app.full)
    override val codeAloneInPlace = true
    override val edgeTap = false
    override val codePadding = 0.dp
    // ai: the column's margin the edge's whole strip: the canvas begins past it, so a drag of the edge is Compose's from
    // ai: its start (a run made a still at it takes the canvas out of the window, which ended a drag it had)
    override val edgeRoom = EdgeStrip
    override val codeFill get() = s.codeFill
    override fun codeSize(maxWidth: Dp, maxHeight: Dp, portrait: Boolean): DpSize? = null
    // ai: files and folders dropped anywhere in the window are added as on the code area (SendState.dropped), the area's
    // ai: outline shown while a drag is over the window (2026-10-23)
    private val drops = object : DragAndDropTarget {
        override fun onEntered(event: DragAndDropEvent) = s.dragging(true)
        override fun onExited(event: DragAndDropEvent) = s.dragging(false)
        override fun onEnded(event: DragAndDropEvent) = s.dragging(false)
        override fun onDrop(event: DragAndDropEvent): Boolean { s.dragging(false); return s.dropped(event.awtTransferable) }
    }
    override val rootModifier: Modifier = Modifier.dragAndDropTarget({ it.awtTransferable.isDataFlavorSupported(DataFlavor.javaFileListFlavor) }, drops)

    // ai: The code area (2026-11-02, as the phone's): idle, Compose's, the file upload in a column at most 576 dp wide,
    // ai: centred, what goes named under its card (the AWT canvas painted it until then), or the test stream's note; a
    // ai: drag's outline over it. While codes play the canvas (a window of its own, the presenter's) in its place, from
    // ai: the presenter's start to its end; resized by hand, the picture as a still (`Stamped`) until the canvas is
    // ai: back. Its size, laid out here, is the room the format is picked from (SendState.areaChanged); in full screen
    // ai: the pointer near its left edge shows the edge strip (areaModifier; the canvas hears that while shown). The
    // ai: column's edge held makes a still of a run until it is let go (SendState.edgeHolding).
    @Composable
    override fun CodeArea(modifier: Modifier) {
        val dragging = width.dragging
        LaunchedEffect(dragging) { s.edgeHolding(dragging) }
        Box(modifier.onSizeChanged { s.areaChanged(it.width, it.height) }) {
            val stamp = s.stamp
            if (s.canvas.shown) SwingPanel(background = s.codeFill, factory = { s.canvas }, modifier = Modifier.fillMaxSize())
            else if (stamp != null) Stamped(stamp, s.size / 100f, s.edgeShare, s.paper, fit = s.scaling != "none")
            else if (s.blind) CodesHiddenNote()   // ai: an export with its codes hidden: the line in their place
            else if (s.playing) {
                // ai: Source Stream (2026-11-18): the stream file chosen (one .lizard), its size on its line (its format the greyed Code's)
                val st = s.stream
                Upload(listOf(Act("File", icon = Icons.file) { s.chooseStream() }),
                    listOfNotNull(st?.let { UploadItem("stream", it.file.name, Readout.bytes(it.file.length()), false) }),
                    enabled = !s.sending, row = false, onRemove = { s.clearStream() }, onClear = { s.clearStream() },
                    column = 576.dp, total = st?.let { Readout.bytes(it.file.length()) } ?: "")
                if (s.dragOver) DropOutline()
            }
            else {
                // ai: the items, then a tile a walk under way (loading, its counts read each tick, its x cancelling it); an
                // ai: item added since the bundle was made loading too while it is made; the total the choice's once
                // ai: made, the bytes found so far while picks are read (2026-11-16)
                ticking(s.walking.isNotEmpty())
                val total = s.choice?.takeIf { !s.reading }?.size
                    ?: (s.items.sumOf { it.size } + s.walking.sumOf { it.bytes }).takeIf { s.items.isNotEmpty() || s.walking.isNotEmpty() }
                if (s.test) TestStreamNote()
                else Upload(listOf(Act("File", icon = Icons.file) { s.chooseFile() }, Act("Folder", icon = Icons.folder) { s.chooseFolder() }),
                    s.items.map { UploadItem(it.key, it.name, if (it.dir) filesText(it.files) else Readout.bytes(it.size), it.dir,
                        loading = s.bundleNow && it.key !in s.bundled) } +
                        s.walking.map { UploadItem(it.key, it.name, filesText(it.files), dir = true, loading = true) },
                    enabled = !s.sending, row = false, onRemove = { s.remove(it) }, onClear = { s.clearPicks() },
                    column = 576.dp, total = total?.let { Readout.bytes(it) } ?: "")
                if (s.dragOver) DropOutline()
            }
        }
    }
}

// ai: the picture a run showed as a resize began (SendState.stamp), placed as the presenter places it: on the paper,
// ai: centred, the largest that fits with the edge's light round it (edge, a share of its height, each side), times
// ai: the Size share, stretched linearly
@Composable
private fun Stamped(st: SendState.Stamp, share: Float, edge: Float, paper: Int, fit: Boolean) = Canvas(Modifier.fillMaxSize().background(colourOfRgb(paper))) {
    // ai: as the presenter places it: fitted times Size, or with Scaling None at its own pixels, its middle where smaller
    val e = 2 * edge * st.h
    val scale = if (fit) minOf(size.width / (st.w + e), size.height / (st.h + e)) * share.coerceIn(0.25f, 1f) else 1f
    val dw = minOf(size.width, st.w * scale).roundToInt()
    val dh = minOf(size.height, st.h * scale).roundToInt()
    if (dw <= 0 || dh <= 0) return@Canvas
    val src = if (fit) IntOffset.Zero else IntOffset((st.w - dw) / 2, (st.h - dh) / 2)
    drawImage(st.image, srcOffset = src, srcSize = if (fit) IntSize(st.w, st.h) else IntSize(dw, dh),
        dstOffset = IntOffset(((size.width - dw) / 2).toInt(), ((size.height - dh) / 2).toInt()),
        dstSize = IntSize(dw, dh), filterQuality = if (fit) FilterQuality.Low else FilterQuality.None)
}

// ai: a drag over the window: the web's dashed outline, 12 dp in
@Composable
private fun DropOutline() = Canvas(Modifier.fillMaxSize()) {
    val inset = 12.dp.toPx()
    drawRect(Fg, topLeft = Offset(inset, inset), size = Size(size.width - 2 * inset, size.height - 2 * inset),
        style = Stroke(3.dp.toPx(), pathEffect = PathEffect.dashPathEffect(floatArrayOf(9.dp.toPx(), 6.dp.toPx()))))
}
