package dev.lizard.ui

import androidx.compose.ui.draw.clip
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.border
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.movableContentOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.foundation.shape.RoundedCornerShape
import dev.lizard.readout.Readout

// ai: The folds of the tool screens and Home's lists (HomeUnfinished, HomeFiles: Home's column, 2026-11-07), kept by
// ai: each app under its own keys, closed until opened. The settings by topic (2026-11-12; one Settings fold a screen
// ai: before; RECV_FOLDS, SEND_FOLDS): Receive's Camera, Performance, Files; Send's Code, Refresh, Control,
// ai: Performance; then each screen's Experimental and Developer Tools. Collapsed: the tool screens' column at its rail,
// ai: one for Receive and Send (2026-11-07; each its own before)
enum class FoldKey {
    RecvCamera, RecvPerformance, RecvExperimental, RecvTools,
    SendCode, SendRefresh, SendControl, SendPerformance, SendExperimental, SendTools,
    Collapsed, HomeUnfinished, HomeFiles
}

interface Folds {
    fun open(k: FoldKey): Boolean
    fun toggle(k: FoldKey)
}

// ai: The camera's permission while the app has none: the one button that gets it (the phone's; why is the line's,
// ai: said over the preview)
class Access(val act: Act)

// ai: The file camera's choice (2026-11-09): Send's upload (Send.kt Upload) in the camera's place while the camera is
// ai: File and idle: the tiles (File, Folder, and where the platform has one Media), the items played in order at Start (a
// ai: folder's files in their names' order), their size after the count; `enabled` false while a pick is read in.
class ReceiveUpload(val tiles: List<Act>, val items: List<UploadItem>, val total: String, val enabled: Boolean,
                    val onRemove: (String) -> Unit, val onClear: () -> Unit)

// ai: What Receive shows and does, the app's: the receive session's state as the app reads it, the platform's picture
// ai: of the camera; the column, its settings (the camera's as the camera offers them) and full screen are ToolHost's
// ai: (Tool.kt), as Send's
interface ReceiveHost : ToolHost {
    override val kind: ToolKind get() = RECEIVE
    val line: Readout.Line
    val showStats: Boolean
    // ai: the test stream's block (its name and Speed) drawn with Show statistics on; the phone's never (2026-11-27:
    // ai: "on mobile; delete the test stream + speed part, that is unnecessary")
    val testDetails: Boolean get() = true
    val note: String                   // ai: a filing's or a Save's failure; "" none
    fun clearNote() {}                 // ai: its popup's OK
    val running: Boolean
    val starting: Boolean              // ai: Start inert while the camera opens
    val startable: Boolean get() = true   // ai: Start can run: false while the file camera holds nothing
    val upload: ReceiveUpload? get() = null   // ai: the file camera's choice, drawn in the camera's place; null otherwise
    fun toggleCamera()
    val access: Access?
    val kept: List<Act>?               // ai: the received file's actions, the first the solid Open (each with its tile's
                                       // ai: icon); null while none is in
    val keptName: String
    val railRate: Double?
    val railPct: Double?
    fun cropRatio(portrait: Boolean): Float   // ai: the preview's box: the crop's width over its height
    val twoToOne: Boolean
    val off: String                    // ai: over the preview: "No camera yet", "Camera off", or "" while it shows
    val waiting: Boolean               // ai: "Getting ready" until the receiver first answers
    @Composable fun Picture(modifier: Modifier, portrait: Boolean)
}

// ai: Receive (the web's recv.html; both apps' since 2026-10-31): the camera's crop, or in its place the received file
// ai: (ReceivedPanel) or the file camera's choice (Upload); the column: Start or Stop, the transfer's block, the heat
// ai: warning (TransferPanel), then the settings folds, Experimental and Developer Tools (ToolFolds); what went wrong a
// ai: popup (errorOf). Landscape: the column on the left, its edge dragged, the camera on the right as big as the rest
// ai: allows; the rail when collapsed (play or pause, the rate, the percent, the green check, Home at its foot).
// ai: Portrait (a phone): the bar over one column, the camera at its top.
@Composable
fun ReceiveScreen(h: ReceiveHost) = BoxWithConstraints {
    val portrait = h.canPortrait && maxHeight > maxWidth
    val ratio = h.cropRatio(portrait)
    // ai: one preview for both layouts: a turn of the phone moves it rather than making another (a second camera view
    // ai: would end the first one's surface, and the camera with it)
    val preview = remember(h) { movableContentOf<Modifier, Boolean> { m, p -> PreviewBox(h, m, p) } }
    val swap: @Composable () -> Unit = { ToolSwap(h) }
    // ai: the received file in the camera's place once it is in and the camera is off (2026-11-06, the web's #done)
    val got = h.kept != null && !h.running && !h.starting
    // ai: an error said once, in a popup (errorOf): OK closes it until another comes; the phase keeps its error until
    // ai: the next Start, so the screen keeps which it has said
    val err = errorOf(h)
    var said by remember(h) { mutableStateOf<String?>(null) }
    LaunchedEffect(err) { if (err == null) said = null }
    if (err != null && err != said) NoteDialog(err) { said = err; if (err == h.note) h.clearNote() }
    if (portrait) {
        // ai: the camera the column's width, up to 55% of the screen's height
        val tall = maxHeight * 0.55f
        val up = h.upload
        ToolPortrait(h.kind.title, { h.goHome() }, { swap() }) {
            if (got) ReceivedPanel(h, Modifier.fillMaxWidth(), column = null)
            // ai: the file camera's choice as Send's phone draws it: a row's room, the items one row scrolling sideways
            else if (up != null) Box(Modifier.fillMaxWidth().height(UPLOAD_ONE_ROW)) { Upload(up.tiles, up.items, up.enabled, row = true, onRemove = up.onRemove, onClear = up.onClear, total = up.total) }
            else Box(Modifier.fillMaxWidth()) {
                preview(Modifier.fillMaxWidth().heightIn(max = tall), true)
                WarnPopup(h, Modifier.align(Alignment.TopCenter))
            }
            ReceiveSide(h)
        }
    } else {
        // ai: the column's floor, Send's too (columnFloor), so the column is the same on both screens
        // ai: full screen (`alone`, the desktop's): the main area alone, as Send's code (2026-11-13)
        ToolLandscape(h.kind.title, h.folds.open(FoldKey.Collapsed), { h.folds.toggle(FoldKey.Collapsed) }, { h.goHome() },
            if (h.swapInColumn) swap else null, h.width, columnFloor(), bare = h.alone, mainModifier = h.areaModifier,
            rail = { ReceiveRail(h) }, side = { ReceiveSide(h, home = true) }) {
            val up = h.upload
            if (got) ReceivedPanel(h, Modifier.fillMaxSize(), column = 576.dp)
            // ai: the file camera's choice as Send's desktop draws it: a 576 dp column centred in the area
            else if (up != null) Upload(up.tiles, up.items, up.enabled, row = false, onRemove = up.onRemove, onClear = up.onClear, column = 576.dp, total = up.total)
            else {
                val w = minOf(maxHeight * ratio, maxWidth)
                preview(Modifier.width(w).height(w / ratio), false)
                WarnPopup(h, Modifier.align(Alignment.TopCenter))
            }
        }
    }
}

// ai: The received file (2026-11-06; the web's recv.html #done), in the camera's place once the camera is off, in the
// ai: sender's upload geometry (Send.kt Upload): its actions as tiles in one row in equal
// ai: cells, Open the solid one, then a card, "Received" with what came and the file as an item tile (how it went is
// ai: the column's block with Show statistics on, 2026-11-07: the card holds things to act on). `column`: in
// ai: landscape a column at most that wide centred in the camera's area (the sender's 576 dp); null, the column's width
// ai: at the top (portrait, a phone's: the tiles across it).
@Composable
private fun ReceivedPanel(h: ReceiveHost, modifier: Modifier, column: Dp?) {
    val acts = h.kept ?: return
    val ln = h.line
    BoxWithConstraints(modifier) {
        val w = if (column != null) minOf(maxWidth - 32.dp, column) else maxWidth
        Column(if (column != null) Modifier.fillMaxSize() else Modifier.fillMaxWidth(),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = if (column != null) Arrangement.spacedBy(16.dp, Alignment.CenterVertically) else Arrangement.spacedBy(16.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                acts.forEachIndexed { i, a -> Tile(a.icon ?: Icons.file, a.label, (w - 12.dp * (acts.size - 1)) / acts.size, solid = i == 0, onClick = a.run) }
            }
            Column(Modifier.width(w).clip(RoundedCornerShape(12.dp)).background(Card).padding(start = 12.dp, end = 12.dp, top = 4.dp, bottom = 12.dp)) {
                // ai: the title counts what came, "Received 10 files", "Received 1 file" (the size is the tile's)
                val good = ln.tone == Readout.Tone.Good
                Column(Modifier.fillMaxWidth().padding(start = 4.dp, end = 4.dp, top = 8.dp, bottom = 12.dp)) {
                    Text(if (good && ln.files > 0) "Received ${countOf(ln.files)}" else "Received",
                        style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Medium, color = Fg)
                }
                ItemTile(h.keptName, if (good) ln.size else "", Icons.file, TILE.dp, onRemove = null)
            }
        }
    }
}

// ai: The rail's squares (the web's #rail): the heat's red triangle above the play while the phone throttles, play or
// ai: pause, the rate and the percent while a file or the test stream is read; once the file is kept a green check (or
// ai: the heat's triangle) alone: its actions are the camera area's tiles (ReceivedPanel), not the rail's (2026-11-07)
@Composable
fun ReceiveRail(h: ReceiveHost) {
    val kept = h.kept
    val hot = h.heat
    if (hot != null && kept == null) AlertSquare(hot.text)
    Square {
        IconBtn(if (h.running) Icons.pause else Icons.play, if (h.running) "Pause" else "Start",
            enabled = h.access == null && !h.starting && (h.running || h.startable)) { h.toggleCamera() }
    }
    val spin = h.line.spin
    if (kept == null && spin != null) {
        // ai: every source block in hand (2026-11-14), then the filing: the rate's square kept empty, the spinner over the
        // ai: source blocks verified, then the share saved
        RateSquare(null)
        DecodingSquare(spin)
    } else if (kept == null) {
        RateSquare(h.railRate)
        h.railPct?.let { PctSquare(it) }
    } else {
        if (hot != null) AlertSquare(hot.text)
        else Square { Icon(Icons.check, contentDescription = "Received ${h.keptName}", Modifier.size(24.dp), tint = Good) }
    }
}

@Composable
internal fun ReceiveSide(h: ReceiveHost, home: Boolean = false) {
    TransferPanel(h)
    ToolFolds(h, home)
}

// ai: The transfer, the desktop's order and gaps: 12 dp under the bar the top row (ToolTopRow, 2026-11-28: the warning at
// ai: the left, the buttons at the right end): Start or Stop (icons since 2026-11-28, as Send's; without the camera's
// ai: permission the one button that gets it, its words, its label's width; why said over the preview), Fullscreen
// ai: beside it where the platform has it; 12 dp under it the transfer's block (Details), its line over it, 16 dp before
// ai: the folds (the block over the row for an hour on 2026-11-28, as Send's). A file in: its
// ai: actions the camera area's (ReceivedPanel), its block here only with Show statistics on and the camera off.
@Composable
private fun TransferPanel(h: ReceiveHost) {
    Spacer(Modifier.height(12.dp))
    // ai: the camera's button, Fullscreen beside it where the platform has it (FullscreenBtn, Send's row's, 2026-11-13)
    ToolTopRow(h.heat) {
        val access = h.access
        val kept = h.kept
        if (access != null) Btn(access.act.label, Kind.Primary) { access.act.run() }
        else {
            // ai: one solid button at a time: Start while nothing waits, else Open (the camera's area's, ReceivedPanel)
            IconAction(if (h.running) Icons.pause else Icons.play, if (h.running) "Pause" else "Start", if (!h.running && kept == null) Kind.Primary else Kind.Tonal,
                enabled = !h.starting && (h.running || h.startable)) { h.toggleCamera() }
        }
        FullscreenBtn(h)
    }
    val ln = h.line
    // ai: an error is the preview's to say (errorOf), not the column's. The transfer as elements (2026-11-07, Details:
    // ai: the name, the meter and its percentage, a row a fact; "Receiving x" over "49%, 147 of 300 KB, 2 s left"
    // ai: before); a file in is the card's to say, its block here only with Show statistics on and the camera off
    val good = ln.tone == Readout.Tone.Good
    // ai: the test stream's block (its name and Speed) with Show statistics on alone (2026-11-27, as Send's), never where
    // ai: the host says not (the phone's, `testDetails`)
    val shown = ln.text.isNotEmpty() && ln.tone != Readout.Tone.Bad && (!good || (h.showStats && !h.running)) && (!ln.test || (h.showStats && h.testDetails))
    val now = if (shown) Details(ln.name ?: ln.text, test = ln.test, end = ln.pct, spinning = ln.spin != null, frac = ln.frac, rows = ln.rows) else null
    // ai: Within a run (Start until it stops) the block once shown keeps its room until the run ends, drawn clear
    // ai: when it falls silent (2026-11-02: Receiving, its meter and figures each moved the folds under them
    // ai: as they came and went); none is held before it has had words, so a camera starting shows no gap (a run's whole
    // ai: room held from Start stood empty under Stop). The run's file in ends it at once, the kept row and the
    // ai: block's going in one frame (the camera stops a poll later); a run started over a file already kept holds on.
    val keptAtStart = remember(h.running) { h.kept != null }
    val run = h.running && (h.kept == null || keptAtStart)
    val last = remember(h.running) { arrayOfNulls<Details>(1) }
    if (run && now != null) last[0] = now
    (now ?: last[0].takeIf { run })?.let { DetailsBlock(it, Modifier.padding(top = 12.dp), clear = now == null) }
    Spacer(Modifier.height(16.dp))
}

// ai: The camera's crop as the decoder reads it, in its box on the soft fill, square corners (the web's #view): the
// ai: platform's picture; in 2:1 a red 1 dp line across the middle of the crop's long side, where the receiver cuts the
// ai: two halves; over it while the camera is off why, with its icon, and "Getting ready" with a spinner until the
// ai: receiver first answers (Readout.gettingReady)
@Composable
private fun PreviewBox(h: ReceiveHost, modifier: Modifier, portrait: Boolean) {
    val ratio = h.cropRatio(portrait)
    Box(modifier.clipToBounds().background(Soft), contentAlignment = Alignment.Center) {
        Box(Modifier.aspectRatio(ratio, matchHeightConstraintsFirst = true).clipToBounds(), contentAlignment = Alignment.Center) {
            h.Picture(Modifier.fillMaxSize(), portrait)
            if (h.twoToOne) Canvas(Modifier.matchParentSize()) {
                val wide = size.width >= size.height
                val a = if (wide) Offset(size.width / 2, 0f) else Offset(0f, size.height / 2)
                val b = if (wide) Offset(size.width / 2, size.height) else Offset(size.width, size.height / 2)
                drawLine(Color(0xFFE53935), a, b, strokeWidth = 1.dp.toPx())
            }
            // ai: the camera's access a state the preview says (its button the column's), no popup
            val err = h.line.takeIf { h.access != null && it.tone == Readout.Tone.Bad }?.text?.takeIf { it.isNotEmpty() }
            if (err != null || h.off.isNotEmpty() || h.waiting) Column(Modifier.matchParentSize().background(Soft).padding(horizontal = 24.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterVertically), horizontalAlignment = Alignment.CenterHorizontally) {
                when {
                    err != null -> Icon(Icons.alert, contentDescription = null, Modifier.size(24.dp), tint = Bad)
                    h.off.isNotEmpty() -> Icon(Icons.cameraOff, contentDescription = null, Modifier.size(24.dp), tint = Muted)
                    else -> Spinner()
                }
                Text(err ?: h.off.ifEmpty { "Getting ready" }, style = MaterialTheme.typography.bodyMedium, color = Muted, textAlign = TextAlign.Center)
            }
        }
    }
}

// ai: What went wrong, said in a popup (NoteDialog, ReceiveScreen; since 2026-11-07: a fatal error pops up, a warning
// ai: that lets the run go on stays a row; never the column): the line's error (the phase's why, "Camera stopped: ...",
// ai: "Reading stopped") or a filing's refusal or a Save's failure (the note). The camera's access is no error: the
// ai: preview says it, its button in the column. The warning (Throttling) stays a row.
private fun errorOf(h: ReceiveHost): String? = h.line.takeIf { h.access == null && it.tone == Readout.Tone.Bad }?.text?.takeIf { it.isNotEmpty() }
    ?: h.note.takeIf { it.isNotEmpty() }

// ai: A warning popped over the camera's top once (2026-11-27 evening: shown both as the rail's triangle
// ai: and once over the camera until closed): the
// ai: warning's row (WarnRow, its label and its `more`) on a card with its x; closed, the column's row and the rail's
// ai: triangle (the label alone) until the
// ai: warning clears and comes again. Today's one warning the phone's heat. Not over Send's code, which a camera must
// ai: read whole.
@Composable
private fun WarnPopup(h: ReceiveHost, modifier: Modifier) {
    val w = h.heat
    var closed by remember(h) { mutableStateOf<String?>(null) }
    LaunchedEffect(w == null) { if (w == null) closed = null }
    if (w == null || w.label == closed) return
    val shape = RoundedCornerShape(12.dp)
    Row(modifier.padding(12.dp).widthIn(max = 420.dp).clip(shape).background(Bg).border(1.dp, Line, shape).padding(start = 14.dp),
        verticalAlignment = Alignment.CenterVertically) {
        WarnRow(Warn(w.popup, w.value), Modifier.weight(1f, fill = false))
        IconBtn(Icons.x, "Close") { closed = w.label }
    }
}

// ai: the red triangle in a rail's square, its words the description: the phone's heat (an error is its popup)
@Composable
fun AlertSquare(text: String) = Square { Icon(Icons.alert, contentDescription = text, Modifier.size(24.dp), tint = Bad) }
