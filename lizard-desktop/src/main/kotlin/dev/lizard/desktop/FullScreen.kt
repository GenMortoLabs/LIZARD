package dev.lizard.desktop

import javax.swing.SwingUtilities
import java.awt.AWTEvent
import java.awt.Toolkit
import java.awt.event.AWTEventListener
import java.awt.event.MouseEvent
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.awt.ComposePanel
import androidx.compose.ui.awt.ComposeWindow
import androidx.compose.ui.composed
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.onPointerEvent
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.WindowPlacement
import androidx.compose.ui.window.WindowState
import dev.lizard.ui.Bg
import dev.lizard.ui.Line
import dev.lizard.ui.Rail
import dev.lizard.ui.SideOver
import dev.lizard.ui.ToolHost
import dev.lizard.ui.ToolRail
import dev.lizard.ui.sideWidthOf
import javax.swing.JWindow
import java.awt.MouseInfo
import java.awt.Window
import kotlin.math.roundToInt
import kotlinx.coroutines.delay

// ai: The window's full screen, one for Send and Receive (2026-11-13; Send's alone before, in SendState): the main area
// ai: alone (Send's code, Receive's camera), Send ↔ Receive keeping it, Home leaving it (App.go). Asked by the
// ai: Fullscreen button, F or F11, left by them or Escape (App.kt's keys); the manager's own word followed (its shortcut,
// ai: a leave of its own). Its edge strip (`edgeRail`, EdgeRail) and the column over the main area (`sideOver`, lizard-ui
// ai: SideOver) are the screen's own rail and column.
// ai:
// ai: The window manager's own full screen as other apps have it (2026-10-23; Native.windowState, EWMH _NET_WM_STATE),
// ai: which gives the window back as it was, maximized or not; Windows the window's frame off over its monitor
// ai: (win32Fullscreen, 2026-10-24); macOS Compose's placement. The window is found through itself.
// ai:
// ai: On X11 full screen is the manager's state alone. Until 2026-11-28 a window the app made full screen was maximized
// ai: under it and unmaximized after it left: Temurin's AWT answered the frame's extents during a leave by asking for the
// ai: bounds it last knew (XDecoratedPeer.handleCorrectInsets), the monitor's rectangle, and Muffin makes a window asking
// ai: for exactly its monitor's rectangle full screen again ("Treating resize request of legacy application ... as a
// ai: fullscreen request"; window-x11.c, no opt-out), so a leave came back full screen; AWT skips that request for a
// ai: maximized frame. The bundled runtime is JetBrains Runtime since that day, whose AWT leaves such a window as it
// ai: was (research/build/jbr-2026-11-28/wmonly.sh: a full screen the manager made and left, Temurin 5 of 5 back to
// ai: full screen, JetBrains 4 of 4 left), the manager's own leave included, which the maximize never covered.
class FullScreen {
    var on by mutableStateOf(false)
        private set
    // ai: the edge strip shown: the pointer came within EDGE_NEAR of the main area's left edge (edgeModifier; Send's code
    // ai: canvas hears it over itself)
    private var edgeRailState by mutableStateOf(false)
    var edgeRail: Boolean get() = edgeRailState; set(v) { edgeRailState = v; placed?.invoke() }
    // ai: the column over the main area, open from the strip's collapser until its own collapser or a change of full screen
    private var sideOverState by mutableStateOf(false)
    var sideOver: Boolean get() = sideOverState; set(v) { sideOverState = v; placed?.invoke() }
    // ai: the popups placed at once at either change (EdgeRail sets it): a move as the state changes, not in the
    // ai: popups' next frame, which while sending came 125 to 150 ms late
    var placed: (() -> Unit)? = null
    // ai: a full screen's own sizes come for a while after a change: not resizes by hand (SendState.resizing)
    private var settleUntil = 0L
    val settling get() = System.nanoTime() < settleUntil

    private var window: ComposeWindow? = null
    private var ws: WindowState? = null
    private var before = WindowPlacement.Floating

    // ai: the window, once made (LizardWindow)
    fun attach(window: ComposeWindow, ws: WindowState) { this.window = window; this.ws = ws }

    fun toggle() = set(!on)

    // ai: asked on or off: the manager's full-screen state (Native.windowState), else Compose's placement (macOS)
    fun set(v: Boolean) {
        changed(v)
        val w = window ?: return
        if (!runCatching { Native.windowState(top(w), v, true, false) }.getOrDefault(false))
            ws?.let { s -> if (v) { before = s.placement; s.placement = WindowPlacement.Fullscreen } else s.placement = before }
    }

    // ai: at each resize of the window: the manager's word followed (nothing asked), whoever entered or left (the app, the
    // ai: manager's own shortcut)
    fun seen() {
        val w = window ?: return
        val t = top(w)
        if (t == 0L) return
        val full = Native.windowStateOf(t) and WM_FULL != 0
        if (full != on) changed(full)
    }

    // ai: the pointer at x (px) in the main area, `near` being EDGE_NEAR there: the strip shown in full screen
    fun pointerAt(x: Float, near: Float) { if (on && !edgeRail && x < near) edgeRail = true }

    private fun changed(v: Boolean) {
        on = v
        edgeRail = false
        sideOver = false
        settleUntil = System.nanoTime() + 1_500_000_000L
    }
    private fun top(w: ComposeWindow) = runCatching { Native.windowOf(w) }.getOrDefault(0L)

    companion object {
        // ai: Native.windowStateOf's full-screen bit (presenter.h WM_FULL)
        const val WM_FULL = 1
    }
}

// ai: how near the main area's left edge the pointer shows full screen's edge strip
val EDGE_NEAR = 24.dp

// ai: The main area's own (both screens' ToolHost.areaModifier): the pointer near its left edge shows the edge strip
@OptIn(ExperimentalComposeUiApi::class)
fun edgeModifier(full: FullScreen): Modifier = Modifier.composed {
    val near = with(LocalDensity.current) { EDGE_NEAR.toPx() }
    // ai: a move, and an enter too (2026-11-27: a pointer flicked to the edge may arrive in one jump, entering the area there)
    val at: (androidx.compose.ui.input.pointer.PointerEvent) -> Unit = { e -> full.pointerAt(e.changes.firstOrNull()?.position?.x ?: near, near) }
    Modifier.onPointerEvent(PointerEventType.Move) { at(it) }.onPointerEvent(PointerEventType.Enter) { at(it) }
}

// ai: Full screen's edge strip (2026-10-23 Send's, 2026-11-13 both screens'): the screen's collapsed rail (lizard-ui
// ai: ToolRail) over the window's left edge while the pointer is within EDGE_NEAR of it or over the strip, in a window of
// ai: its own (nothing of Compose draws over Send's heavyweight code canvas; since 2026-11-28 two, the strip's and the
// ai: column's, below), over the main area rather than beside it
// ai: so the area and Send's format stay as they are. Mapped for as long as full screen lasts, parked off every screen
// ai: while hidden, so a show is a move (a window mapped and drawn at each show took 0.5 to 1.1 s). Its collapser opens
// ai: the column over the main area (lizard-ui SideOver, 2026-11-07): the window as wide as the column, open until the
// ai: column's own collapser or full screen left. The strip alone is hidden once the pointer is off it (read a few times
// ai: a second: the area below hears nothing while the pointer is over the strip, nor once it goes past the screen's
// ai: edge). The window a popup (override-redirect on X11: the window manager neither places nor shades it) and an
// ai: owned plain window (a JWindow with a ComposePanel, 2026-11-28; a non-focusable ComposeDialog before, whose text
// ai: fields, the Band's percents, took no typing in full screen): a
// ai: field clicked in it takes the keys while the full-screen window keeps the native focus (AWT gives an owned plain
// ai: window the focus through its owner's, a dialog asks the window manager), so the full screen is undisturbed. Its
// ai: composition is its own, the app's theme given again (App.kt AppTheme).
@Composable
fun EdgeRail(full: FullScreen, h: ToolHost, owner: ComposeWindow) {
    val host = rememberUpdatedState(h)
    // ai: two popups, each one width for as long as full screen lasts, shown by a move (2026-11-28; one popup before,
    // ai: widened from the strip to the column and back: each change of width rebuilt its drawing surface, the next
    // ai: frame 450 to 630 ms late, 650 to 780 ms while sending, on a Linux desktop under Muffin; research/build/jbr-2026-11-28/
    // ai: realcheck.sh with the timing lines of that day): two, 20 to 33 ms idle and 125 to 150 sending in their next
    // ai: frame, then moved at once at each change (FullScreen.placed: 0.06 to 0.18 ms)
    val strip = remember(owner) { popup(owner, false) }
    val column = remember(owner) { popup(owner, true) }
    val columnW = remember(owner) { intArrayOf(0) }   // ai: the column's width in screen px, set as it is composed
    // ai: the column's focus dropped (ColumnContent sets it): a press on the full-screen window (the code), which the
    // ai: column's composition never sees, takes a field's value and lets it go as a press beside it in the column does
    // ai: (lizard-ui outsideDrops; 2026-11-28: the code pressed, the field held its focus and its value untaken)
    val drop = remember(owner) { arrayOfNulls<() -> Unit>(1) }
    DisposableEffect(strip, column) {
        val press = AWTEventListener { e ->
            if (e is MouseEvent && e.id == MouseEvent.MOUSE_PRESSED &&
                (e.component === owner || SwingUtilities.getWindowAncestor(e.component) === owner)) drop[0]?.invoke()
        }
        Toolkit.getDefaultToolkit().addAWTEventListener(press, AWTEvent.MOUSE_EVENT_MASK)
        full.placed = {
            place(strip, owner, 57, full.edgeRail && !full.sideOver)
            if (columnW[0] > 0) place(column, owner, columnW[0], full.sideOver)
        }
        val sp = ComposePanel()
        sp.setContent { AppTheme { StripContent(full, host.value, owner, strip) } }
        val cp = ComposePanel()
        cp.setContent { AppTheme { ColumnContent(full, host.value, owner, column, columnW, drop) } }
        strip.contentPane = sp
        column.contentPane = cp
        for (w in listOf(strip, column)) { w.setBounds(-10000, -10000, 57, owner.graphicsConfiguration.bounds.height); w.isVisible = true }
        onDispose { Toolkit.getDefaultToolkit().removeAWTEventListener(press); full.placed = null; strip.dispose(); column.dispose() }
    }
}

// ai: focusable: the column's (its fields take the keys through the owner's focus); the strip's not (it holds no field)
private fun popup(owner: ComposeWindow, focusable: Boolean) =
    JWindow(owner).apply { type = Window.Type.POPUP; focusableWindowState = focusable; background = java.awt.Color.WHITE }

// ai: a popup at its width w (screen px) over the window's monitor's left edge while shown, else parked off every
// ai: screen at the same size, so a show or a hide is a move: full screen covers the window's monitor, the popup as
// ai: tall as it (2026-11-13: placed by the window's content before, which AWT counts a title bar off while the window
// ai: is maximized under its full screen, the column's top cut off); its size set only where it changes (the monitor's)
private fun place(win: JWindow, owner: ComposeWindow, w: Int, shown: Boolean) {
    val m = owner.graphicsConfiguration.bounds
    val x = if (shown && owner.isShowing) m.x else -10000
    val y = if (shown && owner.isShowing) m.y else -10000
    if (win.width != w || win.height != m.height) win.setBounds(x, y, w, m.height) else win.setLocation(x, y)
}

// ai: the strip: the screen's collapsed rail and its divider, shown while the pointer is within EDGE_NEAR of the edge or
// ai: over it and the column is not open; hidden once the pointer is off it (read a few times a second: the area below
// ai: hears nothing while the pointer is over the strip, nor once it goes past the screen's edge)
@Composable
private fun StripContent(full: FullScreen, h: ToolHost, owner: ComposeWindow, win: JWindow) {
    val shown = full.edgeRail && !full.sideOver
    SideEffect { place(win, owner, 57, shown) }
    LaunchedEffect(shown) {
        while (shown) {
            delay(150)
            val p = MouseInfo.getPointerInfo()?.location
            if (p == null || !win.bounds.contains(p)) { full.edgeRail = false; break }
        }
    }
    Row(Modifier.fillMaxSize().background(Bg)) {
        Rail(onClick = { full.sideOver = true }) { ToolRail(h) }
        VerticalDivider(color = Line)
    }
}

// ai: the column over the main area (lizard-ui SideOver), its width the landscape layout's on this screen
// ai: (sideWidthOf) and its divider, in the screen's pixels: open from the strip's collapser until its own collapser or
// ai: full screen left; composed for as long as full screen lasts, so an open draws nothing new
@Composable
private fun ColumnContent(full: FullScreen, h: ToolHost, owner: ComposeWindow, win: JWindow, width: IntArray, drop: Array<(() -> Unit)?>) {
    val focus = LocalFocusManager.current
    SideEffect { drop[0] = { focus.clearFocus() } }
    val shown = full.sideOver
    val sideDp = sideWidthOf(h, (owner.graphicsConfiguration.bounds.width / owner.graphicsConfiguration.defaultTransform.scaleX).toFloat().dp).value
    SideEffect {
        width[0] = ((sideDp + 1) * owner.graphicsConfiguration.defaultTransform.scaleX).roundToInt()
        place(win, owner, width[0], shown)
    }
    SideOver(h, sideDp.dp) { full.sideOver = false }
}
