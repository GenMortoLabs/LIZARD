package dev.lizard.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import dev.lizard.lib.Ladder
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.OffsetMapping
import androidx.compose.ui.text.input.TransformedText
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt


// ai: FPS, the clock, over the frame's code rates from its inside (the low frequencies, at the left) out, a box a rate,
// ai: the two 8-PSK rates under one bracket and the four QPSK under another; `version` the frame's size, `shares` the
// ai: sender's own hints (thousandths of the slots, tenths of a percent) or null for the default senders' (Ladder.
// ai: SHARES_DEFAULT, the C's liz_tiers_default); each rate's Refresh delay (`every`, 1 to REFRESH_MAX, the pictures
// ai: between its new blocks) in the Refresh boxes under it (RefreshBoxes; choose: the rate's index, 0 the 8-PSK 4/5, and its
// ai: delay). The boxes equally wide at all times, each holding the rate's blocks in the layout the hints round to (the
// ai: C's liz_tiers_share through Ladder.tiersFor: each rounded to whole blocks, the 6/7 or the largest filling the rest
// ai: exactly), the frame's blocks under them; under each box its hint, a percent typed (2026-11-27; a drag along a bar of the shares before that evening): one decimal at
// ai: most, four characters ("100", "10.0"; a step of 0.25% already reaches every count of every tier: one block at
// ai: version 72 is 0.35% at the least); each typed alone, held to what the others leave (hintsTyped), at `chooseShares`
// ai: (null: Reset, the default senders' again). No
// ai: `chooseShares` (a stream, greyed): the hints shown, not typed.
class Band(val fps: Setting, val every: IntArray, val version: Int, val shares: IntArray?, val enabled: Boolean = true,
           val chooseShares: ((IntArray?) -> Unit)? = null, val density: Setting? = null, val choose: (rate: Int, value: Int) -> Unit) : Setting

// ai: a box's least width (a typed percent, "39.5%" at 12 sp with its margins, whole), which sets the column's floor
// ai: (Column.kt columnFloor)
internal val BandBoxMin = 44.dp
private val BAND_SHORT = listOf("4/5", "2/3", "6/7", "3/4", "2/3", "1/2")   // ai: REFRESH_GROUPS' order, the brackets naming the modulation
private val BAND_FILL = floatArrayOf(0.9f, 0.74f, 0.58f, 0.44f, 0.31f, 0.19f)   // ai: the foreground's share, darker the denser
private val REGION_H = 44.dp

// ai: hint i typed to v (thousandths): the others as they are (2026-11-27): v held to what the others leave of the frame; under 100
// ai: in all, the hints kept as typed and the C reading them as their proportions, so a partial plan
// ai: scales up without its percents edited (lizard_tiers_shares), the boxes the blocks so made
internal fun hintsTyped(h: IntArray, i: Int, v: Int): IntArray =
    h.copyOf().also { it[i] = v.coerceIn(0, HINTS_WHOLE - (h.sum() - h[i])) }
private const val HINTS_WHOLE = 1000   // ai: the frame's whole in the hints' thousandths (lizard.h LIZ_SHARE_ONE)

@Composable
internal fun BandGraph(b: Band) = BoxWithConstraints(Modifier.fillMaxWidth()) {
    val n = REFRESH_GROUPS.size
    val hints = hintsOf(b)
    val tiers = remember(b.version, hints.joinToString(",")) { Ladder.tiersFor(b.version, share = hints) }
    val w = maxWidth / n
    val editable = b.enabled && b.chooseShares != null
    Column(Modifier.fillMaxWidth()) {
        RateLabels(w)
        Row(Modifier.padding(top = 4.dp).fillMaxWidth().height(REGION_H).clip(RoundedCornerShape(4.dp))) {
            for (i in 0 until n) {
                val count = tiers?.counts?.get(i) ?: 0
                val ink = if (BAND_FILL[i] >= .5f) Bg else Fg
                // ai: a white line between two boxes; inside, the rate's blocks (faded at none)
                Box(Modifier.width(w).fillMaxHeight().background(Fg.copy(alpha = BAND_FILL[i]))
                    .then(if (i > 0) Modifier.drawBehind { drawLine(Bg, Offset(0f, 0f), Offset(0f, size.height), 2.dp.toPx()) } else Modifier)
                    .semantics { contentDescription = "${REFRESH_GROUPS[i]} $count" }, contentAlignment = Alignment.Center) {
                    Text("$count", style = MaterialTheme.typography.bodyMedium.copy(fontFeatureSettings = "tnum"), fontWeight = FontWeight.SemiBold,
                        color = if (count > 0) ink else ink.copy(alpha = .38f), maxLines = 1, softWrap = false)
                }
            }
        }
        Row(Modifier.padding(top = 2.dp)) {
            for (i in 0 until n) Box(Modifier.width(w)) {
                HintField(hints[i], editable, fit = { v -> hintsTyped(hints, i, v)[i] }) { v -> b.chooseShares?.invoke(hintsTyped(hints, i, v)) }
            }
        }
        // ai: the frame's blocks (the hints' rounding), and at the line's right end Reset: the hints let go, the default
        // ai: senders' QPSK-only layout again (2026-11-27); greyed on the default already
        val blocks = tiers?.blocks
        Row(Modifier.padding(top = 4.dp).fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(if (blocks != null) "$blocks ${if (blocks == 1) "block" else "blocks"}" else "", style = MaterialTheme.typography.bodyMedium.copy(fontFeatureSettings = "tnum"),
                color = Muted, modifier = Modifier.weight(1f))
            Btn("Reset", Kind.Text, enabled = editable && b.shares != null) { b.chooseShares?.invoke(null) }
        }
    }
}

// ai: A hint typed: its percent (hintText) on the soft fill, "%" after it, a decimal keyboard; taken at Enter, the
// ai: keyboard's Done or as the focus leaves it (hintFits: four characters, one decimal, 100 at most, as typed; hintOf),
// ai: back to the hint where the text is no percent
@Composable
private fun HintField(hint: Int, enabled: Boolean, fit: (Int) -> Int, done: (Int) -> Unit) {
    var text by remember(hint) { mutableStateOf(hintText(hint)) }
    val focus = LocalFocusManager.current
    // ai: the value taken as `fit` corrects it (past 100 in all, held to what the others leave), shown as corrected even
    // ai: where that is the hint it had
    val take = { val v = hintOf(text)?.let(fit); text = hintText(v ?: hint); if (v != null && v != hint) done(v) }
    val tone = if (enabled) Fg else Fg.copy(alpha = .38f)
    // ai: 12 sp, 4 dp in from the fill's sides: "25.6%" fits the phone's columns, the number and its "%" centred as one
    // ai: (2026-11-27); the "%" drawn after
    // ai: the text (percentAfter), muted, the cursor never past the number
    val type = MaterialTheme.typography.bodySmall.copy(fontSize = 12.sp, fontFeatureSettings = "tnum")
    val sign = if (enabled) Muted else Muted.copy(alpha = .38f)
    Box(Modifier.padding(top = 4.dp).padding(horizontal = 2.dp).fillMaxWidth().height(36.dp).clip(RoundedCornerShape(8.dp)).background(Soft)
        .padding(horizontal = 4.dp), contentAlignment = Alignment.Center) {
        BasicTextField(text, { if (hintFits(it)) text = it }, enabled = enabled, singleLine = true,
            textStyle = type.copy(color = tone, textAlign = TextAlign.Center),
            visualTransformation = remember(sign) { percentAfter(sign) },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal, imeAction = ImeAction.Done),
            keyboardActions = KeyboardActions(onDone = { take(); focus.clearFocus() }),
            cursorBrush = SolidColor(Fg),
            modifier = Modifier.fillMaxWidth()
                .onPreviewKeyEvent { e -> if (e.key == Key.Enter && e.type == KeyEventType.KeyUp) { take(); focus.clearFocus(); true } else false }
                .onFocusChanged { if (!it.isFocused) take() })
    }
}

// ai: what a hint's field takes as it is typed (2026-11-27): four characters at most, digits with one decimal at most (a comma for the point),
// ai: 100 at most; a key past that is not taken
private val HINT_TEXT = Regex("""\d{0,3}([.,]\d?)?""")
private fun hintFits(s: String) = s.length <= 4 && HINT_TEXT.matches(s) && (s.replace(',', '.').toDoubleOrNull()?.let { it <= 100.0 } ?: true)

// ai: the text as typed with a "%" after it in `sign`'s colour; offsets past the text held at its end
private fun percentAfter(sign: Color) = VisualTransformation { t ->
    TransformedText(buildAnnotatedString { append(t.text); withStyle(SpanStyle(color = sign)) { append("%") } }, object : OffsetMapping {
        override fun originalToTransformed(offset: Int) = offset
        override fun transformedToOriginal(offset: Int) = minOf(offset, t.text.length)
    })
}

// ai: the brackets (8-PSK over two columns, QPSK over four) and each code rate's name over its column (2026-11-27), the
// ai: band's head and the Refresh boxes' (2026-11-28, the labels alone, not the shaded blocks)
@Composable
private fun RateLabels(w: Dp) {
    val n = REFRESH_GROUPS.size
    Row {
        Bracket("8-PSK", w * 2)
        Bracket("QPSK", w * (n - 2))
    }
    Row(Modifier.padding(top = 6.dp)) {
        for (i in 0 until n) Text(BAND_SHORT[i], style = MaterialTheme.typography.labelLarge, color = Muted, maxLines = 1,
            textAlign = TextAlign.Center, modifier = Modifier.width(w))
    }
}

// ai: a bracket's name over a hook as wide as its regions
@Composable
private fun Bracket(label: String, width: Dp) = Column(Modifier.width(width), horizontalAlignment = Alignment.CenterHorizontally) {
    Text(label, style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.SemiBold, color = Muted, maxLines = 1)
    Canvas(Modifier.fillMaxWidth().height(6.dp).padding(horizontal = 2.dp)) {
        val w = 1.dp.toPx()
        drawLine(Muted, Offset(0f, size.height), Offset(0f, w / 2), w)
        drawLine(Muted, Offset(0f, w / 2), Offset(size.width, w / 2), w)
        drawLine(Muted, Offset(size.width, w / 2), Offset(size.width, size.height), w)
    }
}

// ai: The Refresh boxes (2026-11-28; a bar
// ai: of regions as wide as their delays, dragged by handles with a dead zone at its end, 2026-11-27 evening): a box a
// ai: code rate under its column of the band, its delay typed (DelayField, 1 to REFRESH_MAX, the pictures between its
// ai: place's new blocks), handed to `choose` as it is taken; a rate whose hint is 0% (no blocks: `live` false) greyed at
// ai: its delay, kept for when it comes back (grey, never hide)
@Composable
private fun RefreshBoxes(every: IntArray, live: List<Boolean>, enabled: Boolean, choose: (rate: Int, value: Int) -> Unit) = BoxWithConstraints(Modifier.fillMaxWidth()) {
    val w = maxWidth / REFRESH_GROUPS.size
    Column {
        RateLabels(w)
        Row {
            for (i in REFRESH_GROUPS.indices) Box(Modifier.width(w).semantics { contentDescription = "${REFRESH_GROUPS[i]} refresh ${every[i]}" }) {
                DelayField(every[i], enabled && live[i]) { v -> choose(i, v) }
            }
        }
    }
}

// ai: A delay typed: its digits on the soft fill (HintField's look, no sign after them), a number keyboard; taken at Enter,
// ai: the keyboard's Done or as the focus leaves it, back to the delay where the text is no number from 1 to REFRESH_MAX
// ai: (two digits at most, REFRESH_MAX at most, as typed)
@Composable
private fun DelayField(delay: Int, enabled: Boolean, done: (Int) -> Unit) {
    var text by remember(delay) { mutableStateOf("$delay") }
    val focus = LocalFocusManager.current
    val take = { val v = text.toIntOrNull()?.takeIf { it in 1..REFRESH_MAX }; text = "${v ?: delay}"; if (v != null && v != delay) done(v) }
    val tone = if (enabled) Fg else Fg.copy(alpha = .38f)
    val type = MaterialTheme.typography.bodySmall.copy(fontSize = 12.sp, fontFeatureSettings = "tnum")
    Box(Modifier.padding(top = 4.dp).padding(horizontal = 2.dp).fillMaxWidth().height(36.dp).clip(RoundedCornerShape(8.dp)).background(Soft)
        .padding(horizontal = 4.dp), contentAlignment = Alignment.Center) {
        BasicTextField(text, { t -> if (t.length <= 2 && t.all { it.isDigit() } && (t.toIntOrNull() ?: 0) <= REFRESH_MAX) text = t }, enabled = enabled, singleLine = true,
            textStyle = type.copy(color = tone, textAlign = TextAlign.Center),
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number, imeAction = ImeAction.Done),
            keyboardActions = KeyboardActions(onDone = { take(); focus.clearFocus() }),
            cursorBrush = SolidColor(Fg),
            modifier = Modifier.fillMaxWidth()
                .onPreviewKeyEvent { e -> if (e.key == Key.Enter && e.type == KeyEventType.KeyUp) { take(); focus.clearFocus(); true } else false }
                .onFocusChanged { if (!it.isFocused) take() })
    }
}

// ai: the Band's hints, six thousandths: the shares chosen, else the default senders' (the C's)
private fun hintsOf(b: Band) = b.shares ?: Ladder.SHARES_DEFAULT

// ai: The Band in a fold's fields (2026-11-28): Density (the
// ai: format's blocks, where the host gives it), the band (its blocks split by rate), FPS, then Refresh
@Composable
internal fun ColumnScope.BandView(b: Band) {
    b.density?.let { SettingView(it) }
    BandGraph(b)
    SettingView(b.fps)
    // ai: a rate at 0% greyed in the Refresh boxes, and live again above it (2026-11-27; the
    // ai: bar's region left it then)
    val hints = hintsOf(b)
    Field("Refresh", enabled = b.enabled) { RefreshBoxes(b.every, REFRESH_GROUPS.indices.map { hints[it] > 0 }, b.enabled, b.choose) }
}
