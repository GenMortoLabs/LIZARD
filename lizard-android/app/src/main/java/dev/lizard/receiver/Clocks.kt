package dev.lizard.receiver

import dev.lizard.ui.Warn
import java.io.File

// ai: The GPU's clock ceiling against its top, which the red warning states (2026-10-03): Adreno's kgsl,
// ai: max_gpuclk (Hz) against max_clock_mhz, which the kernel lowers as the phone heats. On the S26 2026-10-03 in 2:1,
// ai: at thermal status 1, the ceiling was 646 of 1,300 MHz and the decoder kept up with 76 to 85 of about 105
// ai: half-frames a second (the rate 2.5 to 1.7 MB/s), where Android's thermal status alone (the warning from moderate,
// ai: 2) said nothing. Readable by the app on the S26; a phone whose files are not gives null, and the warning falls
// ai: back to the thermal status. (The CPU clusters' ceilings fall sooner and recover later, 2.9 of 4.7 GHz at thermal
// ai: status 0 with the GPU at its top, and the decoder is the GPU's: not read.)
object Clocks {
    // ai: allowed and top, MHz
    data class Read(val mhz: Int, val top: Int) {
        // ai: under its top by more than 2%: lowered, not a top a hair under the table's
        val throttled get() = mhz < 0.98 * top
    }

    private fun num(f: File) = runCatching { f.readText().trim().toLong() }.getOrNull()

    fun read(): Read? {
        val g = File("/sys/class/kgsl/kgsl-3d0")
        val m = num(File(g, "max_gpuclk")) ?: return null
        val t = num(File(g, "max_clock_mhz")) ?: return null
        return if (t > 0) Read((m / 1_000_000).toInt(), t.toInt()) else null
    }
}

// ai: The heat warning (2026-10-01): a red triangle and "Throttling" (2026-11-07, a row under the block, lizard-ui Warn;
// ai: the line "Thermal throttling." before). Since
// ai: 2026-10-03 it shows when the phone has lowered the GPU's clock ceiling (Clocks.kt, under its top; the CPU's not),
// ai: the clock itself only in the statistics' heat line (2026-11-03: the GPU named nowhere else); where the GPU's
// ai: clock cannot be read, from Android's moderate thermal status (2) up. Since 2026-10-07, first of all, when the
// ai: camera's rate has fallen from its peak (ReceiveState.cameraSlow): its value "camera 53 of 60 fps", the loss that
// ai: costs the rate most. heatText is the warning, null while nothing throttles. Its words since 2026-11-27 evening
// ai: (the warning a popup over the camera then, lizard-ui WarnPopup): HEAT_TEXT, no figure (the camera's rate the
// ai: statistics' line); its second sentence, HEAT_MORE, the card over the camera's alone (2026-11-28), the column's row
// ai: and the rails' triangle the first.
const val HEAT_TEXT = "Device overheating"
const val HEAT_MORE = "Performance may suffer."
fun heatText(status: Int, clocks: Clocks.Read?, camera: ReceiveState.CameraSlow? = null): Warn? = when {
    camera != null -> Warn(HEAT_TEXT, more = HEAT_MORE)
    clocks != null -> if (clocks.throttled) Warn(HEAT_TEXT, more = HEAT_MORE) else null
    status >= android.os.PowerManager.THERMAL_STATUS_MODERATE -> Warn(HEAT_TEXT, more = HEAT_MORE)
    else -> null
}
