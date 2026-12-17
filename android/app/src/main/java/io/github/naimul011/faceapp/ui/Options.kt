package io.github.naimul011.faceapp.ui

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import io.github.naimul011.faceapp.Option
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.floatOrNull
import kotlin.math.roundToInt

/** Draws whichever control the server's catalogue asks for. */
@Composable
fun OptionControl(option: Option, value: JsonPrimitive, onChange: (JsonPrimitive) -> Unit) {
    when (option.type) {
        "choice" -> Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Label(option)
            Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), Arrangement.spacedBy(8.dp)) {
                option.choices.forEach { choice ->
                    FilterChip(choice.value == value.contentOrNull, { onChange(JsonPrimitive(choice.value)) }, { Text(choice.label) })
                }
            }
        }
        "slider" -> Column {
            val number = value.floatOrNull ?: option.min
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.Top) {
                Label(option, Modifier.weight(1f))
                Text(format(number, option.step), color = MaterialTheme.colorScheme.primary)
            }
            Slider(
                number, { onChange(JsonPrimitive(snap(it, option))) },
                Modifier.semantics { contentDescription = option.label }, valueRange = option.min..option.max,
            )
        }
        "toggle" -> Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(12.dp), Alignment.CenterVertically) {
            Label(option, Modifier.weight(1f))
            Switch(value.booleanOrNull == true, { onChange(JsonPrimitive(it)) }, Modifier.semantics { contentDescription = option.label })
        }
        "text" -> OutlinedTextField(
            value.contentOrNull.orEmpty(), { onChange(JsonPrimitive(it)) }, Modifier.fillMaxWidth(),
            label = { Text(option.label) }, supportingText = { if (option.help.isNotEmpty()) Text(option.help) },
        )
    }
}

@Composable
private fun Label(option: Option, modifier: Modifier = Modifier) = Column(modifier) {
    Text(option.label, style = MaterialTheme.typography.bodyLarge)
    if (option.help.isNotEmpty())
        Text(option.help, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

private fun snap(raw: Float, option: Option): Double {
    val steps = ((raw - option.min) / option.step).roundToInt()
    return ((option.min.toDouble() + steps * option.step.toDouble()) * 10000).roundToInt() / 10000.0
}

private fun format(value: Float, step: Float) = if (step >= 1f) value.roundToInt().toString() else "%.2f".format(value)
