package io.github.naimul011.faceapp.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.PickMultipleVisualMedia
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import coil3.ImageLoader
import coil3.compose.AsyncImage
import io.github.naimul011.faceapp.AppViewModel
import io.github.naimul011.faceapp.Picked
import io.github.naimul011.faceapp.SwapModel
import io.github.naimul011.faceapp.UiState

@Composable
fun SwapScreen(state: UiState, model: AppViewModel, loader: ImageLoader) {
    val targetPicker = rememberLauncherForActivityResult(PickVisualMedia()) { it?.let(model::pickTarget) }
    val sourcePicker = rememberLauncherForActivityResult(PickMultipleVisualMedia(8)) { if (it.isNotEmpty()) model.addSources(it) }
    val head = state.mode == "head"
    val i2v = state.mode == "i2v"
    val imageEdit = state.mode == "edit"
    val part = if (head) "head" else "face"

    Column(Modifier.fillMaxSize().imePadding()) {
        Column(
            Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
                listOf("head" to "Head", "face" to "Face", "i2v" to "Animate", "edit" to "Edit")
                    .forEachIndexed { i, (mode, label) ->
                    SegmentedButton(state.mode == mode, { model.setMode(mode) }, SegmentedButtonDefaults.itemShape(i, 4)) { Text(label) }
                }
            }
            Text(
                when {
                    i2v -> "Generate a short video from a photo with Wan 2.1."
                    imageEdit -> "Edit a photo with Qwen Image Edit or FLUX.2 klein."
                    head -> "Replaces the whole head, hair included, in a photo."
                    else -> "Replaces the face and keeps the original hair. Works on photos and videos."
                },
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (state.catalog == null) ConnectionPanel(state, model::connect)

            Panel {
                Heading(if (imageEdit) "Photo to edit" else "Picture to change")
                Spacer(Modifier.height(12.dp))
                val imageOnly = head || i2v || imageEdit
                TargetPicker(state.target, imageOnly, loader, model::clearTarget) {
                    targetPicker.launch(PickVisualMediaRequest(if (imageOnly) PickVisualMedia.ImageOnly else PickVisualMedia.ImageAndVideo))
                }
            }

            if (!i2v && !imageEdit) {
                Panel {
                    Heading("New $part", "One photo works. Several photos of the same person, from different angles, look more like them.")
                    Spacer(Modifier.height(12.dp))
                    Row(Modifier.horizontalScroll(rememberScrollState()), Arrangement.spacedBy(10.dp)) {
                        state.sources.forEachIndexed { i, source ->
                            Box(Modifier.size(96.dp)) {
                                AsyncImage(source.file, "Photo ${i + 1} of the new $part", loader,
                                    Modifier.fillMaxSize().clip(RoundedCornerShape(14.dp)), contentScale = ContentScale.Crop)
                                RemoveButton("Remove photo ${i + 1}", Modifier.align(Alignment.TopEnd)) { model.removeSource(source) }
                            }
                        }
                        if (state.sources.size < 8) AddTile("Add photos", Modifier.size(96.dp)) {
                            sourcePicker.launch(PickVisualMediaRequest(PickVisualMedia.ImageOnly))
                        }
                    }
                }
            }

            if (state.models.isNotEmpty()) {
                Panel {
                    Heading("Model")
                    Spacer(Modifier.height(12.dp))
                    Row(Modifier.horizontalScroll(rememberScrollState()).height(IntrinsicSize.Max), Arrangement.spacedBy(10.dp)) {
                        state.models.forEach { ModelCard(it, it.id == state.model?.id) { model.selectModel(it.id) } }
                    }
                }
                OptionsPanel(state, model)
            }

            Row(
                Modifier.fillMaxWidth().clip(CardShape)
                    .toggleable(state.consent, role = Role.Checkbox, onValueChange = model::setConsent).padding(8.dp),
                Arrangement.spacedBy(12.dp), Alignment.CenterVertically,
            ) {
                Checkbox(state.consent, null)
                Text(if (i2v || imageEdit) "I have permission to use this photo, and I won't use the result to deceive or harm anyone."
                    else "I have permission from the people in these pictures, and I won't use the result to deceive or harm anyone.",
                    style = MaterialTheme.typography.bodyMedium)
            }
        }
        Surface(color = MaterialTheme.colorScheme.background) {
            PrimaryButton(
                state.blocker ?: when {
                    i2v -> "Generate video"
                    imageEdit -> "Edit image"
                    else -> "Swap $part"
                },
                model::submit, Modifier.padding(horizontal = 16.dp, vertical = 10.dp),
                enabled = state.blocker == null && !state.importing, busy = state.submitting || state.importing,
            )
        }
    }
}

@Composable
private fun ConnectionPanel(state: UiState, retry: () -> Unit) = Panel {
    if (state.connecting) Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
        CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
        Text("Connecting to your computer…")
    } else {
        Text(state.connectionError ?: "Not connected.")
        TextButton(retry) { Text("Try again") }
    }
}

@Composable
private fun TargetPicker(target: Picked?, imageOnly: Boolean, loader: ImageLoader, clear: () -> Unit, pick: () -> Unit) {
    if (target == null) {
        AddTile(if (imageOnly) "Add a photo" else "Add a photo or video", Modifier.fillMaxWidth().height(150.dp), pick)
        return
    }
    Box(Modifier.fillMaxWidth()) {
        AsyncImage(
            target.file, if (target.isVideo) "Video to change. Tap to replace" else "Photo to change. Tap to replace", loader,
            Modifier.fillMaxWidth().height(260.dp).clip(RoundedCornerShape(14.dp))
                .background(MaterialTheme.colorScheme.surfaceContainerHigh).clickable(onClick = pick),
            contentScale = ContentScale.Fit,
        )
        if (target.isVideo) Tag("Video", Modifier.align(Alignment.BottomStart).padding(8.dp))
        RemoveButton("Remove picture", Modifier.align(Alignment.TopEnd), clear)
    }
}

@Composable
private fun AddTile(label: String, modifier: Modifier, onClick: () -> Unit) = Surface(
    onClick, modifier, shape = RoundedCornerShape(14.dp), color = MaterialTheme.colorScheme.surfaceContainerHigh,
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
) {
    Column(Modifier.padding(8.dp), Arrangement.Center, Alignment.CenterHorizontally) {
        Icon(Icons.Default.Add, null, tint = MaterialTheme.colorScheme.primary)
        Text(label, style = MaterialTheme.typography.labelLarge)
    }
}

@Composable
private fun RemoveButton(label: String, modifier: Modifier, onClick: () -> Unit) =
    FilledTonalIconButton(onClick, modifier.padding(4.dp).size(32.dp)) { Icon(Icons.Default.Close, label, Modifier.size(18.dp)) }

@Composable
fun Tag(text: String, modifier: Modifier = Modifier) = Surface(
    modifier, shape = RoundedCornerShape(8.dp), color = MaterialTheme.colorScheme.surfaceContainerHighest,
) { Text(text, Modifier.padding(horizontal = 8.dp, vertical = 3.dp), style = MaterialTheme.typography.labelMedium) }

@Composable
private fun ModelCard(model: SwapModel, selected: Boolean, onClick: () -> Unit) {
    val colors = MaterialTheme.colorScheme
    Surface(
        Modifier.width(210.dp).fillMaxHeight().clip(RoundedCornerShape(14.dp)).selectable(selected, role = Role.RadioButton, onClick = onClick),
        shape = RoundedCornerShape(14.dp), color = if (selected) colors.primaryContainer else colors.surfaceContainerHigh,
        border = BorderStroke(if (selected) 2.dp else 1.dp, if (selected) colors.primary else colors.outlineVariant),
    ) {
        Column(Modifier.padding(12.dp), Arrangement.spacedBy(4.dp)) {
            Text(model.label, fontWeight = FontWeight.SemiBold)
            Text(model.blurb, Modifier.weight(1f), style = MaterialTheme.typography.bodySmall, color = colors.onSurfaceVariant)
            Text(
                when {
                    model.installed -> model.speed
                    model.pendingGb > 0 -> "${model.speed} · downloads ${"%.0f".format(model.pendingGb)} GB on first use"
                    else -> "${model.speed} · downloads on first use"
                },
                style = MaterialTheme.typography.labelMedium, color = colors.secondary)
        }
    }
}

@Composable
private fun OptionsPanel(state: UiState, model: AppViewModel) = Panel {
    var more by rememberSaveable { mutableStateOf(false) }
    val (advanced, basic) = state.options.partition { it.advanced }
    Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween, Alignment.CenterVertically) {
        Heading("Options")
        if (!state.values[state.model?.id].isNullOrEmpty()) TextButton(model::resetOptions) { Text("Reset") }
    }
    Spacer(Modifier.height(12.dp))
    Column(verticalArrangement = Arrangement.spacedBy(16.dp)) {
        basic.forEach { option -> OptionControl(option, state.value(option)) { model.setOption(option, it) } }
    }
    if (advanced.isNotEmpty()) {
        HorizontalDivider(Modifier.padding(top = 16.dp), color = MaterialTheme.colorScheme.outlineVariant)
        TextButton({ more = !more }, Modifier.fillMaxWidth()) {
            Text(if (more) "Fewer options" else "More options")
            Icon(if (more) Icons.Default.KeyboardArrowUp else Icons.Default.KeyboardArrowDown, null)
        }
        AnimatedVisibility(more) {
            Column(verticalArrangement = Arrangement.spacedBy(16.dp)) {
                advanced.forEach { option -> OptionControl(option, state.value(option)) { model.setOption(option, it) } }
            }
        }
    }
}
