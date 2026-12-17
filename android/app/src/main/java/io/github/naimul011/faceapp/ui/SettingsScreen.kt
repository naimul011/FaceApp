package io.github.naimul011.faceapp.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import io.github.naimul011.faceapp.AppViewModel
import io.github.naimul011.faceapp.BuildConfig
import io.github.naimul011.faceapp.UiState

@Composable
fun SettingsScreen(state: UiState, model: AppViewModel) {
    var asking by remember { mutableStateOf<String?>(null) }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp), Arrangement.spacedBy(16.dp)) {
        Text("Settings", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
        Panel {
            Heading("Your computer")
            Spacer(Modifier.height(10.dp))
            Line("Address", state.pairing?.url?.removePrefix("https://").orEmpty())
            state.status?.let { status ->
                status.gpu?.let {
                    Line("GPU", it.name)
                    Line("GPU memory", "%.1f of %.0f GB used".format(it.usedMb / 1024f, it.totalMb / 1024f))
                }
                Line("Free disk", "%.0f GB".format(status.freeDiskGb))
                Line("Server version", status.version)
            }
            state.connectionError?.let { Text(it, Modifier.padding(top = 8.dp), color = MaterialTheme.colorScheme.error) }
            OutlinedButton({ asking = "unpair" }, Modifier.fillMaxWidth().padding(top = 12.dp)) { Text("Disconnect") }
        }
        Panel {
            Heading("Privacy", "Uploaded pictures are deleted from your computer as soon as a swap ends. Results stay there until you delete them.")
            OutlinedButton({ asking = "wipe" }, Modifier.fillMaxWidth().padding(top = 12.dp)) { Text("Delete all results") }
        }
        Panel {
            Heading("Using swaps responsibly",
                "Only swap people who agreed to it. Pictures with nudity are refused, and every result is marked as AI-generated in its file details.")
        }
        Text("FaceApp ${BuildConfig.VERSION_NAME}", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
    asking?.let { what ->
        val wipe = what == "wipe"
        AlertDialog(
            { asking = null },
            title = { Text(if (wipe) "Delete all results?" else "Disconnect from this computer?") },
            text = { Text(if (wipe) "Every result is removed from your computer, and running swaps stop. Copies in your gallery stay."
            else "You will need to scan the code again to reconnect.") },
            confirmButton = { TextButton({ if (wipe) model.wipe() else model.unpair(); asking = null }) { Text(if (wipe) "Delete all" else "Disconnect") } },
            dismissButton = { TextButton({ asking = null }) { Text("Cancel") } },
        )
    }
}

@Composable
private fun Line(label: String, value: String) = Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), Arrangement.spacedBy(16.dp)) {
    Text(label, color = MaterialTheme.colorScheme.onSurfaceVariant)
    Text(value, Modifier.weight(1f), textAlign = androidx.compose.ui.text.style.TextAlign.End)
}
