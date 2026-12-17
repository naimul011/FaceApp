package io.github.naimul011.faceapp.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.journeyapps.barcodescanner.ScanContract
import com.journeyapps.barcodescanner.ScanOptions
import io.github.naimul011.faceapp.UiState

@Composable
fun PairScreen(state: UiState, onPair: (String) -> Unit) {
    var link by remember(state.offeredLink) { mutableStateOf(state.offeredLink) }
    val scanner = rememberLauncherForActivityResult(ScanContract()) { it.contents?.let { code -> link = code; onPair(code) } }
    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).imePadding().padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(20.dp),
    ) {
        Text("Connect your computer", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
        Text("FaceApp runs its models on your own computer. Your pictures go there and nowhere else.",
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        Panel {
            Text("On the computer, in the FaceApp folder, run:")
            Text("server/run.sh --lan", Modifier.padding(vertical = 10.dp), fontFamily = FontFamily.Monospace,
                color = MaterialTheme.colorScheme.primary)
            Text("Then scan the code it shows.")
        }
        PrimaryButton("Scan code", {
            scanner.launch(ScanOptions().setDesiredBarcodeFormats(ScanOptions.QR_CODE).setBeepEnabled(false)
                .setPrompt("Point at the code on your computer").setOrientationLocked(false))
        }, busy = state.connecting)
        OutlinedTextField(
            link, { link = it }, Modifier.fillMaxWidth(), label = { Text("Or paste the pairing link") }, singleLine = true,
            isError = state.connectionError != null, supportingText = state.connectionError?.let { { Text(it) } },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri, imeAction = ImeAction.Go),
            keyboardActions = KeyboardActions(onGo = { onPair(link) }),
        )
        OutlinedButton({ onPair(link) }, Modifier.fillMaxWidth(), enabled = link.isNotBlank() && !state.connecting) { Text("Connect") }
    }
}
