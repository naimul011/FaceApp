package io.github.naimul011.faceapp.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

private val Scheme = darkColorScheme(
    primary = Color(0xFFC79BFF), onPrimary = Color(0xFF1E0B36),
    primaryContainer = Color(0xFF3A2560), onPrimaryContainer = Color(0xFFEBDCFF),
    secondary = Color(0xFF8DB7FF), onSecondary = Color(0xFF06203F),
    secondaryContainer = Color(0xFF3A2560), onSecondaryContainer = Color(0xFFEBDCFF),
    background = Color(0xFF0C0B14), onBackground = Color(0xFFF1EEF8),
    surface = Color(0xFF0C0B14), onSurface = Color(0xFFF1EEF8), onSurfaceVariant = Color(0xFFB4AEC6),
    surfaceContainer = Color(0xFF15131F), surfaceContainerHigh = Color(0xFF1D1A2A),
    surfaceContainerHighest = Color(0xFF272338), surfaceVariant = Color(0xFF272338),
    outline = Color(0xFF6F6886), outlineVariant = Color(0xFF322D45),
    error = Color(0xFFFFA9A3), onError = Color(0xFF4A0905),
)
private val Accent = Brush.horizontalGradient(listOf(Color(0xFF9440E8), Color(0xFF2F6FE4)))
val CardShape = RoundedCornerShape(20.dp)

@Composable
fun FaceAppTheme(content: @Composable () -> Unit) = MaterialTheme(colorScheme = Scheme, content = content)

@Composable
fun Panel(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) = Surface(
    modifier = modifier.fillMaxWidth(), shape = CardShape,
    color = MaterialTheme.colorScheme.surfaceContainer,
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
) { Column(Modifier.padding(16.dp), content = content) }

@Composable
fun PrimaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true, busy: Boolean = false) {
    val colors = MaterialTheme.colorScheme
    Box(
        modifier.fillMaxWidth().clip(RoundedCornerShape(18.dp))
            .then(if (enabled) Modifier.background(Accent) else Modifier.background(colors.surfaceContainerHighest))
            .clickable(enabled = enabled && !busy, role = Role.Button, onClick = onClick)
            .heightIn(min = 54.dp).padding(horizontal = 16.dp, vertical = 8.dp),
        contentAlignment = Alignment.Center,
    ) {
        if (busy) CircularProgressIndicator(Modifier.size(22.dp), color = Color.White, strokeWidth = 2.5.dp)
        else Text(text, color = if (enabled) Color.White else colors.onSurfaceVariant,
            style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
fun Heading(text: String, hint: String? = null, modifier: Modifier = Modifier) = Column(modifier) {
    Text(text, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
    if (hint != null) Text(hint, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
}
