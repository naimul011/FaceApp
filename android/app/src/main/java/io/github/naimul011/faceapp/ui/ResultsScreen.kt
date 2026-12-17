package io.github.naimul011.faceapp.ui

import android.widget.MediaController
import android.widget.VideoView
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.rememberTransformableState
import androidx.compose.foundation.gestures.transformable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import coil3.ImageLoader
import coil3.compose.AsyncImage
import io.github.naimul011.faceapp.AppViewModel
import io.github.naimul011.faceapp.Job
import io.github.naimul011.faceapp.Result
import io.github.naimul011.faceapp.UiState
import java.io.IOException
import kotlin.math.roundToInt

@Composable
fun ResultsScreen(state: UiState, model: AppViewModel, loader: ImageLoader) {
    var viewing by remember { mutableStateOf<Pair<Job, Int>?>(null) }
    var deleting by remember { mutableStateOf<Job?>(null) }

    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(16.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
        item { Text("Results", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold) }
        state.connectionError?.let { error ->
            item { Panel { Text(error); TextButton(model::refresh) { Text("Try again") } } }
        }
        if (state.jobs.isEmpty() && state.connectionError == null) item {
            Text("Your swaps will appear here.", Modifier.padding(top = 8.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        items(state.jobs, key = { it.id }) { job ->
            JobCard(job, model, loader, { viewing = job to it }, { deleting = job })
        }
    }
    viewing?.let { (job, index) -> Viewer(job, index, model, loader) { viewing = null } }
    deleting?.let { job ->
        AlertDialog(
            { deleting = null }, title = { Text("Delete this result?") },
            text = { Text("It is removed from your computer. Copies saved to your gallery stay.") },
            confirmButton = { TextButton({ model.delete(job); deleting = null }) { Text("Delete") } },
            dismissButton = { TextButton({ deleting = null }) { Text("Keep") } },
        )
    }
}

@Composable
private fun JobCard(job: Job, model: AppViewModel, loader: ImageLoader, open: (Int) -> Unit, delete: () -> Unit) = Panel {
    val muted = MaterialTheme.colorScheme.onSurfaceVariant
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(when (job.mode) {
                "head" -> "Head swap"
                "i2v" -> "Image to video"
                "edit" -> "Image edit"
                else -> "Face swap"
            }, fontWeight = FontWeight.SemiBold)
            Text(listOfNotNull(job.modelLabel, job.seconds?.let { "${it.roundToInt()} s" }).joinToString(" · "),
                style = MaterialTheme.typography.bodySmall, color = muted)
        }
        if (job.active) TextButton({ model.cancel(job) }) { Text("Cancel") }
        else IconButton(delete) { Icon(Icons.Default.Delete, "Delete result", tint = muted) }
    }
    when {
        job.active -> {
            Spacer(Modifier.height(10.dp))
            if (job.status == "queued") LinearProgressIndicator(Modifier.fillMaxWidth())
            else LinearProgressIndicator({ job.progress }, Modifier.fillMaxWidth())
            Text(job.stage, Modifier.padding(top = 8.dp), style = MaterialTheme.typography.bodyMedium, color = muted)
        }
        job.status == "error" -> Text(job.error ?: "This swap failed.", Modifier.padding(top = 6.dp), color = MaterialTheme.colorScheme.error)
        job.status == "cancelled" -> Text("Cancelled", Modifier.padding(top = 6.dp), color = muted)
        job.results.size == 1 -> {
            Spacer(Modifier.height(10.dp))
            Thumbnail(job, 0, model, loader, Modifier.fillMaxWidth().aspectRatio(job.results[0].shape()), open)
        }
        else -> {
            Spacer(Modifier.height(10.dp))
            LazyRow(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                items(job.results.size) { i ->
                    Thumbnail(job, i, model, loader, Modifier.height(220.dp).aspectRatio(job.results[i].shape(), true), open)
                }
            }
        }
    }
}

private fun Result.shape() = if (width != null && height != null) (width.toFloat() / height).coerceIn(0.6f, 1.9f) else 1.2f
private fun Result.caption() = likeness?.let { "Likeness ${(it.coerceIn(0f, 1f) * 100).roundToInt()}%" }

@Composable
private fun Thumbnail(job: Job, index: Int, model: AppViewModel, loader: ImageLoader, modifier: Modifier, open: (Int) -> Unit) {
    val result = job.results[index]
    Box(
        modifier.clip(RoundedCornerShape(14.dp)).background(MaterialTheme.colorScheme.surfaceContainerHigh).clickable { open(index) },
        Alignment.Center,
    ) {
        if (result.isVideo) Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Icon(Icons.Default.PlayArrow, null, tint = MaterialTheme.colorScheme.primary)
            Text("Play video")
        } else AsyncImage(model.api?.absolute(result.url), "Result ${index + 1}. Tap to enlarge", loader,
            Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
        result.caption()?.let { Tag(it, Modifier.align(Alignment.BottomStart).padding(8.dp)) }
    }
}

@Composable
private fun Viewer(job: Job, start: Int, model: AppViewModel, loader: ImageLoader, close: () -> Unit) {
    val context = LocalContext.current
    Dialog(close, DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false)) {
        val pager = rememberPagerState(start) { job.results.size }
        Column(Modifier.fillMaxSize().background(Color.Black).safeDrawingPadding()) {
            Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween, Alignment.CenterVertically) {
                IconButton(close) { Icon(Icons.Default.Close, "Close", tint = Color.White) }
                Text(listOfNotNull("${pager.currentPage + 1} of ${job.results.size}".takeIf { job.results.size > 1 },
                    job.results[pager.currentPage].caption()).joinToString(" · "), Modifier.padding(end = 16.dp), color = Color.White)
            }
            HorizontalPager(pager, Modifier.weight(1f)) { page ->
                val result = job.results[page]
                if (result.isVideo) VideoPage(job, result, model)
                else ZoomableImage(model.api?.absolute(result.url), loader)
            }
            Row(Modifier.fillMaxWidth().padding(12.dp), Arrangement.spacedBy(12.dp)) {
                FilledTonalButton({ model.share(context, job, job.results[pager.currentPage]) }, Modifier.weight(1f)) {
                    Icon(Icons.Default.Share, null); Text("Share", Modifier.padding(start = 8.dp))
                }
                FilledTonalButton({ model.save(job, job.results[pager.currentPage]); close() }, Modifier.weight(1f)) { Text("Save to gallery") }
            }
        }
    }
}

@Composable
private fun ZoomableImage(url: String?, loader: ImageLoader) {
    var scale by remember { mutableFloatStateOf(1f) }
    var offset by remember { mutableStateOf(Offset.Zero) }
    val gestures = rememberTransformableState { zoom, pan, _ ->
        scale = (scale * zoom).coerceIn(1f, 6f)
        offset = if (scale == 1f) Offset.Zero else offset + pan * scale
    }
    AsyncImage(
        url, "Result", loader,
        Modifier.fillMaxSize().graphicsLayer {
            scaleX = scale; scaleY = scale
            val limitX = size.width * (scale - 1) / 2
            val limitY = size.height * (scale - 1) / 2
            translationX = offset.x.coerceIn(-limitX, limitX)
            translationY = offset.y.coerceIn(-limitY, limitY)
        }.transformable(gestures, canPan = { scale > 1f }),
        contentScale = ContentScale.Fit,
    )
}

@Composable
private fun VideoPage(job: Job, result: Result, model: AppViewModel) {
    val loaded by produceState<kotlin.Result<java.io.File>?>(null, job.id, result.file) {
        value = try { kotlin.Result.success(model.fetch(job, result)) } catch (e: IOException) { kotlin.Result.failure(e) }
    }
    Box(Modifier.fillMaxSize(), Alignment.Center) {
        val file = loaded?.getOrNull()
        when {
            loaded == null -> CircularProgressIndicator()
            file == null -> Text(loaded?.exceptionOrNull()?.message ?: "The video could not be loaded.", color = Color.White)
            else -> AndroidView({ context ->
                VideoView(context).apply {
                    setMediaController(MediaController(context).also { it.setAnchorView(this) })
                    setVideoPath(file.path)
                    setOnPreparedListener { it.isLooping = true; start() }
                }
            }, onRelease = { it.stopPlayback() })
        }
    }
}
