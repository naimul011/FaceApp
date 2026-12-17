package io.github.naimul011.faceapp

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.provider.MediaStore
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import java.util.UUID
import kotlin.math.max

/** A picked photo or video, already copied into the app's private cache. */
data class Picked(val file: File, val isVideo: Boolean)

class MediaException(message: String) : IOException(message)

object Media {
    private const val MAX_SIDE = 4096

    private fun inputs(context: Context) = File(context.cacheDir, "inputs").apply { mkdirs() }
    fun results(context: Context) = File(context.cacheDir, "results").apply { mkdirs() }

    fun clearInputs(context: Context) { inputs(context).deleteRecursively() }
    fun clearResults(context: Context) { results(context).deleteRecursively() }

    /** Copies a pick. Photos are re-encoded, which handles HEIC and drops location data. */
    suspend fun import(context: Context, uri: Uri, maxVideoMb: Int): Picked = withContext(Dispatchers.IO) {
        val isVideo = context.contentResolver.getType(uri)?.startsWith("video/") == true
        val file = File(inputs(context), "${UUID.randomUUID()}.${if (isVideo) "mp4" else "jpg"}")
        try {
            if (isVideo) copyVideo(context, uri, file, maxVideoMb) else copyPhoto(context, uri, file)
        } catch (e: Exception) {
            file.delete()
            throw e as? MediaException ?: MediaException("That file could not be opened.")
        }
        Picked(file, isVideo)
    }

    private fun copyPhoto(context: Context, uri: Uri, file: File) {
        val bitmap = ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            val longest = max(info.size.width, info.size.height)
            if (longest > MAX_SIDE) {
                val scale = MAX_SIDE.toFloat() / longest
                decoder.setTargetSize(max(1, (info.size.width * scale).toInt()), max(1, (info.size.height * scale).toInt()))
            }
        }
        file.outputStream().use { bitmap.compress(Bitmap.CompressFormat.JPEG, 96, it) }
        bitmap.recycle()
    }

    private fun copyVideo(context: Context, uri: Uri, file: File, maxVideoMb: Int) {
        val limit = maxVideoMb * 1024L * 1024L
        val input = context.contentResolver.openInputStream(uri) ?: throw MediaException("That file could not be opened.")
        input.use { source ->
            file.outputStream().use { sink ->
                val buffer = ByteArray(1 shl 16)
                var total = 0L
                while (true) {
                    val read = source.read(buffer)
                    if (read < 0) break
                    total += read
                    if (total > limit) throw MediaException("Videos can be up to $maxVideoMb MB.")
                    sink.write(buffer, 0, read)
                }
            }
        }
    }

    /** Puts a result in the phone's gallery, under Pictures/FaceApp or Movies/FaceApp. */
    suspend fun saveToGallery(context: Context, file: File, isVideo: Boolean) = withContext(Dispatchers.IO) {
        val collection = if (isVideo) MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        else MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, "FaceApp_${System.currentTimeMillis()}.${file.extension}")
            put(MediaStore.MediaColumns.MIME_TYPE, mime(isVideo))
            put(MediaStore.MediaColumns.RELATIVE_PATH, if (isVideo) "Movies/FaceApp" else "Pictures/FaceApp")
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(collection, values) ?: throw MediaException("The gallery did not accept the file.")
        try {
            resolver.openOutputStream(uri)!!.use { out -> file.inputStream().use { it.copyTo(out) } }
            resolver.update(uri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null)
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw MediaException("The file could not be saved to the gallery.")
        }
    }

    fun share(context: Context, file: File, isVideo: Boolean) {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", file)
        val send = Intent(Intent.ACTION_SEND).setType(mime(isVideo)).putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        send.clipData = android.content.ClipData.newRawUri(null, uri)
        context.startActivity(Intent.createChooser(send, null))
    }

    private fun mime(isVideo: Boolean) = if (isVideo) "video/mp4" else "image/png"
}
