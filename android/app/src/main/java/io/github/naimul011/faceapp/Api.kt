package io.github.naimul011.faceapp

import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody
import okhttp3.RequestBody.Companion.asRequestBody
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import java.util.concurrent.TimeUnit
import javax.net.ssl.SSLContext
import javax.net.ssl.X509TrustManager

// ------------------------------------------------------------------- pairing

/** Where the server is, the access token, and the certificate it must present. */
@Serializable
data class Pairing(val url: String, val token: String, val fingerprint: String? = null) {
    companion object {
        /** Reads a `faceapp://pair?url=…&token=…&fp=…` link, or returns null. */
        fun parse(link: String): Pairing? {
            val uri = runCatching { Uri.parse(link.trim()) }.getOrNull() ?: return null
            if (uri.scheme != "faceapp" || uri.host != "pair") return null
            val url = uri.getQueryParameter("url")?.toHttpUrlOrNull() ?: return null
            val token = uri.getQueryParameter("token")?.takeIf { it.isNotBlank() } ?: return null
            val fingerprint = uri.getQueryParameter("fp")?.lowercase()
            if (!url.isHttps || (fingerprint != null && !fingerprint.matches(Regex("[0-9a-f]{64}")))) return null
            return Pairing(url.toString().trimEnd('/'), token, fingerprint)
        }
    }
}

/** Accepts one exact certificate, so a self-signed server is as safe as a public one. */
private class PinnedTrust(private val fingerprint: String) : X509TrustManager {
    override fun checkServerTrusted(chain: Array<X509Certificate>, authType: String) {
        val digest = MessageDigest.getInstance("SHA-256").digest(chain.first().encoded)
        if (digest.joinToString("") { "%02x".format(it) } != fingerprint)
            throw CertificateException("This is not the computer you paired with.")
    }

    override fun checkClientTrusted(chain: Array<X509Certificate>, authType: String) =
        throw CertificateException("Not supported")

    override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
}

// -------------------------------------------------------------------- payloads

@Serializable
data class Choice(val value: String, val label: String)

@Serializable
data class Option(
    val id: String,
    val type: String,
    val label: String,
    val default: JsonPrimitive,
    val help: String = "",
    val choices: List<Choice> = emptyList(),
    val min: Float = 0f,
    val max: Float = 1f,
    val step: Float = 1f,
    val advanced: Boolean = false,
    val media: String? = null,
    @SerialName("min_sources") val minSources: Int = 1,
)

@Serializable
data class SwapModel(
    val id: String,
    val mode: String,
    val label: String,
    val blurb: String,
    val speed: String,
    val media: List<String>,
    val installed: Boolean,
    @SerialName("pending_gb") val pendingGb: Float = 0f,
    @SerialName("max_sources") val maxSources: Int,
    val options: List<Option>,
)

@Serializable
data class Limits(@SerialName("max_video_mb") val maxVideoMb: Int = 500)

@Serializable
data class Catalog(val models: List<SwapModel>, val limits: Limits = Limits())

@Serializable
data class Result(
    val file: String,
    val kind: String,
    val url: String,
    val likeness: Float? = null,
    val width: Int? = null,
    val height: Int? = null,
) {
    val isVideo get() = kind == "video"
}

@Serializable
data class Job(
    val id: String,
    val mode: String,
    @SerialName("model_label") val modelLabel: String,
    val created: Double,
    val status: String,
    val stage: String,
    val progress: Float,
    val error: String? = null,
    val results: List<Result> = emptyList(),
    val seconds: Float? = null,
) {
    val active get() = status == "queued" || status == "running"
}

@Serializable
data class Gpu(val name: String, @SerialName("used_mb") val usedMb: Int, @SerialName("total_mb") val totalMb: Int)

@Serializable
data class ServerStatus(
    val gpu: Gpu? = null,
    val queued: Int = 0,
    @SerialName("free_disk_gb") val freeDiskGb: Float = 0f,
    val version: String = "",
)

// ---------------------------------------------------------------------- client

class ApiException(message: String, val code: Int = 0) : IOException(message)

class Api(private val pairing: Pairing) {
    private val json = Json { ignoreUnknownKeys = true }
    private val base: HttpUrl = pairing.url.toHttpUrlOrNull()!!

    val client: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(8, TimeUnit.SECONDS)
        .readTimeout(90, TimeUnit.SECONDS)
        .writeTimeout(90, TimeUnit.SECONDS)
        .followRedirects(false)
        .apply {
            pairing.fingerprint?.let { fingerprint ->
                val trust = PinnedTrust(fingerprint)
                val context = SSLContext.getInstance("TLS").apply { init(null, arrayOf(trust), null) }
                sslSocketFactory(context.socketFactory, trust)
                // The fingerprint already identifies the server; its address may change.
                hostnameVerifier { _, _ -> true }
            }
        }
        .addInterceptor { chain ->
            val request = chain.request()
            val ours = request.url.host == base.host && request.url.port == base.port
            chain.proceed(
                if (ours) request.newBuilder().header("Authorization", "Bearer ${pairing.token}").build() else request
            )
        }
        .build()

    fun absolute(path: String): String = pairing.url + path

    private suspend fun call(path: String, build: Request.Builder.() -> Unit = {}): String = withContext(Dispatchers.IO) {
        val request = Request.Builder().url(absolute(path)).apply(build).build()
        try {
            client.newCall(request).execute().use { response ->
                val body = response.body?.string().orEmpty()
                if (!response.isSuccessful) throw ApiException(detail(body) ?: "The server answered ${response.code}.", response.code)
                body
            }
        } catch (e: ApiException) {
            throw e
        } catch (e: IOException) {
            val wrongServer = generateSequence<Throwable>(e) { it.cause }.any { it is CertificateException }
            throw ApiException(
                if (wrongServer) "This is not the computer you paired with. Pair again."
                else "Can't reach your computer. Check that the server is running and both are on the same network."
            )
        }
    }

    private fun detail(body: String) =
        runCatching { json.parseToJsonElement(body).jsonObject["detail"]?.jsonPrimitive?.contentOrNull }.getOrNull()

    suspend fun catalog(): Catalog = json.decodeFromString(call("/api/catalog"))
    suspend fun status(): ServerStatus = json.decodeFromString(call("/api/status"))
    suspend fun jobs(): List<Job> = json.decodeFromString(call("/api/jobs"))
    suspend fun cancel(id: String) { call("/api/jobs/$id/cancel") { post(ByteArray(0).toRequestBody()) } }
    suspend fun delete(id: String) { call("/api/jobs/$id") { delete() } }
    suspend fun wipe() { call("/api/jobs") { delete() } }

    suspend fun submit(model: String, params: JsonObject, target: File, isVideo: Boolean, sources: List<File>): Job {
        fun part(file: File, type: String): RequestBody = file.asRequestBody(type.toMediaType())
        val body = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("model", model)
            .addFormDataPart("params", params.toString())
            .addFormDataPart("consent", "true")
            .addFormDataPart("target", "target", part(target, if (isVideo) "video/mp4" else "image/jpeg"))
            .apply { sources.forEach { addFormDataPart("sources", "source", part(it, "image/jpeg")) } }
            .build()
        return json.decodeFromString(call("/api/jobs") { post(body) })
    }

    suspend fun download(result: Result, into: File): File = withContext(Dispatchers.IO) {
        if (into.exists()) return@withContext into
        into.parentFile?.mkdirs()
        val part = File(into.path + ".part")
        try {
            client.newCall(Request.Builder().url(absolute(result.url)).build()).execute().use { response ->
                if (!response.isSuccessful) throw ApiException("That result no longer exists.", response.code)
                part.outputStream().use { response.body!!.byteStream().copyTo(it) }
            }
        } catch (e: ApiException) {
            throw e
        } catch (e: IOException) {
            throw ApiException("The download was interrupted. Try again.")
        }
        if (!part.renameTo(into)) throw ApiException("The file could not be saved.")
        into
    }
}
