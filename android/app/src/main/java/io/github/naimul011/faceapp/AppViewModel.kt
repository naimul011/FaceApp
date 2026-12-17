package io.github.naimul011.faceapp

import android.app.Application
import android.content.Context
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job as Task
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import java.io.File
import java.io.IOException

enum class Tab { Swap, Results, Settings }

data class UiState(
    val pairing: Pairing? = null,
    val connecting: Boolean = false,
    val catalog: Catalog? = null,
    val connectionError: String? = null,
    val offeredLink: String = "",
    val tab: Tab = Tab.Swap,
    val mode: String = "head",
    val selected: Map<String, String> = emptyMap(), // mode -> model id
    val values: Map<String, Map<String, JsonPrimitive>> = emptyMap(), // model id -> changed options
    val target: Picked? = null,
    val sources: List<Picked> = emptyList(),
    val importing: Boolean = false,
    val consent: Boolean = false,
    val submitting: Boolean = false,
    val jobs: List<Job> = emptyList(),
    val status: ServerStatus? = null,
    val message: String? = null,
) {
    val models get() = catalog?.models.orEmpty().filter { it.mode == mode }
    val model get() = models.find { it.id == selected[mode] } ?: models.firstOrNull()
    fun value(option: Option): JsonPrimitive = values[model?.id]?.get(option.id) ?: option.default

    /** Options that matter for what is currently picked. */
    val options
        get() = model?.options.orEmpty().filter {
            (it.media != "video" || target?.isVideo == true) && sources.size.coerceAtLeast(1) >= it.minSources
        }

    /** What still has to happen before a job can start, or null when ready. */
    val blocker
        get() = when {
            model == null -> "Connect to your computer first"
            target == null -> when (mode) {
                "i2v" -> "Add a photo to animate"
                "edit" -> "Add a photo to edit"
                else -> "Add the picture to change"
            }
            mode !in listOf("i2v", "edit") && sources.isEmpty() ->
                "Add a photo of the new ${if (mode == "head") "head" else "face"}"
            mode == "i2v" && target.isVideo -> "Image-to-video needs a photo"
            mode == "edit" && target.isVideo -> "Image editing needs a photo"
            target.isVideo && "video" !in model!!.media -> "Head swap works on photos only"
            mode in listOf("i2v", "edit") && model!!.options.firstOrNull { it.id == "prompt" }
                ?.let { value(it).contentOrNull.isNullOrBlank() } == true ->
                if (mode == "i2v") "Describe the motion" else "Describe the edit"
            mode !in listOf("i2v", "edit") && sources.size > model!!.maxSources ->
                "${model!!.label} uses ${model!!.maxSources} photo. Remove the others"
            !consent -> "Confirm you have permission"
            else -> null
        }
}

class AppViewModel(application: Application) : AndroidViewModel(application) {
    private val context: Context get() = getApplication()
    private val prefs = application.getSharedPreferences("faceapp", Context.MODE_PRIVATE)
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state

    var api: Api? = null
        private set
    private var polling: Task? = null

    init {
        Media.clearInputs(context)
        prefs.getString("pairing", null)?.let { saved ->
            runCatching { Json.decodeFromString<Pairing>(saved) }.getOrNull()?.let { use(it) }
        }
    }

    private fun set(change: UiState.() -> UiState) = _state.update(change)
    fun say(message: String?) = set { copy(message = message) }

    private fun attempt(onError: (String) -> Unit = ::say, block: suspend () -> Unit) = viewModelScope.launch {
        try {
            block()
        } catch (e: CancellationException) {
            throw e
        } catch (e: IOException) {
            onError(e.message ?: "Something went wrong.")
        } catch (e: kotlinx.serialization.SerializationException) {
            onError("The app and the server don't match. Update both.")
        }
    }

    // ---------------------------------------------------------------- pairing
    private fun use(pairing: Pairing) {
        api = Api(pairing)
        set { copy(pairing = pairing, connectionError = null) }
        connect()
    }

    /** Pre-fills the pairing field; connecting still takes a tap. */
    fun offerLink(link: String) = set { copy(offeredLink = link) }

    fun pair(link: String) {
        val pairing = Pairing.parse(link) ?: return set { copy(connectionError = "That is not a FaceApp pairing code.") }
        val candidate = Api(pairing)
        set { copy(connecting = true, connectionError = null) }
        attempt({ set { copy(connecting = false, connectionError = it) } }) {
            val catalog = candidate.catalog()
            prefs.edit().putString("pairing", Json.encodeToString(Pairing.serializer(), pairing)).apply()
            api = candidate
            set { copy(pairing = pairing, catalog = catalog, connecting = false, connectionError = null, jobs = emptyList()) }
            refresh()
        }
    }

    fun connect() {
        val api = api ?: return
        set { copy(connecting = true) }
        attempt({ set { copy(connecting = false, connectionError = it) } }) {
            val catalog = api.catalog()
            set { copy(catalog = catalog, connecting = false, connectionError = null) }
            refresh()
        }
    }

    fun unpair() {
        polling?.cancel()
        prefs.edit().remove("pairing").apply()
        Media.clearInputs(context)
        Media.clearResults(context)
        api = null
        _state.value = UiState()
    }

    // ------------------------------------------------------------------ setup
    fun open(tab: Tab) {
        set { copy(tab = tab) }
        if (tab != Tab.Swap) refresh()
        if (tab == Tab.Settings) attempt { api?.status()?.let { set { copy(status = it) } } }
    }

    fun setMode(mode: String) = set { copy(mode = mode) }
    fun selectModel(id: String) = set { copy(selected = selected + (mode to id)) }
    fun setConsent(value: Boolean) = set { copy(consent = value) }

    fun setOption(option: Option, value: JsonPrimitive) = set {
        val id = model?.id ?: return@set this
        copy(values = values + (id to (values[id].orEmpty() + (option.id to value))))
    }

    fun resetOptions() = set { copy(values = values - (model?.id ?: "")) }

    private fun import(block: suspend (Int) -> Unit) {
        set { copy(importing = true) }
        viewModelScope.launch {
            try {
                block(state.value.catalog?.limits?.maxVideoMb ?: 500)
            } catch (e: IOException) {
                say(e.message)
            } finally {
                set { copy(importing = false) }
            }
        }
    }

    fun pickTarget(uri: Uri) = import { maxVideoMb ->
        val picked = Media.import(context, uri, maxVideoMb)
        state.value.target?.file?.delete()
        set { copy(target = picked, consent = false) }
    }

    fun addSources(uris: List<Uri>) = import { maxVideoMb ->
        val room = 8 - state.value.sources.size
        if (uris.size > room) say("You can use up to 8 photos.")
        uris.take(room).forEach { uri ->
            val picked = Media.import(context, uri, maxVideoMb)
            set { copy(sources = sources + picked, consent = false) }
        }
    }

    fun removeSource(source: Picked) {
        set { copy(sources = sources - source) }
        source.file.delete()
    }

    fun clearTarget() {
        state.value.target?.file?.delete()
        set { copy(target = null) }
    }

    // ------------------------------------------------------------------- jobs
    fun submit() {
        val now = state.value
        val model = now.model ?: return
        if (now.blocker != null || now.submitting) return
        set { copy(submitting = true) }
        attempt({ set { copy(submitting = false, message = it) } }) {
            val params = JsonObject(now.options.associate { it.id to now.value(it) })
            val sources = if (model.mode in listOf("i2v", "edit")) emptyList() else now.sources.map { it.file }
            val job = api!!.submit(model.id, params, now.target!!.file, now.target.isVideo, sources)
            set { copy(submitting = false, jobs = listOf(job) + jobs.filter { it.id != job.id }, tab = Tab.Results) }
            refresh()
        }
    }

    /** Loads the jobs, then keeps going for as long as one of them is running. */
    fun refresh() {
        val api = api ?: return
        polling?.cancel()
        polling = viewModelScope.launch {
            var failures = 0
            while (true) {
                try {
                    val jobs = api.jobs()
                    failures = 0
                    set { copy(jobs = jobs, connectionError = null) }
                    if (jobs.none { it.active }) break
                } catch (e: ApiException) {
                    set { copy(connectionError = e.message) }
                    if (e.code == 401 || ++failures > 20) break
                }
                delay(if (failures > 0) 3000 else 900)
            }
        }
    }

    fun pausePolling() { polling?.cancel() }

    fun cancel(job: Job) = attempt { api?.cancel(job.id); refresh() }

    fun delete(job: Job) = attempt {
        api?.delete(job.id)
        job.results.forEach { cached(job, it).delete() }
        set { copy(jobs = jobs.filter { it.id != job.id }) }
    }

    fun wipe() = attempt {
        api?.wipe()
        Media.clearResults(context)
        set { copy(jobs = emptyList(), message = "Everything was deleted from your computer.") }
    }

    private fun cached(job: Job, result: Result) = File(Media.results(context), "${job.id}_${result.file}")

    suspend fun fetch(job: Job, result: Result): File = api!!.download(result, cached(job, result))

    fun save(job: Job, result: Result) = attempt {
        Media.saveToGallery(context, fetch(job, result), result.isVideo)
        say("Saved to your gallery.")
    }

    fun share(activity: Context, job: Job, result: Result) = attempt { Media.share(activity, fetch(job, result), result.isVideo) }
}
