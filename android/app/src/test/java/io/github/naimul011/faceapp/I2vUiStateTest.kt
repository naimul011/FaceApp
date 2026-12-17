package io.github.naimul011.faceapp

import kotlinx.serialization.json.JsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class I2vUiStateTest {
    private val prompt = Option(
        id = "prompt", type = "text", label = "Describe the motion", default = JsonPrimitive(""),
    )
    private val model = SwapModel(
        id = "wan_i2v_480p", mode = "i2v", label = "Wan 2.1 I2V · 480p", blurb = "",
        speed = "Slow", media = listOf("image"), installed = false, maxSources = 0, options = listOf(prompt),
    )
    private val editModel = model.copy(
        id = "edit_qwen", mode = "edit", label = "Qwen Image Edit · 2511",
    )

    @Test fun requiresPromptAndConsentButNoSourcePhoto() {
        val state = UiState(
            catalog = Catalog(listOf(model)), mode = "i2v", selected = mapOf("i2v" to model.id),
            target = Picked(File("target.jpg"), false), consent = true,
        )
        assertEquals("Describe the motion", state.blocker)

        val ready = state.copy(values = mapOf(model.id to mapOf("prompt" to JsonPrimitive("A person waves"))))
        assertNull(ready.blocker)
        assertEquals("Confirm you have permission", ready.copy(consent = false).blocker)
    }

    @Test fun imageEditNeedsAnInstructionButNoSourcePhoto() {
        val state = UiState(
            catalog = Catalog(listOf(editModel)), mode = "edit", selected = mapOf("edit" to editModel.id),
            target = Picked(File("target.jpg"), false), consent = true,
        )
        assertEquals("Describe the edit", state.blocker)
        assertNull(state.copy(values = mapOf(editModel.id to mapOf("prompt" to JsonPrimitive("Add a blue sky")))).blocker)
    }
}
