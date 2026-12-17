package io.github.naimul011.faceapp

import android.net.Uri
import android.os.Looper
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isDialog
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.onRoot
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.lifecycle.ViewModelProvider
import com.github.takahirom.roborazzi.captureRoboImage
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import java.time.Duration

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [34], qualifiers = "w411dp-h891dp-xxhdpi")
class AppTest {
    @get:Rule val rule = createAndroidComposeRule<MainActivity>()

    private val model get() = ViewModelProvider(rule.activity)[AppViewModel::class.java]
    private val link = System.getenv("FACEAPP_PAIR_LINK").orEmpty()
    private fun image(name: String) = Uri.fromFile(File(System.getenv("FACEAPP_TEST_IMAGES"), name))
    private fun shot(name: String) = rule.onRoot().captureRoboImage("build/screens/$name.png")

    /** Waits in real time while moving Robolectric's main-thread clock along. */
    private fun until(seconds: Long = 30, ready: () -> Boolean) = rule.waitUntil(seconds * 1000) {
        shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(100))
        Thread.sleep(50)
        ready()
    }

    @After fun forgetTheServer() = model.unpair()

    @Test fun refusesAWrongCode() {
        rule.onNodeWithText("Or paste the pairing link").performScrollTo().performTextInput("not a code")
        rule.onNodeWithText("Connect").performScrollTo().performClick()
        rule.onNodeWithText("That is not a FaceApp pairing code.").performScrollTo().assertIsDisplayed()
        shot("pair")
    }

    /** Full run on a real server: FACEAPP_PAIR_LINK and FACEAPP_TEST_IMAGES must be set. */
    @Test fun swapsAHeadOnTheServer() {
        assumeTrue(link.isNotEmpty())
        rule.onNodeWithText("Or paste the pairing link").performScrollTo().performTextInput(link)
        rule.onNodeWithText("Connect").performScrollTo().performClick()
        until { model.state.value.catalog != null }
        shot("empty")

        model.pickTarget(image("body.png"))
        until { model.state.value.target != null }
        model.addSources(listOf("ref1.png", "ref2.png", "ref3.png").map(::image))
        until { model.state.value.sources.size == 3 && !model.state.value.importing }
        Thread.sleep(1500)
        rule.waitForIdle()
        shot("swap")
        rule.onNodeWithText("How to use several photos").performScrollTo()
        shot("options")
        rule.onNodeWithText("More options").performScrollTo().performClick()
        rule.waitForIdle()
        rule.onNodeWithText("Seed").performScrollTo()
        shot("more")

        assertEquals("Confirm you have permission", model.state.value.blocker)
        rule.onNodeWithText("I have permission", substring = true).performScrollTo().performClick()
        rule.onNode(hasText("Swap head") and hasClickAction()).performClick()
        until { model.state.value.jobs.firstOrNull()?.let { it.status == "running" && it.progress > 0.1f } == true }
        shot("running")
        until(240) { model.state.value.jobs.first().active.not() }
        val job = model.state.value.jobs.first()
        assertEquals(job.error, "done", job.status)
        Thread.sleep(2500)
        rule.waitForIdle()
        shot("done")

        rule.onAllNodesWithText("Likeness", substring = true)[0].performClick()
        Thread.sleep(1500)
        rule.waitForIdle()
        rule.onNode(isDialog()).captureRoboImage("build/screens/viewer.png")
        val file = runBlocking { model.fetch(job, job.results.first()) }
        assertTrue(file.length() > 100_000)
        rule.onNodeWithContentDescription("Close").performClick()

        rule.onNodeWithText("Settings").performClick()
        until { model.state.value.status != null }
        shot("settings")
        model.delete(job)
        until { model.state.value.jobs.none { it.id == job.id } }
    }

    @Test fun refusesAComputerWithAnotherCertificate() {
        assumeTrue(link.isNotEmpty())
        model.pair(link.replace(Regex("fp=[0-9a-f]+"), "fp=" + "0".repeat(64)))
        until { model.state.value.connectionError != null }
        assertEquals("This is not the computer you paired with. Pair again.", model.state.value.connectionError)
        assertEquals(null, model.state.value.pairing)
    }
}
