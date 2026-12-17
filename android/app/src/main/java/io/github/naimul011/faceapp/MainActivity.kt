package io.github.naimul011.faceapp

import android.app.Application
import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import io.github.naimul011.faceapp.ui.AppRoot
import io.github.naimul011.faceapp.ui.FaceAppTheme

class FaceApp : Application()

class MainActivity : ComponentActivity() {
    private val model: AppViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val bars = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
        enableEdgeToEdge(bars, bars)
        if (savedInstanceState == null) handle(intent)
        setContent { FaceAppTheme { AppRoot(model) } }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handle(intent)
    }

    private fun handle(intent: Intent) {
        // A link can come from any web page, so it only fills in the code for an
        // unpaired app. It never replaces a computer you already trust.
        val link = intent.data?.toString() ?: return
        if (model.state.value.pairing == null) model.offerLink(link)
    }
}
