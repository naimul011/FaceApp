package io.github.naimul011.faceapp.ui

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AccountCircle
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Badge
import androidx.compose.material3.BadgedBox
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import coil3.ImageLoader
import coil3.network.okhttp.OkHttpNetworkFetcherFactory
import coil3.video.VideoFrameDecoder
import io.github.naimul011.faceapp.AppViewModel
import io.github.naimul011.faceapp.Tab

@Composable
fun AppRoot(model: AppViewModel) {
    val state by model.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val snackbar = remember { SnackbarHostState() }
    // Loads pictures through the same pinned, authenticated connection.
    val loader = remember(state.pairing) {
        ImageLoader.Builder(context).components {
            model.api?.let { add(OkHttpNetworkFetcherFactory(callFactory = { it.client })) }
            add(VideoFrameDecoder.Factory())
        }.build()
    }
    LaunchedEffect(state.message) {
        state.message?.let { snackbar.showSnackbar(it); model.say(null) }
    }
    LifecycleResumeEffect(state.pairing) {
        model.refresh()
        onPauseOrDispose { model.pausePolling() }
    }

    Scaffold(
        snackbarHost = { SnackbarHost(snackbar) },
        containerColor = MaterialTheme.colorScheme.background,
        bottomBar = {
            if (state.pairing != null) NavigationBar(containerColor = MaterialTheme.colorScheme.surfaceContainer) {
                Tab.entries.forEach { tab ->
                    NavigationBarItem(
                        selected = state.tab == tab, onClick = { model.open(tab) }, label = { Text(tab.name) },
                        icon = {
                            val running = state.jobs.count { it.active }
                            BadgedBox({ if (tab == Tab.Results && running > 0) Badge { Text("$running") } }) {
                                Icon(when (tab) {
                                    Tab.Swap -> Icons.Default.AccountCircle
                                    Tab.Results -> Icons.Default.CheckCircle
                                    Tab.Settings -> Icons.Default.Settings
                                }, null)
                            }
                        },
                    )
                }
            }
        },
    ) { padding ->
        Box(Modifier.padding(padding).fillMaxSize()) {
            when {
                state.pairing == null -> PairScreen(state, model::pair)
                state.tab == Tab.Swap -> SwapScreen(state, model, loader)
                state.tab == Tab.Results -> ResultsScreen(state, model, loader)
                else -> SettingsScreen(state, model)
            }
        }
    }
}
