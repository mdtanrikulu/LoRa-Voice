package com.loravoice.app.ui.setup

import android.content.ContentResolver
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.loravoice.app.AppContainer
import com.loravoice.app.models.DownloadState
import com.loravoice.app.models.HearingModel
import com.loravoice.app.models.Model
import com.loravoice.app.models.ModelInstallException
import com.loravoice.app.models.VoiceModel
import com.loravoice.app.ui.asStateOf
import com.loravoice.tts.SpeechEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.IOException

data class ModelStatus(val model: Model, val isInstalled: Boolean, val isUsable: Boolean = true)

/** What came of choosing files. */
data class ImportState(
    val isActive: Boolean = false,
    val installed: Int = 0,
    val notRecognised: Int = 0,
    val problem: ModelInstallException.Reason? = null,
)

data class ModelsState(
    val language: String = "",
    val voice: ModelStatus? = null,
    /** The speech recognition of every language. */
    val hearing: List<ModelStatus> = emptyList(),
    val download: DownloadState = DownloadState.Idle,
    val import: ImportState = ImportState(),
) {
    val currentHearing: ModelStatus? get() = hearing.find { (it.model as HearingModel).language == language }

    /** What the app needs with the current settings. */
    val needed: List<ModelStatus> get() = listOfNotNull(currentHearing, voice).filter { it.isUsable }
    val missing: List<Model> get() = needed.filterNot { it.isInstalled }.map { it.model }
    val isReady: Boolean get() = needed.isNotEmpty() && missing.isEmpty()
}

class ModelsViewModel(private val container: AppContainer) : ViewModel() {
    private val import = MutableStateFlow(ImportState())

    private class Installed(val voice: ModelStatus, val hearing: List<ModelStatus>)

    private val installed: Flow<Installed> = container.models.revision.map {
        val catalog = container.catalog
        Installed(
            voice = statusOf(catalog.voice),
            hearing = catalog.hearing.map(::statusOf),
        )
    }.flowOn(Dispatchers.IO)

    val state: StateFlow<ModelsState> = combine(
        container.settings.settings.map { it.language },
        installed,
        container.installer.state,
        import,
    ) { language, installed, download, import ->
        ModelsState(language, installed.voice, installed.hearing, download, import)
    }.asStateOf(this, ModelsState())

    private fun statusOf(model: Model) = ModelStatus(
        model = model,
        isInstalled = container.models.isInstalled(model),
        isUsable = model !is VoiceModel || SpeechEngine.isSupported(),
    )

    fun setLanguage(language: String) {
        viewModelScope.launch { container.settings.setLanguage(language) }
    }

    fun delete(model: Model) {
        viewModelScope.launch {
            try {
                container.models.delete(model)
            } catch (e: ModelInstallException) {
                import.value = ImportState(problem = e.reason)
            }
        }
    }

    /** Installs files that the user chose. Files that belong to no model are counted and left alone. */
    fun import(resolver: ContentResolver, files: List<Uri>) {
        if (files.isEmpty() || import.value.isActive) return
        viewModelScope.launch {
            var state = ImportState(isActive = true)
            import.value = state
            val models = container.catalog.hearing + container.catalog.voice
            try {
                for (file in files) {
                    val isKnown =
                        withContext(Dispatchers.IO) {
                            resolver.openInputStream(file)?.use { container.models.import(it, models) }
                        } ?: throw IOException("the file cannot be opened")
                    state = if (isKnown) {
                        state.copy(installed = state.installed + 1)
                    } else {
                        state.copy(notRecognised = state.notRecognised + 1)
                    }
                    import.value = state
                }
            } catch (e: ModelInstallException) {
                state = state.copy(problem = e.reason)
            } catch (_: IOException) {
                state = state.copy(problem = ModelInstallException.Reason.STORAGE)
            } catch (_: SecurityException) {
                state = state.copy(problem = ModelInstallException.Reason.STORAGE)
            } finally {
                import.value = state.copy(isActive = false)
            }
        }
    }
}
