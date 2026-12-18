package com.loravoice.app.models

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/** What the user sees of a download. */
sealed interface DownloadState {
    data object Idle : DownloadState

    data class Active(val bytes: Long, val total: Long) : DownloadState {
        val percent: Int get() = if (total == 0L) 0 else (bytes * 100 / total).toInt()
    }

    data class Failed(val reason: ModelInstallException.Reason) : DownloadState
}

/** Downloads models one after another and tells how far it is. */
class ModelInstaller(private val store: ModelStore) {
    private val mutableState = MutableStateFlow<DownloadState>(DownloadState.Idle)
    val state: StateFlow<DownloadState> = mutableState.asStateFlow()

    /** Returns when everything is installed, or when something failed, which [state] tells then. */
    suspend fun install(models: List<Model>) {
        val total = models.sumOf { it.size }
        var result: DownloadState = DownloadState.Idle
        try {
            var before = 0L
            for (model in models) {
                store.download(model) { publish(before + it, total) }
                before += model.size
            }
        } catch (e: ModelInstallException) {
            result = DownloadState.Failed(e.reason)
        } finally {
            mutableState.value = result
        }
    }

    fun dismissFailure() {
        mutableState.compareAndSet(state.value as? DownloadState.Failed ?: return, DownloadState.Idle)
    }

    /** Only whole percents, since nobody can see more and the notification is limited in its rate. */
    private fun publish(bytes: Long, total: Long) {
        val next = DownloadState.Active(bytes, total)
        if ((state.value as? DownloadState.Active)?.percent != next.percent) mutableState.value = next
    }
}
