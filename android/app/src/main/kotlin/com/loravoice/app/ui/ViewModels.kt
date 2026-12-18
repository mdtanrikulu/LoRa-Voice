package com.loravoice.app.ui

import androidx.compose.runtime.Composable
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.compose.viewModel
import com.loravoice.app.AppContainer
import com.loravoice.app.container
import com.loravoice.protocol.NodeId
import com.loravoice.radio.RadioNode
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.stateIn

/** Creates a view model from the parts of the app. */
@Composable
inline fun <reified T : ViewModel> appViewModel(crossinline create: (AppContainer) -> T): T {
    val container = LocalContext.current.container
    return viewModel { create(container) }
}

/** Keeps the state through a rotation of the phone, but does not compute it while nobody looks. */
fun <T> Flow<T>.asStateOf(model: ViewModel, initial: T): StateFlow<T> =
    stateIn(model.viewModelScope, SharingStarted.WhileSubscribed(5_000), initial)

/** The names that nodes give themselves, of those that give one. */
fun Map<NodeId, RadioNode>.names(): Map<NodeId, String> =
    mapNotNull { (id, node) -> node.name?.let { id to it } }.toMap()
