package com.loravoice.app.settings

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.MutablePreferences
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.core.stringSetPreferencesKey
import com.loravoice.protocol.NodeId
import com.loravoice.protocol.Sharing
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map

enum class SharingMode { NOBODY, EVERYONE, CHOSEN }

data class SavedRadio(val address: String, val name: String?)

data class Settings(
    val radio: SavedRadio? = null,
    /** ISO 639 code of the language the user speaks. */
    val language: String = "en",
    val channel: Int = 0,
    val sharingMode: SharingMode = SharingMode.NOBODY,
    val chosenNodes: Set<NodeId> = emptySet(),
    val isOnboarded: Boolean = false,
) {
    val sharing: Sharing
        get() = when (sharingMode) {
            SharingMode.NOBODY -> Sharing.Nobody
            SharingMode.EVERYONE -> Sharing.Everyone
            SharingMode.CHOSEN -> Sharing.Only(chosenNodes)
        }
}

/** Keeps [Settings] across restarts. */
class SettingsStore(private val store: DataStore<Preferences>) {
    val settings: Flow<Settings> = store.data.map(::read).distinctUntilChanged()

    suspend fun setRadio(radio: SavedRadio) = edit {
        it[RADIO_ADDRESS] = radio.address
        if (radio.name == null) it.remove(RADIO_NAME) else it[RADIO_NAME] = radio.name
    }

    suspend fun setLanguage(language: String) = edit { it[LANGUAGE] = language }

    suspend fun setChannel(channel: Int) = edit { it[CHANNEL] = channel }

    suspend fun setSharingMode(mode: SharingMode) = edit { it[SHARING] = mode.name }

    suspend fun setChosen(node: NodeId, isChosen: Boolean) = edit {
        val nodes = it[CHOSEN_NODES].orEmpty()
        it[CHOSEN_NODES] = if (isChosen) nodes + node.toString() else nodes - node.toString()
    }

    suspend fun setOnboarded() = edit { it[ONBOARDED] = true }

    private suspend fun edit(change: (MutablePreferences) -> Unit) {
        store.edit { change(it) }
    }

    private fun read(preferences: Preferences) = Settings(
        radio = preferences[RADIO_ADDRESS]?.let { SavedRadio(it, preferences[RADIO_NAME]) },
        language = preferences[LANGUAGE] ?: "en",
        channel = preferences[CHANNEL] ?: 0,
        // Whatever cannot be read must never turn into sharing.
        sharingMode = SharingMode.entries.find { it.name == preferences[SHARING] } ?: SharingMode.NOBODY,
        chosenNodes = preferences[CHOSEN_NODES].orEmpty().mapNotNull(NodeId::parse).toSet(),
        isOnboarded = preferences[ONBOARDED] ?: false,
    )

    private companion object {
        val RADIO_ADDRESS = stringPreferencesKey("radio_address")
        val RADIO_NAME = stringPreferencesKey("radio_name")
        val LANGUAGE = stringPreferencesKey("language")
        val CHANNEL = intPreferencesKey("channel")
        val SHARING = stringPreferencesKey("sharing")
        val CHOSEN_NODES = stringSetPreferencesKey("chosen_nodes")
        val ONBOARDED = booleanPreferencesKey("onboarded")
    }
}
