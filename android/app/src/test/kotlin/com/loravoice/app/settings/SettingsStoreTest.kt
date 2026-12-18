package com.loravoice.app.settings

import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import com.loravoice.protocol.NodeId
import com.loravoice.protocol.Sharing
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import kotlin.test.assertEquals

class SettingsStoreTest {
    @get:Rule
    val folder = TemporaryFolder()

    private val data by lazy { PreferenceDataStoreFactory.create { folder.root.resolve("settings.preferences_pb") } }
    private val store by lazy { SettingsStore(data) }

    @Test
    fun `nobody gets the voice unless the user says so`() = runBlocking {
        assertEquals(Settings(), store.settings.first())
        assertEquals(Sharing.Nobody, store.settings.first().sharing)
        data.edit { it[stringPreferencesKey("sharing")] = "SOMETHING_NEW" }
        assertEquals(Sharing.Nobody, store.settings.first().sharing)
    }

    @Test
    fun `keeps what the user chose`() = runBlocking {
        store.setRadio(SavedRadio("AA:BB", "Attic"))
        store.setLanguage("de")
        store.setChannel(3)
        store.setSharingMode(SharingMode.CHOSEN)
        store.setChosen(NodeId(-2), true)
        store.setChosen(NodeId(7), true)
        store.setChosen(NodeId(7), false)
        store.setOnboarded()
        val expected = Settings(SavedRadio("AA:BB", "Attic"), "de", 3, SharingMode.CHOSEN, setOf(NodeId(-2)), true)
        assertEquals(expected, store.settings.first())
        assertEquals(Sharing.Only(setOf(NodeId(-2))), store.settings.first().sharing)
        store.setRadio(SavedRadio("CC:DD", null))
        assertEquals(SavedRadio("CC:DD", null), store.settings.first().radio)
    }
}
