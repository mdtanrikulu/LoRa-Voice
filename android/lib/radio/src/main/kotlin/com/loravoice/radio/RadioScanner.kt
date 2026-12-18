package com.loravoice.radio

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map
import org.meshtastic.sdk.MeshtasticException
import org.meshtastic.sdk.transport.ble.BleScanner

/** A radio that is advertising nearby. [signalDbm] is null if the phone reports no strength. */
public data class NearbyRadio(val address: String, val name: String?, val signalDbm: Int?)

public fun interface RadioScanner {
    /**
     * Looks for radios while the flow is collected. The same radio is reported many times. Fails with
     * [RadioException] if Bluetooth is off, a permission is missing or Android refuses to scan for now.
     */
    public fun scan(): Flow<NearbyRadio>
}

/** Finds Meshtastic radios over Bluetooth Low Energy. */
public object BleRadioScanner : RadioScanner {
    override fun scan(): Flow<NearbyRadio> = BleScanner.scan()
        .map { NearbyRadio(it.address, it.name, it.rssi) }
        .catch { cause ->
            throw if (cause is MeshtasticException) RadioException("the Bluetooth scan failed", cause) else cause
        }
}
