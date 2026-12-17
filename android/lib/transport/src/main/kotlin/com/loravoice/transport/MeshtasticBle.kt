package com.loravoice.transport

import android.annotation.SuppressLint
import android.bluetooth.*
import android.bluetooth.le.*
import android.content.Context
import android.os.ParcelUuid
import android.util.Log
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel
import java.util.UUID

/**
 * Direct BLE GATT client for Meshtastic radios.
 * No dependency on the Meshtastic app — connects to the radio hardware directly.
 */
@SuppressLint("MissingPermission")
class MeshtasticBle(
    private val context: Context,
    private val onPacketReceived: (fromId: Long, portNum: Int, payload: ByteArray) -> Unit,
) {
    companion object {
        private const val TAG = "MeshtasticBle"

        // Meshtastic BLE service and characteristic UUIDs
        val SERVICE_UUID: UUID = UUID.fromString("6ba1b218-15a8-461f-9fa8-5dcae273eafd")
        val TO_RADIO_UUID: UUID = UUID.fromString("f75c76d2-129e-4dad-a1dd-7866124401e7")
        val FROM_RADIO_UUID: UUID = UUID.fromString("2c55e69e-4993-11ed-b878-0242ac120002")
        val FROM_NUM_UUID: UUID = UUID.fromString("ed9da18c-a800-4f66-a670-aa7547de15e6")

        const val PORTNUM_TEXT_MESSAGE = 1
        const val PORTNUM_PRIVATE_APP = 256
    }

    private var gatt: BluetoothGatt? = null
    private var toRadio: BluetoothGattCharacteristic? = null
    private var fromRadio: BluetoothGattCharacteristic? = null
    private val writeQueue = Channel<ByteArray>(Channel.UNLIMITED)
    private var scope = CoroutineScope(Dispatchers.IO + SupervisorJob())

    private val gattCallback = object : BluetoothGattCallback() {
        override fun onConnectionStateChange(g: BluetoothGatt, status: Int, newState: Int) {
            if (newState == BluetoothProfile.STATE_CONNECTED) {
                Log.i(TAG, "Connected, discovering services")
                g.discoverServices()
            } else if (newState == BluetoothProfile.STATE_DISCONNECTED) {
                Log.w(TAG, "Disconnected")
                gatt = null
            }
        }

        override fun onServicesDiscovered(g: BluetoothGatt, status: Int) {
            if (status != BluetoothGatt.GATT_SUCCESS) {
                Log.e(TAG, "Service discovery failed: $status")
                return
            }

            val service = g.getService(SERVICE_UUID)
            if (service == null) {
                Log.e(TAG, "Meshtastic service not found")
                return
            }

            toRadio = service.getCharacteristic(TO_RADIO_UUID)
            fromRadio = service.getCharacteristic(FROM_RADIO_UUID)
            val fromNum = service.getCharacteristic(FROM_NUM_UUID)

            // subscribe to fromNum notifications — signals new data available
            if (fromNum != null) {
                g.setCharacteristicNotification(fromNum, true)
                val desc = fromNum.getDescriptor(
                    UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")
                )
                desc?.value = BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE
                g.writeDescriptor(desc)
            }

            Log.i(TAG, "Meshtastic service ready")
            scope.launch { processWriteQueue() }
        }

        override fun onCharacteristicChanged(
            g: BluetoothGatt,
            characteristic: BluetoothGattCharacteristic,
            value: ByteArray,
        ) {
            if (characteristic.uuid == FROM_NUM_UUID) {
                // new data available — read fromRadio
                readFromRadio()
            }
        }

        @Deprecated("Needed for API < 33")
        override fun onCharacteristicChanged(
            g: BluetoothGatt,
            characteristic: BluetoothGattCharacteristic,
        ) {
            if (characteristic.uuid == FROM_NUM_UUID) {
                readFromRadio()
            }
        }

        override fun onCharacteristicRead(
            g: BluetoothGatt,
            characteristic: BluetoothGattCharacteristic,
            value: ByteArray,
            status: Int,
        ) {
            if (status == BluetoothGatt.GATT_SUCCESS && characteristic.uuid == FROM_RADIO_UUID) {
                if (value.isNotEmpty()) {
                    handleFromRadio(value)
                    // keep reading until empty
                    readFromRadio()
                }
            }
        }

        @Deprecated("Needed for API < 33")
        override fun onCharacteristicRead(
            g: BluetoothGatt,
            characteristic: BluetoothGattCharacteristic,
            status: Int,
        ) {
            if (status == BluetoothGatt.GATT_SUCCESS && characteristic.uuid == FROM_RADIO_UUID) {
                val value = characteristic.value ?: return
                if (value.isNotEmpty()) {
                    handleFromRadio(value)
                    readFromRadio()
                }
            }
        }
    }

    fun scan(onFound: (BluetoothDevice) -> Unit) {
        val adapter = BluetoothAdapter.getDefaultAdapter() ?: return
        val scanner = adapter.bluetoothLeScanner ?: return

        val filter = ScanFilter.Builder()
            .setServiceUuid(ParcelUuid(SERVICE_UUID))
            .build()
        val settings = ScanSettings.Builder()
            .setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY)
            .build()

        scanner.startScan(listOf(filter), settings, object : ScanCallback() {
            override fun onScanResult(callbackType: Int, result: ScanResult) {
                scanner.stopScan(this)
                onFound(result.device)
            }
        })
    }

    fun connect(device: BluetoothDevice) {
        gatt = device.connectGatt(context, false, gattCallback, BluetoothDevice.TRANSPORT_LE)
    }

    fun disconnect() {
        scope.cancel()
        gatt?.disconnect()
        gatt?.close()
        gatt = null
    }

    fun sendToRadio(data: ByteArray) {
        writeQueue.trySend(data)
    }

    fun sendText(text: String, destId: Long = 0xFFFFFFFFL) {
        val meshPacket = MeshtasticProtocol.buildMeshPacket(
            destId = destId,
            portNum = PORTNUM_TEXT_MESSAGE,
            payload = text.toByteArray(Charsets.UTF_8),
            wantAck = true,
        )
        val toRadioBytes = MeshtasticProtocol.wrapToRadio(meshPacket)
        sendToRadio(toRadioBytes)
    }

    fun sendData(data: ByteArray, destId: Long = 0xFFFFFFFFL) {
        val meshPacket = MeshtasticProtocol.buildMeshPacket(
            destId = destId,
            portNum = PORTNUM_PRIVATE_APP,
            payload = data,
            wantAck = true,
        )
        val toRadioBytes = MeshtasticProtocol.wrapToRadio(meshPacket)
        sendToRadio(toRadioBytes)
    }

    private fun readFromRadio() {
        val g = gatt ?: return
        val ch = fromRadio ?: return
        g.readCharacteristic(ch)
    }

    private fun handleFromRadio(data: ByteArray) {
        val parsed = MeshtasticProtocol.parseFromRadio(data) ?: return
        onPacketReceived(parsed.fromId, parsed.portNum, parsed.payload)
    }

    private suspend fun processWriteQueue() {
        for (data in writeQueue) {
            val g = gatt ?: break
            val ch = toRadio ?: break
            ch.value = data
            g.writeCharacteristic(ch)
            delay(100) // BLE write pacing
        }
    }
}
