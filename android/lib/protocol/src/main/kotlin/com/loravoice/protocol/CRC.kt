package com.loravoice.protocol

/**
 * CRC-16-CCITT (crc_hqx) with initial value 0.
 * Polynomial: 0x1021. Matches Python's binascii.crc_hqx(data, 0).
 */
fun crcHqx(data: ByteArray, init: Int = 0): Int {
    var crc = init
    for (b in data) {
        crc = crc xor ((b.toInt() and 0xFF) shl 8)
        repeat(8) {
            crc = if (crc and 0x8000 != 0) {
                (crc shl 1) xor 0x1021
            } else {
                crc shl 1
            }
            crc = crc and 0xFFFF
        }
    }
    return crc
}
