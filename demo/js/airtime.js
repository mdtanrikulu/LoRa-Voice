// Time on air of LoRa packets, with the formula of Semtech's SX1276 data sheet.

/**
 * Bytes that Meshtastic adds to a payload: its header, the fields for port, length and flags, and
 * for a direct message the encryption with public keys.
 */
const overhead = (bytes, isControl, isDirect) =>
  16 + (isControl ? 3 : 2) + (bytes < 128 ? 2 : 3) + 2 + (isDirect ? 12 : 0);
const PREAMBLE = 16;

export const PRESETS = {
  "Short Fast": { spreading: 7, bandwidth: 250e3, coding: 5 },
  "Medium Fast": { spreading: 9, bandwidth: 250e3, coding: 5 },
  "Long Fast": { spreading: 11, bandwidth: 250e3, coding: 5 },
  "Long Slow": { spreading: 12, bandwidth: 125e3, coding: 8 },
};

/** The most that fits into a broadcast. */
const LARGEST_BROADCAST = 232;

/**
 * Seconds on air of a message with this many bytes of payload. `control` means the port of
 * section 3, which is always direct. Text goes to everyone unless `direct` says otherwise.
 */
export function airtime(payloadBytes, { spreading, bandwidth, coding }, { control = false, direct = control } = {}) {
  const symbol = 2 ** spreading / bandwidth;
  const perBlock = 4 * (spreading - (symbol > 0.016 ? 2 : 0));
  const bits = 8 * (payloadBytes + overhead(payloadBytes, control, direct)) - 4 * spreading + 44;
  return (PREAMBLE + 4.25 + 8 + Math.ceil(bits / perBlock) * coding) * symbol;
}

/** Packets and seconds it takes to send this much speech as audio, with Codec 2 at 1.3 kbit/s. */
export function audioAirtime(seconds, preset) {
  let left = Math.ceil((seconds * 1300) / 8);
  const bytes = left;
  let packets = 0;
  let total = 0;
  for (; left > 0; left -= LARGEST_BROADCAST) {
    packets += 1;
    total += airtime(Math.min(left, LARGEST_BROADCAST), preset);
  }
  return { bytes, packets, seconds: total };
}
