// Takes control packets apart and says why a packet is ignored. See sections 3 to 3.3 of the specification.

import { crc32, toHex } from "./protocol.js";

const TYPES = { 1: "VOICE_PROFILE", 2: "PROFILE_REQUEST", 3: "PROFILE_STATUS" };
const STATUSES = { 1: "UNCHANGED", 2: "UNAVAILABLE" };
const hex = (number, digits) => `0x${number.toString(16).toUpperCase().padStart(digits, "0")}`;

/**
 * Returns { name, fields, problem }. Every byte belongs to exactly one field.
 * `problem` is null if a receiver has to accept the packet.
 */
export function inspect(bytes) {
  const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const fields = [];
  let end = 0;
  let problem = null;
  const fail = (reason) => (problem ??= reason);

  /** Adds the next field. One that is cut off gets no value, and `read` is not called. */
  const field = (name, type, size, kind, note, read) => {
    const offset = end;
    const available = Math.min(size, bytes.length - offset);
    if (available <= 0) return undefined;
    end += available;
    const value = available === size ? read(offset) : undefined;
    fields.push({ name, type, offset, size: available, kind, note, value: value?.text ?? "cut off" });
    return value?.raw;
  };
  const u8 = (at, text = (n) => hex(n, 2)) => ({ raw: bytes[at], text: text(bytes[at]) });
  const u16 = (at, text) => ({ raw: data.getUint16(at, true), text: text(data.getUint16(at, true)) });
  const u32 = (at, text) => ({ raw: data.getUint32(at, true), text: text(data.getUint32(at, true)) });
  const finish = (name) => {
    if (end < bytes.length) {
      const size = bytes.length - end;
      field("Not defined", "", size, "extra", "These bytes are not part of any packet.", (at) => ({ text: toHex(bytes.slice(at)) }));
    }
    return { name, fields, problem };
  };

  const magic = field("Magic", "2 bytes", 2, "head", "Marks the packet as one of LoRa-Voice. Other programs use the same port.", (at) => ({
    raw: bytes[at] === 0x4c && bytes[at + 1] === 0x56,
    text: String.fromCharCode(...bytes.slice(at, at + 2)).replace(/[^ -~]/g, "?"),
  }));
  const version = field("Version", "u8", 1, "head", "Changes only when old receivers would misread new packets.", (at) => u8(at, String));
  const type = field("Type", "u8", 1, "head", "Decides what the rest of the packet means.", (at) =>
    u8(at, (n) => `${hex(n, 2)}, ${TYPES[n] ?? "unknown"}`),
  );
  if (type === undefined) fail("It is shorter than the four bytes every packet starts with.");
  if (magic === false) fail("It does not start with LV, so it belongs to another program.");
  if (version !== undefined && version !== 2) fail(`Version ${version} is not version 2.`);
  if (type !== undefined && !TYPES[type]) fail(`${hex(type, 2)} is not a known packet type.`);
  if (problem) return finish("Unknown packet");

  const checkLength = (expected) => {
    if (bytes.length !== expected) fail(`It has ${bytes.length} bytes, but must have exactly ${expected}.`);
  };
  const model = (note) =>
    field("Model id", "u16", 2, "model", note, (at) => u16(at, (n) => `${hex(n, 4)}${n === 1 ? ", ZONOS3-Mini" : ""}`));
  const reserved = (size) =>
    field("Reserved", `${size} bytes`, size, "reserved", "Sent as zero, and ignored by receivers.", (at) => ({ text: toHex(bytes.slice(at, at + size)) }));

  if (type === 2) {
    model("The voice model the requester can use.");
    reserved(2);
    field("Known profile id", "u32", 4, "sum", "The voice the requester already holds. If it is still current, a short status is enough.", (at) =>
      u32(at, (n) => (n === 0 ? "0, no profile yet" : hex(n, 8))),
    );
    checkLength(12);
    return finish(TYPES[2]);
  }

  if (type === 3) {
    const status = field("Status", "u8", 1, "model", "Unchanged: keep the voice you have. Unavailable: there is none for you, delete it.", (at) =>
      u8(at, (n) => `${hex(n, 2)}, ${STATUSES[n] ?? "unknown"}`),
    );
    reserved(3);
    checkLength(8);
    if (status !== undefined && !STATUSES[status]) fail(`${hex(status, 2)} is not a known status.`);
    return finish(TYPES[3]);
  }

  const modelId = model("The speaker encoder and synthesiser these values belong to.");
  const encoding = field("Encoding", "u8", 1, "model", "How the values are packed. 2 means whole numbers from 0 to 15, two in each byte.", (at) => u8(at));
  const count = field("Dimension N", "u8", 1, "model", "How many values follow.", (at) => u8(at, String));
  const scale = field("Scale", "f32", 4, "scale", "The size of a step. Subtract 7.5 from a value and multiply by this to get the original number back, nearly.", (at) => ({
    raw: data.getFloat32(at, true),
    text: String(Number(data.getFloat32(at, true).toPrecision(6))),
  }));
  let values = null;
  if (count > 0) {
    const size = Math.ceil(count / 2);
    values = field("Values", `u4[${count}]`, size, "value", "The voice itself, measured from a recording. Every digit is one number.", (at) => ({
      raw: bytes.slice(at, at + size),
      text: `${count} ${count === 1 ? "number" : "numbers"}`,
    }));
  }
  const idAt = end;
  const id = field("Profile id", "u32", 4, "sum", "CRC-32 of everything before it. Finds damage, and names this voice.", (at) => u32(at, (n) => hex(n, 8)));

  if (count === undefined) fail("It ends before the number of values.");
  if (encoding !== undefined && encoding !== 2) fail(`Encoding ${hex(encoding, 2)} is not 0x02.`);
  if (modelId === 0) fail("Model id 0 is reserved.");
  if (count === 0) fail("It announces no values.");
  if (modelId === 1 && count !== 192) fail(`Voice model 0x0001 has 192 values, not ${count}.`);
  checkLength(16 + Math.ceil(count / 2));
  if (!(scale > 0)) fail("The scale is not greater than zero.");
  if (!(scale <= 100)) fail("The scale is too large for a real voice.");
  if (count % 2 === 1 && values?.at(-1) & 15) fail("The unused half of the last value byte is not zero.");
  if (id === 0) fail("The profile id is 0, which means no profile.");
  const expected = crc32(bytes.subarray(0, idAt));
  if (id !== expected) fail(`The checksum is ${hex(expected, 8)}, but the packet says ${hex(id ?? 0, 8)}.`);
  return finish(TYPES[1]);
}
