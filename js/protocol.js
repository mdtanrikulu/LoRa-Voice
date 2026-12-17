// The LoRa-Voice protocol, version 2, for the browser. See core/protocol.md.
// Tested against core/test-vectors.json and core/session-scenarios.json.

export const MAX_TEXT_BYTES = 200;
export const ZONOS3_MINI = 1;
export const REQUEST_JITTER = [0.5, 3];
export const RETRY_DELAYS = [300, 900, 86400];
export const UNCHANGED = 1;
export const UNAVAILABLE = 2;

const REPLY_WINDOW = 900;
const UNAVAILABLE_HOLD = 3600;
const PROFILE_FRESH = 86400;
const PROFILE_MAX_AGE = 604800;
const REPLY_INTERVAL = 240;
const BUDGET = 60;
const BUDGET_PERIOD = 3600;

const BROADCAST = 0xffffffff;
const MAX_SCALE = 100;
const STEPS_TO_PEAK = 8.75;
const FOUR_BIT_LINEAR = 2;
const DIMENSIONS = { [ZONOS3_MINI]: 192 };
const VOICE_PROFILE = 1;
const PROFILE_REQUEST = 2;
const PROFILE_STATUS = 3;

export const toHex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
export const fromHex = (hex) => Uint8Array.from(hex.match(/../g) ?? [], (pair) => parseInt(pair, 16));

// --- Packets: section 3 ---

const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let bit = 0; bit < 8; bit++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n;
});

export function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) crc = CRC_TABLE[(crc ^ byte) & 0xff] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}

const view = (bytes) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

function packet(type, length) {
  const bytes = new Uint8Array(length);
  bytes.set([0x4c, 0x56, 2, type]);
  return bytes;
}

const isValidDimension = (modelId, count) =>
  modelId !== 0 && count >= 1 && count <= 255 && (DIMENSIONS[modelId] ?? count) === count;

// Written so that NaN fails too.
const isValidScale = (scale) => scale > 0 && scale <= MAX_SCALE;

/** Returns the VOICE_PROFILE packet for an embedding, or throws a RangeError. */
export function encodeProfile(embedding, modelId = ZONOS3_MINI) {
  const vector = Float32Array.from(embedding);
  if (!isValidDimension(modelId, vector.length)) throw new RangeError("wrong number of values");
  if (!vector.every(Number.isFinite)) throw new RangeError("a value is not finite");
  const scale = Math.fround(vector.reduce((peak, v) => Math.max(peak, Math.abs(v)), 0) / STEPS_TO_PEAK);
  if (!isValidScale(scale)) throw new RangeError("the values are zero, too small or too large");

  const end = 12 + Math.ceil(vector.length / 2);
  const bytes = packet(VOICE_PROFILE, end + 4);
  const data = view(bytes);
  data.setUint16(4, modelId, true);
  bytes[6] = FOUR_BIT_LINEAR;
  bytes[7] = vector.length;
  data.setFloat32(8, scale, true);
  vector.forEach((v, i) => {
    const value = Math.max(0, Math.min(15, Math.floor(v / scale) + 8));
    bytes[12 + (i >> 1)] |= i % 2 ? value : value << 4;
  });
  const id = crc32(bytes.subarray(0, end));
  if (id === 0) throw new RangeError("the profile id is 0, which is reserved");
  data.setUint32(end, id, true);
  return bytes;
}

export function encodeRequest(modelId, knownProfileId = 0) {
  const bytes = packet(PROFILE_REQUEST, 12);
  view(bytes).setUint16(4, modelId, true);
  view(bytes).setUint32(8, knownProfileId, true);
  return bytes;
}

export function encodeStatus(status) {
  const bytes = packet(PROFILE_STATUS, 8);
  bytes[4] = status;
  return bytes;
}

/** Parses a control packet, or returns null if it has to be ignored. */
export function parsePacket(bytes) {
  if (bytes.length < 4 || bytes[0] !== 0x4c || bytes[1] !== 0x56 || bytes[2] !== 2) return null;
  const data = view(bytes);
  switch (bytes[3]) {
    case VOICE_PROFILE:
      return parseProfile(bytes, data);
    case PROFILE_REQUEST:
      if (bytes.length !== 12) return null;
      return { type: "request", modelId: data.getUint16(4, true), knownProfileId: data.getUint32(8, true) };
    case PROFILE_STATUS:
      if (bytes.length !== 8 || ![UNCHANGED, UNAVAILABLE].includes(bytes[4])) return null;
      return { type: "status", status: bytes[4] };
    default:
      return null;
  }
}

function parseProfile(bytes, data) {
  if (bytes.length < 16) return null;
  const modelId = data.getUint16(4, true);
  const count = bytes[7];
  const scale = data.getFloat32(8, true);
  const end = 12 + Math.ceil(count / 2);
  if (bytes[6] !== FOUR_BIT_LINEAR || bytes.length !== end + 4) return null;
  if (!isValidDimension(modelId, count) || !isValidScale(scale)) return null;
  const halves = Array.from(bytes.subarray(12, end), (byte) => [byte >> 4, byte & 15]).flat();
  if (halves.length > count && halves[count] !== 0) return null;
  const values = halves.slice(0, count);
  const profileId = data.getUint32(end, true);
  if (profileId === 0 || profileId !== crc32(bytes.subarray(0, end))) return null;
  return {
    type: "profile",
    modelId,
    scale,
    values,
    profileId,
    embedding: Float32Array.from(values, (q) => (q - 7.5) * scale),
  };
}

// --- Splitting text: section 6 ---

const WHITESPACE = /[\u0009-\u000d\u0020\u0085\u00a0\u2028\u2029\u3000]+/g;
const encoder = new TextEncoder();

export const byteLength = (text) => encoder.encode(text).length;

/** Splits text into messages of at most `limit` UTF-8 bytes. */
export function splitText(text, limit = MAX_TEXT_BYTES) {
  if (limit < 4) throw new RangeError("limit must be at least 4");
  if (/\p{Surrogate}/u.test(text)) throw new RangeError("text contains unpaired surrogates");
  const chars = Array.from(text.replace(WHITESPACE, " ").replace(/^ | $/g, ""));
  const messages = [];
  let start = 0;
  while (start < chars.length) {
    const cut = findCut(chars, start, limit);
    messages.push(chars.slice(start, cut).join(""));
    start = chars[cut] === " " ? cut + 1 : cut;
  }
  return messages;
}

function findCut(chars, start, limit) {
  let size = 0;
  let sentenceEnd = null;
  let wordEnd = null;
  for (let end = start; end < chars.length; end++) {
    const char = chars[end];
    size += byteLength(char);
    if (size > limit) {
      if (sentenceEnd !== null) return sentenceEnd;
      return char === " " || wordEnd === null ? end : wordEnd;
    }
    if (char === " ") wordEnd = end;
    const ends = "。！？".includes(char) || (".!?…".includes(char) && chars[end + 1] === " ");
    if (2 * size >= limit && ends) sentenceEnd = end + 1;
  }
  return chars.length;
}

// --- Profile exchange: section 4 ---

/** At most 60 packets an hour, for all nodes together. */
class Budget {
  times = [];
  isUsedUp(now) {
    this.times = this.times.filter((at) => now - at < BUDGET_PERIOD);
    return this.times.length >= BUDGET;
  }
  spend(at) {
    this.times.push(at);
  }
  refund(at) {
    this.times.splice(this.times.indexOf(at), 1);
  }
}

const nothing = () => ({ sends: [], cancels: [] });

/**
 * A pure state machine: events and the time in seconds go in, packets to send come out.
 * Unlike the programs for real radios it sets no limit on the number of nodes it remembers.
 */
export class ProfileSession {
  #peers = new Map();
  #requests = new Budget();
  #replies = new Budget();

  /** `sharing` is "nobody", "everyone" or an array of node numbers. */
  constructor(localNode, modelId, { ownPacket = null, sharing = "nobody" } = {}) {
    Object.assign(this, { localNode, modelId, ownPacket, sharing });
  }

  /** The profile to speak a message of this node with, or null for the neutral voice. */
  voiceOf(node, now) {
    this.#expire(now);
    return this.#peers.get(node)?.profile ?? null;
  }

  /** Whether a voice may still arrive in reply to the first request: section 4.4. */
  isFirstRequestPending(node, now) {
    const peer = this.#peers.get(node);
    return Boolean(peer) && !peer.profile && peer.unanswered === 1 && now <= peer.windowEnds;
  }

  /** When the profile of this node was last confirmed, or null without one. */
  confirmedAt(node) {
    const peer = this.#peers.get(node);
    return peer?.profile ? peer.confirmedAt : null;
  }

  /** When a hold or retry delay for this node ends, or null if there is none. */
  quietUntil(node, now) {
    const peer = this.#peers.get(node);
    if (!peer) return null;
    if (now < peer.holdEnds) return peer.holdEnds;
    const retry = peer.requestedAt + RETRY_DELAYS[peer.unanswered - 1];
    return peer.unanswered > 0 && now < retry ? retry : null;
  }

  onText(sender, now, jitter) {
    if (!this.#isRemote(sender)) return nothing();
    this.#expire(now);
    const peer = this.#track(sender);
    if (peer.profile && now - peer.confirmedAt < PROFILE_FRESH) return nothing();
    if (now < peer.holdEnds) return nothing();
    if (peer.unanswered > 0 && now - peer.requestedAt < RETRY_DELAYS[peer.unanswered - 1]) return nothing();
    if (peer.unanswered === RETRY_DELAYS.length) peer.unanswered = 0;
    if (this.#requests.isUsedUp(now)) return nothing();

    peer.unanswered += 1;
    peer.requestedAt = now + jitter;
    peer.windowEnds = peer.requestedAt + REPLY_WINDOW;
    this.#requests.spend(peer.requestedAt);
    const payload = encodeRequest(this.modelId, peer.profile?.profileId ?? 0);
    return { sends: [{ to: sender, payload, at: peer.requestedAt }], cancels: [] };
  }

  onPacket(sender, to, payload, now) {
    if (to !== this.localNode || !this.#isRemote(sender)) return nothing();
    const parsed = parsePacket(payload);
    if (!parsed) return nothing();
    this.#expire(now);
    return parsed.type === "request" ? this.#answer(sender, parsed, now) : this.#accept(sender, parsed, now);
  }

  #accept(sender, parsed, now) {
    const peer = this.#peers.get(sender);
    if (!peer || now > peer.windowEnds) return nothing();
    if (parsed.type === "profile") {
      if (parsed.modelId !== this.modelId) return nothing();
      peer.profile = parsed;
      peer.confirmedAt = now;
    } else if (parsed.status === UNCHANGED) {
      if (!peer.profile) return nothing();
      peer.confirmedAt = now;
    } else {
      peer.profile = null;
      peer.holdEnds = now + UNAVAILABLE_HOLD;
    }
    peer.windowEnds = -Infinity;
    peer.unanswered = 0;
    if (now >= peer.requestedAt) return nothing();
    this.#requests.refund(peer.requestedAt);
    return { sends: [], cancels: [sender] };
  }

  #answer(sender, request, now) {
    const peer = this.#track(sender);
    if (now - peer.repliedAt < REPLY_INTERVAL || this.#replies.isUsedUp(now)) return nothing();
    peer.repliedAt = now;
    this.#replies.spend(now);
    const own = this.ownPacket && parsePacket(this.ownPacket);
    let payload;
    if (!own || own.modelId !== request.modelId || !this.#sharesWith(sender)) payload = encodeStatus(UNAVAILABLE);
    else if (own.profileId === request.knownProfileId) payload = encodeStatus(UNCHANGED);
    else payload = this.ownPacket;
    return { sends: [{ to: sender, payload, at: now }], cancels: [] };
  }

  #sharesWith(node) {
    return this.sharing === "everyone" || (Array.isArray(this.sharing) && this.sharing.includes(node));
  }

  #isRemote(node) {
    return ![0, BROADCAST, this.localNode].includes(node);
  }

  #track(node) {
    if (!this.#peers.has(node)) {
      this.#peers.set(node, {
        profile: null,
        confirmedAt: -Infinity,
        unanswered: 0,
        requestedAt: -Infinity,
        windowEnds: -Infinity,
        holdEnds: -Infinity,
        repliedAt: -Infinity,
      });
    }
    return this.#peers.get(node);
  }

  #expire(now) {
    for (const peer of this.#peers.values()) {
      if (peer.profile && now - peer.confirmedAt >= PROFILE_MAX_AGE) peer.profile = null;
    }
  }
}
