// When a radio asks for a voice again, worked out by two sessions of the real state machine.

import { parsePacket, ProfileSession, UNAVAILABLE, ZONOS3_MINI } from "./protocol.js";

const LISTENER = 1;
const SPEAKER = 2;
const JITTER = 1;
const MINUTE = 60;

/**
 * The speaker sends a text every minute. Returns what happens as { at, kind } in seconds.
 * `sharing` is "everyone" or "nobody", and the speaker answers requests made before `answersUntil`.
 */
export function timeline({ ownPacket, sharing, answersUntil = Infinity, duration }) {
  const listener = new ProfileSession(LISTENER, ZONOS3_MINI);
  const speaker = new ProfileSession(SPEAKER, ZONOS3_MINI, { ownPacket, sharing });
  const events = [];
  let held = false;
  for (let now = 0; now <= duration; now += MINUTE) {
    const { sends } = listener.onText(SPEAKER, now, JITTER);
    const holds = listener.voiceOf(SPEAKER, now) !== null;
    if (held && !holds) events.push({ at: now, kind: "deleted" });
    held = holds;
    for (const { at, payload } of sends) {
      events.push({ at, kind: "request" });
      if (at >= answersUntil) continue;
      for (const reply of speaker.onPacket(LISTENER, SPEAKER, payload, at).sends) {
        listener.onPacket(SPEAKER, LISTENER, reply.payload, at);
        const { type, status } = parsePacket(reply.payload);
        events.push({ at, kind: type === "profile" ? "voice" : status === UNAVAILABLE ? "unavailable" : "unchanged" });
      }
      held = listener.voiceOf(SPEAKER, at) !== null;
    }
  }
  return events;
}
