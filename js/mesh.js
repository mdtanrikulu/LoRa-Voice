// Two simulated radios in range of each other, with a simulated clock.
//
// `send` runs a whole message through the protocol at once and returns what happened as a list
// of beats in the order in which a person would notice them. Drawing and sound are up to the
// caller, so all of this can be tested without a browser.

import { airtime, PRESETS } from "./airtime.js";
import { byteLength, parsePacket, ProfileSession, splitText, UNCHANGED, ZONOS3_MINI } from "./protocol.js";

/** How long a receiver holds back a first message while it waits for the voice: section 4.4. */
export const HOLD = 10;
/** Firmware refuses a text that comes sooner after the last one: section 2.1. */
const TEXT_INTERVAL = 2.5;
const NODES = { a: 0x0a1b2c3d, b: 0x4e5f6071 };
export const other = (side) => (side === "a" ? "b" : "a");

export class Mesh {
  now = 0;
  preset = "Long Fast";
  loseNextVoice = false;
  /** Who has been heard before, by side. */
  heard = new Set();

  /** `people` maps "a" and "b" to { packet, sharing }, with sharing true or false. */
  constructor(people, random = Math.random) {
    this.random = random;
    this.sessions = {};
    for (const side of ["a", "b"]) {
      this.sessions[side] = new ProfileSession(NODES[side], ZONOS3_MINI, { ownPacket: people[side].packet });
      this.share(side, people[side].sharing);
    }
  }

  share(side, on) {
    this.sessions[side].sharing = on ? "everyone" : "nobody";
  }

  /** Whether `side` has the voice of the other person. */
  knowsVoice(side) {
    return this.sessions[side].voiceOf(NODES[other(side)], this.now) !== null;
  }

  wait(seconds) {
    this.now += seconds;
  }

  /** Sends what `from` says. `speechSeconds` is how long the receiver takes to speak it. */
  send(from, text, speechSeconds = 4) {
    const to = other(from);
    const listener = this.sessions[to];
    const beats = [];
    const put = (what, sender, bytes, extra = {}) => {
      const seconds = airtime(bytes, PRESETS[this.preset], { control: what !== "text" });
      beats.push({ kind: "air", what, from: sender, to: other(sender), bytes, seconds, at: this.now, ...extra });
      this.now += seconds;
    };

    const messages = splitText(text);
    if (messages.length === 0) return beats;
    beats.push({ kind: "recognise", from, text: messages.join(" "), packets: messages.length });

    const isFirst = !this.heard.has(from);
    this.heard.add(from);
    let request = null;
    let deadline = null;
    let nextText = this.now;
    messages.forEach((message, index) => {
      this.now = Math.max(this.now, nextText);
      nextText = this.now + TEXT_INTERVAL;
      put("text", from, byteLength(message), { text: message, part: index + 1, parts: messages.length });
      const [low, high] = [0.5, 3];
      const { sends } = listener.onText(NODES[from], this.now, low + this.random() * (high - low));
      request ??= sends[0] ?? null;
      deadline ??= this.now + HOLD;
    });

    const speak = (reason) => {
      const voice = listener.voiceOf(NODES[from], this.now) ? "own" : "neutral";
      beats.push({ kind: "speak", node: to, from, text: messages.join(" "), voice, reason });
    };

    if (!request) {
      speak(this.knowsVoice(to) ? "known" : "quiet");
      this.now += speechSeconds;
      return beats;
    }

    const holds = isFirst && listener.isFirstRequestPending(NODES[from], this.now);
    let spoken = false;
    if (!holds) {
      speak(this.knowsVoice(to) ? "known" : "retry");
      spoken = true;
    }

    this.now = Math.max(this.now, request.at);
    const refresh = parsePacket(request.payload).knownProfileId !== 0;
    put("request", to, request.payload.length, { payload: request.payload, refresh, waits: !spoken });
    const [reply] = this.sessions[from].onPacket(NODES[to], NODES[from], request.payload, this.now).sends;
    if (reply) {
      const parsed = parsePacket(reply.payload);
      const what = parsed.type === "profile" ? "voice" : parsed.status === UNCHANGED ? "unchanged" : "unavailable";
      const lost = what === "voice" && this.loseNextVoice;
      const arrives = this.now + airtime(reply.payload.length, PRESETS[this.preset], { control: true });
      if (!spoken && !lost && arrives > deadline) {
        speak("slow");
        spoken = true;
      }
      put(what, from, reply.payload.length, { payload: reply.payload, lost });
      if (lost) this.loseNextVoice = false;
      else listener.onPacket(NODES[from], NODES[to], reply.payload, this.now);
      if (!spoken) {
        if (lost) this.now = Math.max(this.now, deadline);
        speak(lost ? "lost" : what === "voice" ? "arrived" : "unavailable");
      }
    } else if (!spoken) {
      this.now = Math.max(this.now, deadline);
      speak("unanswered");
    }
    this.now += speechSeconds;
    return beats;
  }
}
