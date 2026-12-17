import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { airtime, PRESETS } from "../js/airtime.js";
import * as lv from "../js/protocol.js";

const load = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url)));
const vectors = load("../../core/test-vectors.json");
const { scenarios } = load("../../core/session-scenarios.json");
const registry = load("../../core/models.json");
const demo = load("../voices.json");

const floats = (hex) => new Float32Array(lv.fromHex(hex).buffer);
const floatHex = (values) => lv.toHex(new Uint8Array(Float32Array.from(values).buffer));

test("profiles", () => {
  for (const v of vectors.profiles) {
    assert.equal(lv.toHex(lv.encodeProfile(floats(v.embedding_f32le_hex), v.model_id)), v.packet_hex, v.name);
    const parsed = lv.parsePacket(lv.fromHex(v.packet_hex));
    assert.equal(parsed.profileId, v.profile_id, v.name);
    assert.equal(floatHex(parsed.embedding), v.decoded_f32le_hex, v.name);
  }
  for (const v of vectors.foreign_profiles) {
    const parsed = lv.parsePacket(lv.fromHex(v.packet_hex));
    assert.equal(parsed.modelId, v.model_id, v.name);
    assert.equal(floatHex(parsed.embedding), v.decoded_f32le_hex, v.name);
  }
});

test("embeddings that cannot be encoded", () => {
  for (const v of vectors.unencodable_embeddings) {
    assert.throws(() => lv.encodeProfile(floats(v.embedding_f32le_hex), v.model_id ?? 1), RangeError, v.name);
  }
  assert.throws(() => lv.encodeProfile([1, 2, 3]), RangeError);
});

test("requests and status replies", () => {
  for (const v of vectors.requests) {
    assert.equal(lv.toHex(lv.encodeRequest(v.model_id, v.known_profile_id)), v.packet_hex, v.name);
    const { modelId, knownProfileId } = lv.parsePacket(lv.fromHex(v.packet_hex));
    assert.deepEqual([modelId, knownProfileId], [v.model_id, v.known_profile_id], v.name);
  }
  for (const v of vectors.statuses) {
    assert.equal(lv.toHex(lv.encodeStatus(v.status)), v.packet_hex, v.name);
    assert.equal(lv.parsePacket(lv.fromHex(v.packet_hex)).status, v.status, v.name);
  }
  for (const v of vectors.lenient) assert.ok(lv.parsePacket(lv.fromHex(v.packet_hex)), v.name);
});

test("invalid packets are ignored", () => {
  for (const v of vectors.invalid_packets) {
    assert.equal(lv.parsePacket(lv.fromHex(v.packet_hex)), null, v.name);
  }
});

test("splitting text", () => {
  for (const v of vectors.splits) assert.deepEqual(lv.splitText(v.text, v.limit), v.messages, v.name);
  assert.throws(() => lv.splitText("\ud800"), RangeError);
});

for (const s of scenarios) {
  test(`session: ${s.name}`, () => {
    const ownPacket = (hex) => (hex ? lv.fromHex(hex) : null);
    const session = new lv.ProfileSession(s.local_node, s.model_id, {
      ownPacket: ownPacket(s.own_profile_hex),
      sharing: s.sharing,
    });
    s.steps.forEach((step, index) => {
      let effects = { sends: [], cancels: [] };
      if (step.event === "text") effects = session.onText(step.from, step.at, step.jitter);
      else if (step.event === "packet") {
        effects = session.onPacket(step.from, step.to, lv.fromHex(step.payload_hex), step.at);
      } else if (step.event === "share") session.sharing = step.sharing;
      else if (step.event === "record") session.ownPacket = ownPacket(step.own_profile_hex);
      else assert.fail(`unknown event ${step.event}`);

      const at = `step ${index}`;
      const sends = effects.sends.map(({ at, to, payload }) => ({ at, to, payload_hex: lv.toHex(payload) }));
      if (step.expect?.sends) assert.deepEqual(sends, step.expect.sends, at);
      assert.deepEqual(effects.cancels, step.expect?.cancels ?? [], at);
      if (step.expect && "voice" in step.expect) {
        assert.equal(session.voiceOf(step.from, step.at)?.profileId ?? null, step.expect.voice, at);
      }
    });
  });
}

test("time on air agrees with the table in section 2.2 of the specification", () => {
  const table = {
    "Long Slow": [3.5, 5.9, 13.8],
    "Long Fast": [0.6, 1.0, 2.1],
    "Medium Fast": [0.2, 0.3, 0.6],
    "Short Fast": [0.05, 0.09, 0.2],
  };
  for (const [name, expected] of Object.entries(table)) {
    [12, 60, 208].forEach((bytes, i) => {
      // The table is rounded to one digit, or to two below 0.1 s.
      const tolerance = expected[i] < 0.1 ? 0.005 : 0.05;
      const actual = airtime(bytes, PRESETS[name], { direct: true, control: bytes !== 60 });
      assert.ok(Math.abs(actual - expected[i]) <= tolerance, `${name}, ${bytes} bytes: ${actual}`);
    });
  }
});

test("the voices of the demo are valid packets with complete audio", () => {
  assert.equal(demo.neutral.packet_hex, registry.models[0].neutral_voice.packet_hex);
  const voices = [demo.neutral, ...demo.voices];
  assert.equal(new Set(voices.map((v) => v.packet_hex)).size, voices.length);
  for (const voice of voices) {
    const bytes = lv.fromHex(voice.packet_hex);
    assert.equal(bytes.length, 208);
    assert.equal(lv.parsePacket(bytes).type, "profile");
    assert.equal(voice.clips.length, demo.lines.length);
    for (const clip of [...voice.clips, voice.recording].filter(Boolean)) {
      assert.ok(readFileSync(new URL(`../${clip.file}`, import.meta.url)).length > 5000, clip.file);
    }
  }
});
