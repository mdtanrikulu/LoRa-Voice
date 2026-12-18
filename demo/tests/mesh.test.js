import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { Mesh } from "../js/mesh.js";
import { fromHex } from "../js/protocol.js";

const demo = JSON.parse(readFileSync(new URL("../voices.json", import.meta.url)));
const person = (i, sharing = true) => ({ packet: fromHex(demo.voices[i].packet_hex), sharing });
const mesh = (a = true, b = true) => new Mesh({ a: person(0, a), b: person(1, b) }, () => 0.5);
const story = (beats) =>
  beats.map((b) => (b.kind === "air" ? b.what : b.kind === "speak" ? `speak ${b.voice}` : b.kind));

test("a first message fetches the voice, later ones are text only", () => {
  const m = mesh();
  const beats = m.send("a", "Hello.");
  assert.deepEqual(story(beats), ["recognise", "text", "request", "voice", "speak own"]);
  assert.deepEqual(beats.filter((b) => b.kind === "air").map((b) => b.bytes), [6, 12, 112]);
  assert.deepEqual(story(m.send("a", "Again.")), ["recognise", "text", "speak own"]);
  assert.ok(m.knowsVoice("b") && !m.knowsVoice("a"));
});

test("the device refuses texts that follow too soon, so there is a pause between them", () => {
  const m = mesh();
  m.preset = "Short Fast";
  const texts = m.send("a", "This is a sentence of forty characters. ".repeat(12)).filter((b) => b.what === "text");
  assert.equal(texts.length, 3);
  assert.deepEqual(texts.map((b) => b.at), [0, 2.5, 5]);
});

test("without sharing the neutral voice speaks, and nobody asks again for an hour", () => {
  const m = mesh(false);
  assert.deepEqual(story(m.send("a", "Hello.")), ["recognise", "text", "request", "unavailable", "speak neutral"]);
  assert.deepEqual(story(m.send("a", "Again.")), ["recognise", "text", "speak neutral"]);
  m.share("a", true);
  m.wait(3600);
  // Only the very first message of a node waits for its voice.
  assert.deepEqual(story(m.send("a", "Now?")), ["recognise", "text", "speak neutral", "request", "voice"]);
  assert.deepEqual(story(m.send("a", "And now?")), ["recognise", "text", "speak own"]);
});

test("a lost voice is asked for again after five minutes", () => {
  const m = mesh();
  m.loseNextVoice = true;
  const beats = m.send("a", "Hello.");
  assert.deepEqual(story(beats), ["recognise", "text", "request", "voice", "speak neutral"]);
  assert.equal(beats.at(-1).reason, "lost");
  assert.deepEqual(story(m.send("a", "Again.")), ["recognise", "text", "speak neutral"]);
  m.wait(300);
  assert.deepEqual(story(m.send("a", "Once more.")), ["recognise", "text", "speak neutral", "request", "voice"]);
  assert.deepEqual(story(m.send("a", "And now.")), ["recognise", "text", "speak own"]);
});

test("after a day the voice is checked with a few bytes, and a withdrawn one is deleted", () => {
  const m = mesh();
  m.send("a", "Hello.");
  m.wait(86400);
  assert.deepEqual(story(m.send("a", "Next day.")), ["recognise", "text", "speak own", "request", "unchanged"]);
  m.share("a", false);
  m.wait(86400);
  assert.deepEqual(story(m.send("a", "Day three.")), ["recognise", "text", "speak own", "request", "unavailable"]);
  assert.ok(!m.knowsVoice("b"));
});

test("on the slowest preset the voice arrives after the first message was spoken", () => {
  const m = mesh();
  m.preset = "Long Slow";
  assert.deepEqual(story(m.send("a", "Hello.")), ["recognise", "text", "request", "speak neutral", "voice"]);
  assert.deepEqual(story(m.send("a", "Again.")), ["recognise", "text", "speak own"]);
});

test("long texts become several packets with one request, empty ones nothing", () => {
  const beats = mesh().send("a", "This is a sentence of forty characters. ".repeat(8));
  assert.deepEqual(story(beats), ["recognise", "text", "text", "request", "voice", "speak own"]);
  assert.deepEqual(mesh().send("a", "  "), []);
});
