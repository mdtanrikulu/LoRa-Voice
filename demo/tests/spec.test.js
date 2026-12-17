import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";

import { inspect } from "../js/inspect.js";
import { fromHex, parsePacket } from "../js/protocol.js";
import { timeline } from "../js/timeline.js";
import { build, OUTPUT } from "../tools/build_spec.js";

const load = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url)));
const vectors = load("../../core/test-vectors.json");
const ownPacket = fromHex(load("../voices.json").voices[0].packet_hex);
const page = readFileSync(OUTPUT, "utf8");

test("the page is up to date", () => {
  assert.ok(page === build(), "run: node tools/build_spec.js");
});

test("the page has every word of the specification", () => {
  const words = (text) => text.match(/[\p{L}\p{N}_]+/gu);
  // Without numbers of headings and lists, the title, the drawing and link targets.
  const source = readFileSync(new URL("../../core/protocol.md", import.meta.url), "utf8")
    .replace(/^# .*/, "")
    .replace(/^(#+ |) *\d[\d.]*\.? (?=\S)/gm, (match, marks) => (marks || /\. $/.test(match) ? " " : match))
    .replace(/```\n Alice[^]*?```/, "")
    .replace(/\]\(https:[^)]+\)/g, "]");
  const text = page
    .slice(page.indexOf("<main>"), page.indexOf("</main>"))
    .replace(/<figure[^]*?<\/figure>/g, "")
    .replace(/(<h\d[^>]*><a[^>]*>)<span>.*?<\/span>/g, "$1")
    .replace(/<[^>]+>/g, " ")
    .replace(/&(lt|gt|amp|quot);/g, " ");
  assert.equal(words(text).join(" "), words(source).join(" "));
});

test("links within the page lead somewhere", () => {
  const ids = [...page.matchAll(/ id="([^"]+)"/g)].map((match) => match[1]);
  assert.equal(new Set(ids).size, ids.length);
  for (const [, target] of page.matchAll(/href="#([^"]+)"/g)) assert.ok(ids.includes(target), target);
  for (const [, file] of page.matchAll(/blob\/main\/([^"]+)"/g)) assert.ok(existsSync(new URL(`../../${file}`, import.meta.url)), file);
});

test("the inspector agrees with the parser and names a reason", () => {
  const valid = ["profiles", "foreign_profiles", "requests", "statuses", "lenient"].flatMap((key) => vectors[key]);
  const all = [...valid, ...vectors.invalid_packets].map((v) => [v.name, fromHex(v.packet_hex)]);
  for (let length = 0; length < ownPacket.length; length++) all.push([`cut to ${length}`, ownPacket.slice(0, length)]);
  for (let i = 0; i < ownPacket.length; i++) all.push([`byte ${i}`, ownPacket.map((byte, at) => (at === i ? byte ^ 0xff : byte))]);
  for (const [name, bytes] of all) {
    const { fields, problem } = inspect(bytes);
    assert.equal(problem === null, parsePacket(bytes) !== null, `${name}: ${problem}`);
    assert.doesNotMatch(problem ?? "", /undefined|NaN/, name);
    let end = 0;
    for (const field of fields) {
      assert.equal(field.offset, end, name);
      end += field.size;
    }
    assert.equal(end, bytes.length, name);
  }
});

test("requests over ten days", () => {
  const DAY = 86400;
  const run = (options) => timeline({ ownPacket, duration: 10 * DAY, ...options });
  const times = (events, kind) => events.filter((event) => event.kind === kind).map((event) => event.at);

  const shared = run({ sharing: "everyone" });
  assert.equal(times(shared, "voice").length, 1);
  assert.equal(times(shared, "request").length, 10);
  assert.equal(times(shared, "unchanged").length, 9);

  const hourly = times(run({ sharing: "nobody" }), "request");
  assert.ok(hourly.slice(1).every((at, i) => at - hourly[i] >= 3600 && at - hourly[i] <= 3660));

  const silent = times(run({ sharing: "nobody", answersUntil: 0 }), "request");
  const pauses = silent.slice(1, 5).map((at, i) => at - silent[i]);
  [300, 900, DAY, 300].forEach((pause, i) => assert.ok(pauses[i] >= pause && pauses[i] <= pause + 60, `${pauses}`));

  const [deleted, ...more] = times(run({ sharing: "everyone", answersUntil: 3600 }), "deleted");
  assert.deepEqual(more, []);
  assert.ok(deleted >= 7 * DAY && deleted <= 7 * DAY + 60);
});
