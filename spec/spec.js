// The figures of the specification. The text itself works without this script.

import { airtime, PRESETS } from "../js/airtime.js";
import { h } from "../js/draw.js";
import { inspect } from "../js/inspect.js";
import { byteLength, encodeRequest, encodeStatus, fromHex, splitText, toHex, UNCHANGED, ZONOS3_MINI } from "../js/protocol.js";
import { timeline } from "../js/timeline.js";

const $ = (id) => document.getElementById(id);
const { voices } = await (await fetch(new URL("../voices.json", import.meta.url))).json();
const profile = fromHex(voices[0].packet_hex);
const packets = { profile, request: encodeRequest(ZONOS3_MINI), status: encodeStatus(UNCHANGED) };

const seconds = (value) => `${value.toFixed(value < 1 ? 2 : 1)} s`;

/** One element per byte, coloured by field. `create` gets the byte, its position and its field. */
function cells(bytes, fields, create) {
  return fields.flatMap((field, index) =>
    Array.from(bytes.subarray(field.offset, field.offset + field.size), (byte, i) => {
      const cell = create(byte, field.offset + i, index);
      cell.classList.add(`f-${field.kind}`);
      const strength = Math.abs(byte > 127 ? byte - 256 : byte) / 127;
      cell.style.setProperty("--s", `${Math.round(25 + 75 * Math.min(1, strength * 1.6))}%`);
      return cell;
    }),
  );
}

// --- The three packets at the top ---

for (const element of document.querySelectorAll("[data-packet]")) {
  const bytes = packets[element.dataset.packet];
  element.style.setProperty("--voice", "#a478ff");
  element.append(...cells(bytes, inspect(bytes).fields, () => h("i")));
}

// --- Contents ---

const links = new Map([...document.querySelectorAll("#contents a")].map((a) => [a.hash.slice(1), a]));
const headings = [...links.keys()].map($);
const narrow = matchMedia("(max-width: 960px)");
const fold = () => ($("contents").open = !narrow.matches);
narrow.addEventListener("change", fold);
fold();
$("contents").addEventListener("click", (event) => {
  if (narrow.matches && event.target.closest("a")) $("contents").open = false;
});

let current = null;
function markCurrent() {
  const passed = headings.filter((heading) => heading.getBoundingClientRect().top < 140);
  const next = links.get(passed.at(-1)?.id) ?? null;
  if (next === current) return;
  current?.removeAttribute("aria-current");
  next?.setAttribute("aria-current", "true");
  current = next;
  const box = $("contents");
  if (next && !narrow.matches) box.scrollTop = next.offsetTop - box.clientHeight / 2;
}
addEventListener("scroll", markCurrent, { passive: true });
markCurrent();

// --- 2.2 Airtime ---

function showAirtime() {
  const size = Number($("air-size").value);
  const count = Number($("air-count").value);
  $("air-bytes").textContent = `${size} ${size === 1 ? "byte" : "bytes"}`;
  $("air-hops").textContent = count;
  const times = Object.entries(PRESETS).map(([name, preset]) => [name, count * airtime(size, preset, { direct: true })]);
  const longest = Math.max(...times.map(([, time]) => time));
  $("air-bars").replaceChildren(
    ...times.map(([name, time]) => {
      const bar = h("i");
      bar.style.width = `${(80 * time) / longest}%`;
      return h("div", { className: "bar" }, name, h("div", { className: "track" }, bar, h("span", {}, seconds(time))));
    }),
  );
}
$("air-size").oninput = $("air-count").oninput = showAirtime;
showAirtime();

// --- 3 Packets ---

const changed = (bytes, index, value) => Uint8Array.from(bytes, (byte, i) => (i === index ? value : byte));
const SAMPLES = [
  ["Voice profile", packets.profile],
  ["Request", packets.request],
  ["Status", packets.status],
  ["Damaged in transit", changed(profile, 100, profile[100] ^ 0x10)],
  ["Cut short", profile.slice(0, 150)],
  ["Future version", changed(packets.request, 2, 3)],
];
let picked = 0;

function showPacket(bytes, sample = null) {
  const { name, fields, problem } = inspect(bytes);
  picked = Math.min(picked, Math.max(0, fields.length - 1));
  const pick = (index) => {
    picked = index;
    $("bytes").childNodes.forEach((cell) => cell.classList.toggle("picked", Number(cell.dataset.field) === index));
    $("fields").childNodes.forEach((row, i) => {
      row.ariaExpanded = String(i === index);
      row.querySelector(".note").hidden = i !== index;
    });
  };
  $("samples").childNodes.forEach((button, i) => (button.ariaPressed = String(i === sample)));
  $("bytes").replaceChildren(
    ...cells(bytes, fields, (byte, at, index) => {
      const text = byte.toString(16).padStart(2, "0");
      // The rows below do the same for the keyboard, without 208 stops.
      const cell = h("button", { type: "button", tabIndex: -1, title: `Byte ${at}: ${fields[index].name}`, onclick: () => pick(index) }, text);
      cell.dataset.field = index;
      return cell;
    }),
  );
  $("bytes").setAttribute("aria-hidden", "true");
  $("judgement").className = problem ? "bad" : "";
  $("judgement").textContent = problem ? `Ignored. ${problem}` : `Accepted: ${name}, ${bytes.length} bytes.`;
  $("fields").replaceChildren(
    ...fields.map((field, index) => {
      const last = field.offset + field.size - 1;
      return h(
        "button",
        { type: "button", className: `f-${field.kind}`, onclick: () => pick(index) },
        h("span", { className: "at" }, field.size === 1 ? `${last}` : `${field.offset}–${last}`),
        h("b", {}, field.name),
        h("span", { className: "type" }, field.type),
        h("span", { className: "value" }, field.value),
        h("span", { className: "note" }, field.note),
      );
    }),
  );
  pick(picked);
}

function showSample(index) {
  const bytes = SAMPLES[index][1];
  $("paste-hex").value = toHex(bytes);
  showPacket(bytes, index);
}
$("samples").append(
  ...SAMPLES.map(([name], index) => h("button", { type: "button", className: "plain", onclick: () => showSample(index) }, name)),
);
$("paste").onsubmit = (event) => event.preventDefault();
$("paste-hex").oninput = () => {
  const digits = $("paste-hex").value.replace(/0x/gi, "").replace(/[\s,:]/g, "");
  if (/^([0-9a-f]{2})*$/i.test(digits) && digits.length <= 1024) {
    showPacket(fromHex(digits));
    return;
  }
  $("judgement").className = "bad";
  $("judgement").textContent =
    digits.length > 1024 ? "This is longer than any packet." : /[^0-9a-f]/i.test(digits) ? "This is not hexadecimal." : "The last byte has only one digit.";
};
showSample(0);

// --- 4 When a radio asks ---

const MINUTE = 60;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;
const DURATION = 10 * DAY;
const START = 20;
const place = (at) => `${(100 * Math.log(Math.max(at, START) / START)) / Math.log(DURATION / START)}%`;

const LANES = [
  ["They share their voice", "One request, one voice. After that a short check whenever the voice is a day old.", { sharing: "everyone" }],
  ["They do not share it", "One request an hour, each answered with “unavailable”. They may change their mind.", { sharing: "nobody" }],
  ["They never answer", "A normal radio without LoRa-Voice. The pauses grow: 5 minutes, 15 minutes, a day, then again from the start.", { sharing: "nobody", answersUntil: 0 }],
  ["They answer once, then never again", "The voice stays in use for a week without being confirmed. Then it is deleted.", { sharing: "everyone", answersUntil: HOUR }],
];
const TICKS = [[MINUTE, "1 min"], [5 * MINUTE, "5 min"], [20 * MINUTE, "20 min"], [2 * HOUR, "2 h"], [DAY, "1 day"], [7 * DAY, "7 days"]];

function ticks() {
  return h(
    "div",
    { className: "ticks" },
    ...TICKS.map(([at, label]) => {
      const tick = h("span", { className: at === 5 * MINUTE || at === MINUTE ? "minor" : "" }, label);
      tick.style.left = place(at);
      return tick;
    }),
  );
}
$("lanes").append(
  ...LANES.map(([title, note, options]) => {
    const events = timeline({ ownPacket: profile, duration: DURATION, ...options });
    const requests = events.filter((event) => event.kind === "request").length;
    const answered = new Set(events.filter((event) => !["request", "deleted"].includes(event.kind)).map((event) => event.at));
    const marks = events
      .filter((event) => event.kind !== "request" || !answered.has(event.at))
      .map(({ at, kind }) => {
        const mark = h("i", { className: `m-${kind}` });
        mark.style.left = place(at);
        return mark;
      });
    return h(
      "div",
      { className: "lane" },
      h("h5", {}, title, h("span", {}, `${requests} requests in ten days`)),
      h("p", {}, note),
      h("div", { className: "rail", ariaHidden: "true" }, ...marks),
    );
  }),
  ticks(),
);

// --- 6 Splitting ---

const TEXTS = {
  Sentences:
    "We reached the hut before dark. The path is clear up to the second bridge, but the last part is icy and needs care. Please bring the spare batteries and the big rope! Who is coming up tomorrow? We will start the stove at six, so there is hot tea for everyone who arrives early.",
  "One long sentence":
    "We walked along the river for most of the day and then up through the forest to the old hut where the stove still works and the roof is dry and there is enough wood for at least two more nights if nobody forgets to close the door behind them",
  Japanese: "おはようございます。今日は空が晴れていて、谷全体がよく見えます。橋は通れますが、上の道はまだ凍っているので気をつけてください。夕方までに山小屋に着く予定です。予備の電池を持ってきてもらえますか？",
};

function cutReason(message, next, limit) {
  if (next === undefined) return "The rest";
  // Sentences are tried first, so a cut that could be one is one.
  const long = 2 * byteLength(message) >= limit;
  if (long && /[。！？]$/.test(message)) return "Cut after a sentence";
  if (long && /[.!?…]$/.test(message) && next.space) return "Cut after a sentence";
  return next.space ? "Cut between words" : "Cut between characters";
}

function showSplit() {
  const limit = Number($("split-limit").value);
  $("split-bytes").textContent = `${limit} bytes${limit === 200 ? ", as on the radio" : ""}`;
  const text = $("split-text").value.toWellFormed?.() ?? $("split-text").value;
  let rest = splitText(text, 1e9)[0] ?? "";
  const messages = splitText(text, limit);
  $("split-result").replaceChildren(
    ...messages.map((message, i) => {
      rest = rest.slice(message.length);
      const next = i + 1 < messages.length ? { space: rest.startsWith(" ") } : undefined;
      if (next?.space) rest = rest.slice(1);
      return h("li", {}, message, h("small", {}, h("span", {}, cutReason(message, next, limit)), h("span", {}, `${byteLength(message)} bytes`)));
    }),
  );
}
$("split-samples").append(
  ...Object.entries(TEXTS).map(([name, text]) =>
    h("button", { type: "button", className: "plain", onclick: () => (($("split-text").value = text), showSplit()) }, name),
  ),
);
$("split-text").value = TEXTS.Sentences;
$("split-text").oninput = $("split-limit").oninput = showSplit;
showSplit();
