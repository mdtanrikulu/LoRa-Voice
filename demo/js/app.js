import { airtime, audioAirtime, PRESETS } from "./airtime.js";
import { h, icons, person, voicePrint, waveform } from "./draw.js";
import { Mesh, other } from "./mesh.js";
import { byteLength, fromHex, parsePacket } from "./protocol.js";
import { playClip, readAloud, sleep, Stopped } from "./sound.js";

const COLORS = {
  imogen: "#a478ff",
  cillian: "#ff6a55",
  wyatt: "#37a9f5",
  morgana: "#2cc48a",
  thaddeus: "#ff9d2e",
  sakura: "#ff74c3",
};
const NEUTRAL = "#a9b9bc";
const $ = (id) => document.getElementById(id);
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

const data = await (await fetch("voices.json")).json();
for (const voice of data.voices) {
  voice.color = COLORS[voice.key];
  voice.packet = fromHex(voice.packet_hex);
  voice.values = [...parsePacket(voice.packet).values];
}
data.neutral.color = NEUTRAL;
const voiceByKey = Object.fromEntries(data.voices.map((voice) => [voice.key, voice]));

const state = {
  people: { a: { voice: voiceByKey.cillian, sharing: true }, b: { voice: voiceByKey.imogen, sharing: true } },
  speaker: "a",
  muted: false,
  lab: voiceByKey.cillian,
  damaged: null,
  totals: { bytes: 0, seconds: 0, packets: 0, voices: 0 },
};
let mesh = newMesh();
let running = null;
let queue = Promise.resolve();

function newMesh() {
  const { a, b } = state.people;
  const side = ({ voice, sharing }) => ({ packet: voice.packet, sharing });
  const result = new Mesh({ a: side(a), b: side(b) });
  result.preset = $("preset").value || "Long Fast";
  result.loseNextVoice = $("lose").checked;
  return result;
}

const voiceOf = (side) => state.people[side].voice;
const nameOf = (side) => voiceOf(side).name;
const duration = (seconds) => `${seconds < 0.1 ? seconds.toFixed(2) : seconds.toFixed(1)} s`;

// --- Running one thing at a time ---

/** Stops whatever is running and then runs `job`. Jobs never overlap. */
function run(job) {
  running?.abort();
  const controller = new AbortController();
  running = controller;
  queue = queue.then(async () => {
    try {
      await job(controller.signal);
    } catch (error) {
      if (!(error instanceof Stopped)) console.error(error);
    }
    clearStage();
    if (running === controller) running = null;
  });
  return queue;
}

// --- The scene ---

function drawPeople() {
  for (const side of ["a", "b"]) {
    const voice = voiceOf(side);
    $(`person-${side}`).replaceChildren(person(voice.key, voice.color));
    $(`bubble-${side}`).style.setProperty("--voice", voice.color);
  }
  drawRadios();
}

function drawRadios(arrivedAt = null) {
  for (const side of ["a", "b"]) {
    const mine = voiceOf(side);
    const theirs = voiceOf(other(side));
    const known = mesh.knowsVoice(side);
    const ring = (content) => h("div", { className: "ring" }, content);
    $(`radio-${side}`).replaceChildren(
      h("h2", {}, `${mine.name}'s radio`),
      h(
        "div",
        { className: "slots" },
        h("div", { className: "slot", voice: mine.color }, ring(voicePrint(mine.values, mine.color)), h("span", {}, "Own voice")),
        h(
          "div",
          { className: `slot ${known ? "" : "empty"} ${arrivedAt === side ? "new" : ""}`, voice: theirs.color },
          ring(known ? voicePrint(theirs.values, theirs.color) : "?"),
          h("span", {}, `${theirs.name}'s voice`, known ? null : h("span", { className: "unknown" }, ": unknown")),
        ),
      ),
    );
  }
}

function clearStage() {
  $("chip").hidden = true;
  for (const side of ["a", "b"]) {
    $(`bubble-${side}`).hidden = true;
    $(`person-${side}`).classList.remove("talking", "busy");
  }
}

function bubble(side, title, text, { color = null, wave = null } = {}) {
  const element = $(`bubble-${side}`);
  element.className = `bubble ${side === "a" ? "left" : "right"} ${color ? "device" : ""}`;
  if (color) element.style.setProperty("--voice", color);
  element.replaceChildren(h("b", {}, title), h("p", {}, text), ...(wave ? [wave] : []));
  element.hidden = false;
}

const CHIPS = {
  text: () => ["Text", icons.text()],
  request: () => ["Voice, please?", "?"],
  voice: (beat) => [`${nameOf(beat.from)}'s voice`, voicePrint(voiceOf(beat.from).values, voiceOf(beat.from).color)],
  unchanged: () => ["Still the same", "="],
  unavailable: () => ["Not shared", "×"],
};

/** Seconds a packet waits half way, so that its size and time on air can be read. */
const READING_TIME = 1.6;

/** Lets a packet fly from one radio to the other. */
async function fly(beat, signal) {
  const chip = $("chip");
  const [title, icon] = CHIPS[beat.what](beat);
  const size = h("small", {}, `${beat.bytes} bytes, ${duration(beat.seconds)} on air`);
  chip.className = `chip ${beat.what}`;
  chip.style.setProperty("--voice", voiceOf(beat.from).color);
  chip.replaceChildren(h("span", { className: "icon" }, icon), h("span", {}, title, size));
  chip.hidden = false;
  $(`person-${beat.from}`).classList.add("busy");

  const place = (share) => {
    const width = $("stage").clientWidth;
    const height = $("stage").clientHeight;
    const edge = chip.offsetWidth / 2;
    const start = Math.max(edge, width * 0.16);
    const x = start + (width - 2 * start) * (beat.from === "a" ? share : 1 - share);
    const y = height * 0.62 - Math.sin(share * Math.PI) * height * 0.34;
    chip.style.transform = `translate(${x - edge}px, ${y - chip.offsetHeight / 2}px)`;
  };
  const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - 2 * (1 - t) ** 2);
  const half = Math.min(1.3, 0.7 + beat.seconds * 0.2);
  const move = (from) => sleep(half, signal, (share) => place(from + ease(share) / 2));
  if (reducedMotion.matches) place(0.5);
  else await move(0);
  chip.classList.add("reading");
  await sleep(READING_TIME, signal);
  chip.classList.remove("reading");
  if (beat.lost) {
    chip.classList.add("lost");
    chip.replaceChildren(h("span", { className: "icon" }, "×"), h("span", {}, "Lost on the way", h("small", {}, "Nothing arrives")));
    place(0.5);
    await sleep(1.6, signal);
  } else if (!reducedMotion.matches) {
    await move(0.5);
  }
  chip.hidden = true;
  $(`person-${beat.from}`).classList.remove("busy");
}

// --- The explanation ---

const STEP = { recognise: 0, text: 1, request: 2, voice: 3, unchanged: 3, unavailable: 3, speak: 4 };

function markSteps(beats, index) {
  const used = new Set(beats.map((beat) => STEP[beat.what ?? beat.kind]));
  const passed = new Set(beats.slice(0, index).map((beat) => STEP[beat.what ?? beat.kind]));
  const active = index < beats.length ? STEP[beats[index].what ?? beats[index].kind] : -1;
  [...$("steps").children].forEach((item, i) => {
    item.className = i === active ? "active" : passed.has(i) ? "done" : beats.length > 0 && !used.has(i) ? "skipped" : "";
    if (i === active) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  });
}

function say(title, text) {
  $("now-title").textContent = title;
  $("now-text").textContent = text;
}

function explain(beat) {
  if (beat.kind === "recognise") {
    return [
      `${nameOf(beat.from)} speaks, and the phone writes it down`,
      beat.packets > 1
        ? `The recording stays on the phone. This text is too long for one packet, so it goes out as ${beat.packets}.`
        : "The recording stays on the phone. Only the text will be sent.",
    ];
  }
  const from = nameOf(beat.from);
  if (beat.kind === "air") {
    const to = nameOf(beat.to);
    return {
      text: [
        `The words travel as ${beat.bytes} bytes of text`,
        "It is an ordinary Meshtastic message. Everyone on the channel can read it, with or without LoRa-Voice.",
      ],
      request: beat.refresh
        ? [`${from}'s radio checks if the voice is still current`, "It does this at most once a day, and only when there is a message. Twelve bytes are enough."]
        : [`${from}'s radio does not know this voice, so it asks`, `A request of 12 bytes goes to ${to} alone. ${beat.waits ? "The message waits for the answer, at most ten seconds." : "The message has been spoken already, so nothing waits for the answer."}`],
      voice: beat.lost
        ? [`${from}'s voice is sent, but gets lost`, `LoRa packets do get lost. ${to}'s radio will not wait forever.`]
        : [`${from}'s whole voice arrives in one packet`, `192 numbers describe how ${from} sounds. ${to}'s radio keeps them in memory and will not ask again for a day.`],
      unchanged: ["Nothing has changed", "Eight bytes say so. The voice is not sent a second time."],
      unavailable: [`${from} does not share their voice`, `${to}'s radio respects that: it deletes the voice if it had one, and does not ask again for an hour.`],
    }[beat.what];
  }
  const to = nameOf(beat.node);
  const neutral = `${to} hears a neutral voice`;
  return {
    arrived: [`${to} hears ${from}'s voice`, `${to}'s own device makes this sound, from the text and the 208 bytes. No audio was ever on the air.`],
    known: [`${to} hears ${from}'s voice right away`, "The voice is already there, so the text was enough."],
    unavailable: [neutral, `The message still arrives. Without permission, no voice: that is also how LoRa-Voice starts out.`],
    quiet: [neutral, `${to}'s radio has asked recently and waits before it asks again. Let some time pass below.`],
    lost: [neutral, `After ten seconds the message is spoken anyway. The radio asks again with a message that comes at least five minutes later.`],
    slow: [neutral, "At this speed the messages and the voice together need more than ten seconds. The message does not wait for it, the next one will have it."],
    retry: [neutral, "Enough time has passed, so the radio asks for the voice again. This message does not wait."],
    unanswered: [neutral, "There was no answer within ten seconds, because the other radio replied only minutes ago."],
  }[beat.reason];
}

// --- The log ---

const PACKETS = {
  text: "Text",
  request: "Request for the voice",
  voice: "Voice",
  unchanged: "Reply: unchanged",
  unavailable: "Reply: not shared",
};

function log(beat) {
  $("log-empty").hidden = true;
  $("log").hidden = false;
  const detail = beat.what === "text" ? beat.text : beat.lost ? "lost on the way" : beat.what === "voice" ? "once, then kept in memory" : null;
  $("log").tBodies[0].append(
    h(
      "tr",
      {},
      h("td", {}, h("span", { className: "dot", voice: voiceOf(beat.from).color }), nameOf(beat.from)),
      h("td", {}, PACKETS[beat.what], detail && h("small", {}, detail)),
      h("td", { className: "n" }, String(beat.bytes)),
      h("td", { className: "n" }, duration(beat.seconds)),
    ),
  );
  state.totals.bytes += beat.bytes;
  state.totals.seconds += beat.seconds;
  state.totals.packets += 1;
  if (beat.what === "voice" && !beat.lost) state.totals.voices += 1;
  drawTotals();
}

function logGap(text) {
  if ($("log").hidden) return;
  $("log").tBodies[0].append(h("tr", { className: "gap" }, h("td", { colSpan: 4 }, text)));
}

function drawTotals() {
  const { bytes, seconds, packets } = state.totals;
  $("totals").replaceChildren(
    ...(packets
      ? [h("b", {}, String(packets)), packets === 1 ? " packet, " : " packets, ", h("b", {}, bytes.toLocaleString("en")), " bytes, ", h("b", {}, seconds.toFixed(1)), " seconds on air"]
      : []),
  );
}

function reset() {
  mesh = newMesh();
  state.totals = { bytes: 0, seconds: 0, packets: 0, voices: 0 };
  $("log").tBodies[0].replaceChildren();
  $("log").hidden = true;
  $("log-empty").hidden = false;
  drawTotals();
  drawPeople();
  markSteps([], 0);
  say("Two people, two radios, no internet", "Neither radio has heard the other yet, so both voice slots are empty. Send something to fill them.");
}

// --- Sending ---

/** `line` is the number of a prepared sentence, or a text. */
async function transmit(from, line, signal) {
  if (signal.aborted) throw new Stopped();
  const prepared = typeof line === "number";
  const text = prepared ? data.lines[line] : line;
  const before = mesh.knowsVoice(other(from));
  // The state machine runs ahead of the picture, so the slot is drawn when the packet lands.
  const beats = mesh.send(from, text, prepared ? voiceOf(from).clips[line].seconds : 4);
  $("lose").checked = mesh.loseNextVoice;
  let logged = 0;
  try {
    for (const [index, beat] of beats.entries()) {
      markSteps(beats, index);
      say(...explain(beat));
      if (beat.kind === "recognise") {
        $(`person-${from}`).classList.add("talking");
        bubble(from, `${nameOf(from)} says`, "");
        const words = $(`bubble-${from}`).querySelector("p");
        await sleep(Math.min(3.2, 1 + text.length / 35), signal, (share) => {
          words.textContent = text.slice(0, Math.ceil(share * 1.15 * text.length));
        });
        $(`person-${from}`).classList.remove("talking");
        await sleep(0.9, signal);
        $(`bubble-${from}`).hidden = true;
      } else if (beat.kind === "air") {
        await fly(beat, signal);
        log(beat);
        logged = index + 1;
        if (beat.what === "voice" && !beat.lost) drawRadios(beat.to);
        if (beat.what === "unavailable" && before) drawRadios();
        await sleep(beat.what === "voice" ? 1.6 : 0.8, signal);
      } else {
        await speak(beat, prepared ? line : null, signal);
      }
    }
  } catch (error) {
    // Everything was sent in the simulation, so the log must not stop half way.
    if (error instanceof Stopped) beats.slice(logged).filter((beat) => beat.kind === "air").forEach(log);
    throw error;
  } finally {
    drawRadios();
  }
  markSteps(beats, beats.length);
}

async function speak(beat, line, signal) {
  const voice = beat.voice === "own" ? voiceOf(beat.from) : data.neutral;
  const clip = line === null ? null : voice.clips[line];
  const wave = waveform(clip ? clip.peaks : Array.from({ length: 56 }, (_, i) => 35 + 30 * Math.sin(i * 1.7) + 25 * Math.sin(i * 0.6)));
  const whose = beat.voice === "own" ? `in ${nameOf(beat.from)}'s voice` : "in a neutral voice";
  bubble(beat.node, clip ? `${nameOf(beat.node)}'s radio, ${whose}` : `Would be spoken ${whose}`, beat.text, { color: voice.color, wave });
  const options = { isMuted: () => state.muted, signal, tick: wave.progress };
  await (clip ? playClip(clip, options) : readAloud(beat.text, options));
  await sleep(0.7, signal);
  $(`bubble-${beat.node}`).hidden = true;
}

async function playStory(signal) {
  if (signal.aborted) return;
  $("play").textContent = "Stop";
  try {
    reset();
    for (const [from, line] of [["a", 0], ["b", 1], ["a", 2]]) {
      await transmit(from, line, signal);
      await sleep(0.5, signal);
    }
    const { bytes, seconds, voices } = state.totals;
    const cost = `All of it was ${bytes} bytes and ${seconds.toFixed(1)} seconds on air.`;
    if (voices === 2) {
      say(
        "Three messages and two voices, without sending any sound",
        `${cost} From now on only text is needed. Send your own message below, or stop sharing a voice and see what changes.`,
      );
    } else {
      say(
        `Three messages and ${voices === 1 ? "one voice" : "no voice"}, without sending any sound`,
        `${cost} Who does not share their voice is heard in a neutral one. Let both share and play it again to hear the difference.`,
      );
    }
  } finally {
    $("play").textContent = "Play the exchange";
  }
}

// --- Controls ---

/** Arrow keys move between the radio buttons of a group, as people expect. */
function radioGroup(element, options, selected, choose) {
  const hadFocus = element.contains(document.activeElement);
  element.replaceChildren(
    ...options.map(({ value, color, content, className = "" }) =>
      h("button", { type: "button", role: "radio", className, voice: color, tabIndex: value === selected ? 0 : -1, "aria-checked": String(value === selected), onclick: () => choose(value) }, ...content),
    ),
  );
  element.onkeydown = (event) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const index = options.findIndex(({ value }) => value === selected);
    choose(options[(index + step + options.length) % options.length].value);
  };
  if (hadFocus) element.querySelector("[tabindex='0']").focus();
}

function drawControls() {
  radioGroup(
    $("speaker"),
    ["a", "b"].map((side) => ({ value: side, color: voiceOf(side).color, content: [h("span", { className: "dot" }), nameOf(side)] })),
    state.speaker,
    (side) => {
      state.speaker = side;
      drawControls();
    },
  );
  $("people").replaceChildren(
    ...["a", "b"].map((side) => {
      const { voice, sharing } = state.people[side];
      const select = h(
        "select",
        { id: `voice-${side}`, onchange: () => changeVoice(side, select.value) },
        ...data.voices.map((v) => h("option", { value: v.key, selected: v === voice, disabled: v === voiceOf(other(side)) }, `${v.name}, ${v.style}`)),
      );
      const toggle = h("input", { type: "checkbox", id: `share-${side}`, checked: sharing, onchange: () => changeSharing(side, toggle.checked) });
      return h(
        "div",
        {},
        h("label", { className: "label", htmlFor: select.id }, side === "a" ? "Person on the left" : "Person on the right"),
        select,
        h("label", { className: "switch" }, toggle, h("span", {}, "Shares voice")),
      );
    }),
  );
}

function changeVoice(side, key) {
  run(async () => {
    state.people[side].voice = voiceByKey[key];
    reset();
    drawControls();
    say(`${nameOf(side)} is on the mesh now`, "Someone new means that both radios start without any voice but their own.");
    $(`voice-${side}`).focus();
  });
}

function changeSharing(side, sharing) {
  run(async () => {
    state.people[side].sharing = sharing;
    mesh.share(side, sharing);
    const name = nameOf(side);
    const listener = nameOf(other(side));
    const known = mesh.knowsVoice(other(side));
    if (sharing) say(`${name} shares their voice`, "Nothing is sent yet. Others get it when they ask, and they only ask when they hear a message.");
    else if (known) say(`${name} stops sharing`, `${listener}'s radio still has the voice until it next checks, a day after it got it. Let one day pass, then let ${name} speak twice.`);
    else say(`${name} does not share their voice`, "Messages still arrive. They are spoken in a neutral voice.");
  });
}

$("play").onclick = () => {
  if ($("play").textContent === "Stop") running?.abort();
  else run(playStory);
};
$("sound").onclick = () => {
  state.muted = !state.muted;
  $("sound").classList.toggle("off", state.muted);
  $("sound").lastElementChild.textContent = state.muted ? "Sound is off" : "Sound is on";
};

const sendFromBelow = (line) => {
  $("scene").scrollIntoView({ block: "start", behavior: reducedMotion.matches ? "auto" : "smooth" });
  return run((signal) => transmit(state.speaker, line, signal));
};
$("lines").replaceChildren(
  ...data.lines.map((line, i) => h("button", { type: "button", onclick: () => sendFromBelow(i) }, line, h("small", {}, `${byteLength(line)} bytes`))),
);
$("own").onsubmit = (event) => {
  event.preventDefault();
  // Typing can leave half an emoji behind, which is not valid text.
  const text = $("own-text").value.toWellFormed().trim();
  if (text) sendFromBelow(text);
  else $("own-text").focus();
};
$("preset").replaceChildren(
  ...Object.keys(PRESETS).map((name) => h("option", { value: name, selected: name === "Long Fast" }, name === "Long Fast" ? "Long Fast (Meshtastic default)" : name)),
);
$("preset").onchange = () => {
  mesh.preset = $("preset").value;
  drawCost();
};
$("lose").onchange = () => (mesh.loseNextVoice = $("lose").checked);
for (const button of document.querySelectorAll("[data-wait]")) {
  button.onclick = () =>
    run(async () => {
      mesh.wait(Number(button.dataset.wait));
      drawRadios();
      markSteps([], 0);
      logGap(`${button.textContent} later`);
      say(`${button.textContent} later`, "Nothing was sent in the meantime. LoRa-Voice never transmits on a timer.");
    });
}
$("reset").onclick = () => run(async () => reset());

// --- The laboratory ---

function player(clip, title, color, big = false) {
  const wave = waveform(clip.peaks);
  const knob = h("span", { className: "knob" }, icons.play());
  const button = h("button", { type: "button", className: `player ${big ? "big" : ""}`, voice: color }, knob, h("span", {}, title), wave);
  let playing = false;
  button.onclick = () => {
    if (playing) return running?.abort();
    return run(async (signal) => {
      playing = true;
      knob.replaceChildren(icons.stop());
      try {
        await playClip(clip, { isMuted: () => false, signal, tick: wave.progress });
      } finally {
        playing = false;
        wave.progress(0);
        knob.replaceChildren(icons.play());
      }
    });
  };
  return button;
}

function drawLab() {
  const voice = state.lab;
  $("lab").style.setProperty("--voice", voice.color);
  radioGroup(
    $("voices"),
    data.voices.map((v) => ({ value: v.key, color: v.color, className: "choice", content: [voicePrint(v.values, v.color), h("span", {}, v.name), h("small", {}, v.style)] })),
    voice.key,
    (key) => {
      state.lab = voiceByKey[key];
      state.damaged = null;
      run(async () => drawLab());
    },
  );
  $("recording").replaceChildren(player(voice.recording, `${voice.name}'s recording`, voice.color, true));
  $("recording-note").textContent = `The first seconds of a recording of ${Math.round(voice.recording_seconds)} seconds. It never leaves the phone.`;
  $("big-print").replaceChildren(voicePrint(voice.values, voice.color));
  $("spoken").replaceChildren(
    player(voice.clips[0], data.lines[0], voice.color),
    player(voice.clips[2], data.lines[2], voice.color),
    player(data.neutral.clips[2], "The same without the packet: the neutral voice", NEUTRAL),
  );
  drawPacket();
}

function fieldOf(index) {
  if (index < 4) return "head";
  if (index < 8) return "model";
  if (index < 12) return "scale";
  return index < 204 ? "value" : "sum";
}

function drawPacket() {
  const bytes = state.damaged ?? state.lab.packet;
  $("hex").replaceChildren(
    ...Array.from(bytes, (byte, i) => {
      const cell = h("i", { className: `f-${fieldOf(i)} ${byte !== state.lab.packet[i] ? "hit" : ""}`, onclick: () => damage(i) }, byte.toString(16).padStart(2, "0"));
      cell.style.setProperty("--s", `${15 + (Math.abs((byte << 24) >> 24) / 127) * 55}%`);
      return cell;
    }),
  );
  const parsed = parsePacket(bytes);
  $("verdict").className = parsed ? "" : "bad";
  $("verdict").textContent = parsed
    ? `Accepted: ${bytes.length} bytes, the checksum matches`
    : "Refused: a radio ignores this packet and uses the neutral voice";
  $("repair").disabled = !state.damaged;
}

function damage(index) {
  state.damaged ??= state.lab.packet.slice();
  state.damaged[index] ^= 1 << Math.floor(Math.random() * 8);
  drawPacket();
}
$("damage").onclick = () => damage(Math.floor(Math.random() * state.lab.packet.length));
$("repair").onclick = () => {
  state.damaged = null;
  drawPacket();
  $("damage").focus();
};

// --- Cost ---

function drawCost() {
  const preset = PRESETS[$("preset").value];
  const line = data.lines[0];
  const audio = audioAirtime(voiceByKey.cillian.clips[0].seconds, preset).seconds;
  const text = airtime(byteLength(line), preset);
  const voice = airtime(208, preset, { control: true });
  const widest = audio * 10;
  const bar = (label, total, scale, parts) =>
    h(
      "div",
      { className: "bar" },
      h("span", {}, label),
      h(
        "div",
        { className: "track" },
        ...parts.map(([seconds, color]) => {
          const part = h("i");
          part.style.cssText = `width:${(seconds / scale) * 80}%;--c:${color}`;
          return part;
        }),
        h("span", {}, duration(total)),
      ),
    );
  const group = (title, count, scale) =>
    h(
      "div",
      {},
      h("h3", {}, title),
      bar("As audio", audio * count, scale, [[audio * count, "var(--neutral)"]]),
      bar("As text and voice", text * count + voice, scale, [[voice, COLORS.cillian], [text * count, "var(--accent)"]]),
    );
  $("cost-preset").textContent = $("preset").value;
  $("cost-line").textContent = line;
  $("bars").replaceChildren(group("The first sentence, including the voice", 1, audio), group("Ten sentences", 10, widest));
}

drawPeople();
drawControls();
drawLab();
drawCost();
// Some browsers load their list of voices only after it was asked for.
globalThis.speechSynthesis?.getVoices();
