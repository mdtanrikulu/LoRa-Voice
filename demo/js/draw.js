// Pictures: the people, the print of a voice, and waveforms.

const SVG = "http://www.w3.org/2000/svg";

/** Creates an HTML element. Strings become text, never markup. */
export function h(tag, props = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name === "voice") element.style.setProperty("--voice", value);
    else if (name in element) element[name] = value;
    else element.setAttribute(name, value);
  }
  element.append(...children.filter((child) => child !== null));
  return element;
}

/** Creates an SVG from markup. Only for the fixed drawings in this file. */
function svg(viewBox, markup, className = "") {
  const element = document.createElementNS(SVG, "svg");
  element.setAttribute("viewBox", viewBox);
  element.setAttribute("aria-hidden", "true");
  element.setAttribute("class", className);
  element.innerHTML = markup;
  return element;
}

export const icons = {
  play: () => svg("0 0 20 20", '<path d="M5 2.5v15l13-7.5z" fill="currentColor"/>'),
  stop: () => svg("0 0 20 20", '<path d="M4 4h12v12H4z" fill="currentColor"/>'),
  text: () =>
    svg("0 0 20 20", '<path d="M3 5h14M3 10h14M3 15h8" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"/>'),
};

/** How far the two values in a byte of a profile are from zero, from 0 to 1. Colours the bytes of a packet. */
export const strength = (byte) => (Math.abs((byte >> 4) - 7.5) + Math.abs((byte & 15) - 7.5)) / 15;

/** The 192 values of a profile as rays around a circle. */
export function voicePrint(values, color) {
  const base = 58;
  let path = "";
  values.forEach((value, i) => {
    const angle = (i / values.length) * 2 * Math.PI - Math.PI / 2;
    const tip = base + (value / 7.5 - 1) * 40;
    const point = (r) => `${(100 + r * Math.cos(angle)).toFixed(1)} ${(100 + r * Math.sin(angle)).toFixed(1)}`;
    path += `M${point(base)}L${point(tip)}`;
  });
  const element = svg("0 0 200 200", `<path d="${path}" stroke-width="1.9"/>`, "print");
  element.style.setProperty("--voice", color);
  return element;
}

export function waveform(peaks) {
  const element = h("div", { className: "waveform" });
  for (const peak of peaks) {
    const bar = h("i");
    bar.style.height = `${Math.max(6, peak)}%`;
    element.append(bar);
  }
  element.progress = (share) =>
    [...element.children].forEach((bar, i) => bar.classList.toggle("on", i / peaks.length < share));
  return element;
}

const LOOKS = {
  imogen: {
    skin: "#f2c6a0",
    back: '<path d="M46 62c0-30 14-42 34-42s34 12 34 42v34H46z" fill="#7a3326"/>',
    front: '<path d="M53 60c2-22 14-30 28-30 16 0 25 9 27 30-14-2-24-8-30-17-5 9-14 15-25 17z" fill="#8e3e2d"/>',
  },
  cillian: {
    skin: "#f4cdb0",
    back: "",
    front:
      '<path d="M51 58c-3-25 11-37 30-37 20 0 32 13 28 37-4-11-9-16-15-18-12 3-25 3-35 0-4 4-7 10-8 18z" fill="#c4582a"/><path d="M54 74c1 23 13 31 26 31s25-8 26-31c-5 5-10 3-14 1-7-3-17-3-24 0-4 2-9 4-14-1z" fill="#c4582a"/>',
  },
  wyatt: {
    skin: "#c98d62",
    back: '<path d="M53 48h54v28H53z" fill="#33221a"/>',
    front:
      '<path d="M28 47c18 7 86 7 104 0 2 8-12 13-52 13S26 55 28 47z" fill="#8a5a2b"/><path d="M54 48c2-23 8-32 15-32 5 0 7 4 11 4s6-4 11-4c7 0 13 9 15 32-14 4-38 4-52 0z" fill="#a66f38"/><path d="M54 42c16 5 36 5 52 0l1 7c-16 4-38 4-54 0z" fill="#4e3015"/>',
  },
  morgana: {
    skin: "#e8bfa0",
    back: '<path d="M45 58h70l7 52H38z" fill="#2a2140"/>',
    front:
      '<path d="M22 54c24 9 92 9 116 0 2 9-18 14-58 14S20 63 22 54z" fill="#2a2140"/><path d="M50 54c10-14 18-42 40-58-4 12 0 16 4 24 5 11 10 22 16 34-18 6-42 6-60 0z" fill="#3b2f5c"/><path d="M53 46c18 6 36 6 54 0l4 9c-20 6-42 6-62 0z" fill="#ffcf33"/>',
  },
  thaddeus: {
    skin: "#8f5f43",
    back: "",
    front:
      '<path d="M52 56c-3-24 11-34 28-34s31 10 28 34c-3-9-6-13-12-15-11 2-21 2-32 0-6 2-9 6-12 15z" fill="#e6e6e1"/><path d="M62 79c4-7 12-7 18-3 6-4 14-4 18 3-6 4-13 4-18 1-5 3-12 3-18-1z" fill="#e6e6e1"/>',
  },
  sakura: {
    skin: "#f7d3b5",
    back: '<circle cx="46" cy="38" r="16" fill="#e0559f"/><circle cx="114" cy="38" r="16" fill="#e0559f"/><path d="M48 58c0-26 12-38 32-38s32 12 32 38v22H48z" fill="#d1468f"/>',
    front: '<path d="M52 62c0-24 10-34 28-34s28 10 28 34c-5-3-7-7-8-12-3 4-6 6-10 6-3 0-6-2-8-5-3 4-6 5-10 5-5 0-8-3-10-6-2 5-5 9-10 12z" fill="#ee6bb0"/>',
  },
};

/** A person with a radio in the hand, facing right. */
export function person(key, color) {
  const { skin, back, front } = LOOKS[key];
  return svg(
    "0 -8 170 216",
    `${back}
    <path d="M22 208c0-62 16-92 58-92s58 30 58 92z" fill="${color}"/>
    <path d="M80 116c42 0 58 30 58 92H98c8-34 4-68-18-92z" fill="#0b2b33" opacity=".18"/>
    <path d="M68 98h24v20c-5 8-19 8-24 0z" fill="${skin}"/><path d="M68 102c8 7 17 7 24 3v8c-9 5-18 3-24-3z" fill="#0b2b33" opacity=".2"/>
    <ellipse cx="80" cy="68" rx="27" ry="34" fill="${skin}"/>
    <path d="M71 64h.1M93 64h.1" stroke="#1b1b1b" stroke-width="6" stroke-linecap="round"/>
    <path class="mouth" d="M74 84c5 4 11 4 16 0" fill="none" stroke="#1b1b1b" stroke-width="3" stroke-linecap="round"/>
    <ellipse class="mouth-open" cx="82" cy="85" rx="7" ry="7" fill="#5b1a1a"/>
    ${front}
    <circle class="wave" cx="133" cy="82" r="26"/><circle class="wave" cx="133" cy="82" r="26"/>
    <path d="M133 120V82" stroke="#0b2b33" stroke-width="6" stroke-linecap="round"/>
    <rect x="114" y="116" width="32" height="54" rx="6" fill="#0b2b33"/><rect x="119" y="122" width="22" height="16" rx="2" fill="#cfe9e4"/>
    <circle class="lamp" cx="130" cy="147" r="4"/>
    <path d="M60 196c14 8 36 2 56-22l-8-20c-16 20-30 26-44 24z" fill="${color}"/><path d="M62 180c16 3 32-4 46-24l3 7c-14 20-32 28-48 25z" fill="#fff" opacity=".22"/>
    <path d="M108 150c9-6 22-5 26 1 3 5 2 18-5 22-8 4-17 2-21-5z" fill="${skin}"/>`,
  );
}
