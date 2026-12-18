// Plays one thing at a time.

export class Stopped extends Error {}

/** Seconds to wait for a clip before going on without sound. */
const MAX_LOADING = 5;

/** Resolves after `seconds` and calls `tick` with the share that has passed. */
export function sleep(seconds, signal, tick = () => {}) {
  return new Promise((resolve, reject) => {
    const start = performance.now();
    // A timer, not only animation frames: those stop in a background tab.
    const timer = setInterval(() => {
      if (signal.aborted) {
        clearInterval(timer);
        reject(new Stopped());
        return;
      }
      const share = Math.min(1, (performance.now() - start) / 1000 / seconds);
      tick(share);
      if (share === 1) {
        clearInterval(timer);
        resolve();
      }
    }, 16);
  });
}

/**
 * Whether the audio plays. A download that has stalled would keep play() waiting for ever, and
 * every button of the page with it.
 */
async function startPlaying(audio, signal) {
  let state = "waiting";
  audio.play().then(
    () => (state = "playing"),
    () => (state = "refused"),
  );
  try {
    for (let waited = 0; state === "waiting" && waited < MAX_LOADING; waited += 0.05) await sleep(0.05, signal);
    return state === "playing";
  } finally {
    if (state !== "playing") audio.pause();
  }
}

/** Plays a clip to its end. Without sound, or if the browser refuses, it only takes the time. */
export async function playClip(clip, { isMuted, signal, tick }) {
  if (signal.aborted) throw new Stopped();
  const silently = () => sleep(Math.min(clip.seconds, 3), signal, tick);
  if (isMuted()) return silently();
  const audio = new Audio(clip.file);
  if (!(await startPlaying(audio, signal))) return silently();
  return new Promise((resolve, reject) => {
    const finish = (done, value) => {
      clearInterval(timer);
      audio.pause();
      done(value);
    };
    const timer = setInterval(() => {
      if (signal.aborted) return finish(reject, new Stopped());
      audio.muted = isMuted();
      tick(audio.currentTime / clip.seconds);
      if (audio.ended || audio.error) {
        tick(1);
        finish(resolve);
      }
    }, 30);
  });
}

/** Reads a text with a voice that is installed on this device, if there is one. */
export async function readAloud(text, { isMuted, signal, tick }) {
  const seconds = Math.min(12, 1.5 + text.length / 15);
  const voice = isMuted() ? null : localVoice();
  if (!voice) return sleep(Math.min(seconds, 3), signal, tick);
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.voice = voice;
  utterance.lang = voice.lang;
  let ended = false;
  utterance.onend = utterance.onerror = () => (ended = true);
  speechSynthesis.cancel();
  speechSynthesis.speak(utterance);
  try {
    for (let waited = 0; !ended && waited < 60; waited += 0.1) {
      await sleep(0.1, signal);
      if (isMuted()) break;
      tick(Math.min(0.97, waited / seconds));
    }
    tick(1);
  } finally {
    speechSynthesis.cancel();
  }
}

/** Voices that are not local would send the text to a server. */
function localVoice() {
  const voices = globalThis.speechSynthesis?.getVoices().filter((voice) => voice.localService) ?? [];
  const language = navigator.language.slice(0, 2);
  return voices.find((voice) => voice.lang.startsWith(language)) ?? voices[0] ?? null;
}
