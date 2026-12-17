import assert from "node:assert/strict";
import test from "node:test";

import { playClip, Stopped } from "../js/sound.js";

function withAudio(play) {
  const audio = { play, pause: () => (audio.isPaused = true) };
  globalThis.Audio = function () {
    return audio;
  };
  return audio;
}

const clip = { file: "clip.mp3", seconds: 0.1 };

test("a clip that never loads can be stopped", async () => {
  const audio = withAudio(() => new Promise(() => {}));
  const controller = new AbortController();
  const playing = playClip(clip, { isMuted: () => false, signal: controller.signal, tick: () => {} });
  setTimeout(() => controller.abort(), 100);
  await assert.rejects(playing, Stopped);
  assert.ok(audio.isPaused);
});

test("without permission to play, the clip only takes its time", async () => {
  withAudio(() => Promise.reject(new Error("not allowed")));
  let progress = 0;
  await playClip(clip, { isMuted: () => false, signal: new AbortController().signal, tick: (share) => (progress = share) });
  assert.equal(progress, 1);
});
