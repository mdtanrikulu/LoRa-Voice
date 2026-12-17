# LoRa-Voice demo

**[Open the demo](https://mdtanrikulu.github.io/LoRa-Voice/)** · **[Open the specification](https://mdtanrikulu.github.io/LoRa-Voice/spec/)**

A web page in which two simulated radios exchange text and voices, and you hear what comes
out. It is meant for people who want to understand LoRa-Voice without owning a radio.

You can

- play a short guided exchange between two people,
- send prepared sentences or your own text in either direction,
- turn voice sharing off, lose a packet, change the radio setting or let a day pass,
- hear six voices as recorded and as spoken by the other radio, and take their 112-byte
  packets apart.

## The specification

[`spec/`](spec/) shows the [protocol specification](../core/protocol.md) with figures to try out:

- a packet inspector, which also checks packets of your own program and names the reason if
  receivers would ignore them,
- the time on air for any size and number of relays,
- the requests a radio sends in ten days, calculated with the real state machine,
- the text splitter.

`spec/index.html` is created. After changing `core/protocol.md` or
`tools/spec-template.html`, run this in `demo/`, otherwise a test fails:

```bash
node tools/build_spec.js
```

## Run it

```bash
cd demo
python3 -m http.server 8000
```

Then open <http://localhost:8000>. Opening `index.html` as a file does not work, because
browsers do not load modules that way. There is nothing to install, and the pages
make no connections to other servers.

## What is real and what is not

| Real | Simulated |
|---|---|
| Speech: made beforehand by [`native/`](../native/README.md) from the packets shown | The radios, their range and the clock |
| Packets, splitting of text and the rules of the profile exchange | Speech recognition: the text is known in advance |
| Time on air, calculated for each packet | Interference, relays and other traffic |

The speech model has more than a gigabyte, too much for a web page. Text you type yourself is
therefore read by a voice of your own device, if the browser has one that works offline.

The demo does not replace the [field test](../docs/field-test.md). It says nothing about
range, firmware, Bluetooth, microphones or the speed of a phone.

## Files

| File | Contents |
|---|---|
| `js/protocol.js` | the [protocol](../core/protocol.md): packets, splitting, profile exchange |
| `js/airtime.js` | time on air |
| `js/mesh.js` | two radios and a clock; turns a message into a list of events |
| `js/inspect.js` | takes packets apart and explains why one is ignored |
| `js/timeline.js` | when a radio asks for a voice again |
| `spec/` | the specification; its text comes from `tools/build_spec.js` |
| `js/app.js`, `js/draw.js`, `js/sound.js` | the page |
| `voices.json`, `audio/` | voices and speech, created by `tools/render_voices.py` |

## Tests

With Node.js 22 or newer:

```bash
cd demo
node --test
```

This runs all of `core/test-vectors.json` and `core/session-scenarios.json` against
`js/protocol.js`, and checks the simulated exchange, the playback of clips, and that the
specification page has the current text.

## Change the voices or sentences

Edit `VOICES` or `LINES` in [`tools/render_voices.py`](tools/render_voices.py) and run it as
described there. It needs the speech models, the native library and ffmpeg. Use only voices
whose owners allow publication. For a new voice, add a colour in `js/app.js` and a look in
`js/draw.js`.

## Publish it

The directory is a complete static site that any web server can deliver. For GitHub Pages,
from the root of the repository:

```bash
git subtree push --prefix demo origin gh-pages
```

The first time, choose the branch `gh-pages` and the folder `/` under *Settings → Pages*. The
site does not follow the repository by itself: repeat the command to update it.

The site's own domain is in the file `CNAME` here. Change it there and not in the settings
of GitHub, which would write the file to `gh-pages` alone, so that the next push is rejected.

## Licence

GPL-3.0-or-later, like the rest of the project. The text of the specification is under
Apache-2.0. The sample voices are part of
[ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) ([MIT](audio/LICENSE)), the fonts are
Overpass and Overpass Mono ([SIL OFL 1.1](fonts/OFL.txt)).
