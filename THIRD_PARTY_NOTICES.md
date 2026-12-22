# Third-party software and models

Except for the parts named below the table, LoRa-Voice does not contain the following works. They are downloaded when you build
or install it, and remain under their own licences. Anyone distributing binaries has
to include the corresponding licence texts.

| Work | Used for | Licence |
|---|---|---|
| [ZONOS3-Mini runtime](https://github.com/Zyphra/ZONOS3-Mini) | speech synthesis engine | MIT; see its `NOTICE` for components |
| [ZONOS3-Mini weights](https://huggingface.co/Zyphra/ZONOS3-Mini) | voice model | Apache-2.0 |
| [ggml](https://github.com/ggml-org/ggml) | inference, part of the engine | MIT |
| [zyphra-textnorm](https://github.com/Zyphra/zyphra-textnorm) | spelling out numbers, Python | MIT, with parts under Apache-2.0 and Unicode-3.0 |
| [Moonshine](https://github.com/moonshine-ai/moonshine) | speech recognition | MIT, including all streaming models; some older models for languages other than English are non-commercial |
| [Meshtastic Python](https://github.com/meshtastic/python) | radio access, Python | GPL-3.0-only, so the Python program as a whole can only be distributed under version 3 |
| [Meshtastic SDK](https://github.com/meshtastic/meshtastic-sdk) | radio access, Android | GPL-3.0-or-later |

Two of the voice model's files are changed versions of Zyphra's weights, made with
[`native/tools/shrink_model.cpp`](native/tools/shrink_model.cpp) and published in this
project's releases, also under Apache-2.0. `core/models.json` names the originals.

`core/models.json` contains one small piece of a third-party work: the neutral voice,
an embedding of the voice *AmericanFemale* from ZONOS3-Mini, in this project's packet
format. Unlike the weights it is under the MIT licence, whose text is in
[`core/LICENSE-neutral-voice`](core/LICENSE-neutral-voice).

`ios/core/` talks to Meshtastic radios with code of its own. The layout of the messages
that it reads and writes follows
[Meshtastic's definitions](https://github.com/meshtastic/protobufs) (GPL-3.0), and the
sample messages in its tests were encoded with Meshtastic Python. No file of either is
in this repository.

`demo/` contains

- excerpts of six sample voices from ZONOS3-Mini, their embeddings, and speech made with
  them, under the [MIT licence](demo/audio/LICENSE);
- the fonts [Overpass and Overpass Mono](https://github.com/RedHatOfficial/Overpass), under
  the [SIL Open Font License 1.1](demo/fonts/OFL.txt).

`android/app/src/main/res/font/` contains the same two fonts as variable fonts, from
[Google Fonts](https://github.com/google/fonts/tree/main/ofl), under the same
[licence](android/app/src/main/assets/licenses/Overpass-OFL.txt).

"Meshtastic" is a registered trademark of Meshtastic LLC. This project is not
affiliated with or endorsed by Meshtastic, Zyphra or Moonshine AI.
