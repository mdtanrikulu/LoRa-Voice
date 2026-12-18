# iPhone trial

A small app that answers one question before an iPhone app is written: can the parts
that such an app needs be built on Linux, without a Mac, with
[xtool](https://github.com/xtool-org/xtool) or [xtoolbox](https://xtoolbox.dev/)?

It is not the app, and it has no part of the protocol. **Nobody has built it for an
iPhone yet.** What was checked on Linux is listed [below](#checked-on-linux).

## What it checks

| Check | What it tries | What it stands for |
|---|---|---|
| 1. C++ | a C++17 target with threads, NEON and Accelerate, called from Swift through a C header | the speech engine in [`native/`](../../native) |
| 2. Moonshine | a Swift package that comes as a compiled library, version 0.1.6. It is asked to load a model that does not exist, and its refusal shows that it was linked and runs | speech recognition |
| 3. Bluetooth | looks for Meshtastic radios, connects to the one you choose and reads one value, which is when iOS asks for the PIN. It writes nothing to the radio | the radio, and the entries in `Info.plist` that iOS wants for it |

Check 1 also says whether the processor has the instructions that the speech engine
needs. Checks 1 and 2 run when the app starts. Check 3 starts with *Look for radios*.

## Build and run

You need:

- A Linux computer. The simulator of xtoolbox runs on Intel and AMD processors only.
- `Xcode.xip` from Apple, which you download with your own Apple account. The tools
  take the iPhone SDK out of it.
- For check 3 an iPhone with iOS 16 or newer on USB, with *Developer Mode* switched on
  under *Privacy & Security* in its settings, and a Meshtastic radio that is connected
  to no other phone or app at the moment.

The commands below are from the documentation of the tools as it was on 18 December
2026. They were not run for this trial.

With xtoolbox:

```bash
# Their installer. It is a script from their site: read it first if you like.
curl -fsSL https://xtoolbox.dev/install.sh | XTOOLBOX_CHANNEL=nightly sh
xtoolbox install xdev
xtoolbox setup                 # not as root
xtoolbox apple login
xtoolbox apple download latest --kind xip    # or: xtoolbox apple import <path to Xcode.xip>
xtoolbox doctor

cd ios/trial
xdev run:ios --simulator       # in its simulator
xdev run:ios                   # on the iPhone on USB
```

With xtool alone, which has no simulator on Linux:

```bash
xtool setup                    # asks for your Apple account and the path of Xcode.xip
cd ios/trial
xtool dev                      # builds, installs on the iPhone on USB and starts
xtool dev build                # builds only, into xtool/LoRaVoiceTrial.app
```

The first build downloads Moonshine, about 73 MB.

If signing says that the identifier is taken, change `bundleID` in
[`xtool.yml`](xtool.yml).

## What a result means

| What happens | What it tells |
|---|---|
| The build stops at `moonshine-swift` or `Moonshine` | The tools cannot use a compiled package. Recognition would have to come into the app another way. |
| The build stops at `TrialEngine` | C++ does not build with the tools as it is. The speech engine would have to be compiled apart and added as a library. |
| The build stops in a file of `Sources/LoRaVoiceTrial` | Most likely a mistake of the trial itself: see [Checked on Linux](#checked-on-linux). |
| The app is built but does not start | Packing or signing fails. |
| Checks 1 and 2 say PASSED | C++ and a compiled package work, in the simulator or on the iPhone. |
| Check 3 says NOT POSSIBLE HERE in a simulator | Expected: a simulator has no Bluetooth. |
| Check 3 says PASSED on an iPhone | Bluetooth, the permission and the PIN work. |

## What to send back

If the build fails, its output. If the app runs, the text under *Report*: the button
below it copies it.

## Checked on Linux

On Debian 12 on ARM, with Swift 6.4.4:

- The C++ part compiles with GCC 12 and with the Clang of Swift, and gives the right
  numbers.
- The Swift code of check 1 builds with the C++ part and runs.
- The package description is valid, Moonshine 0.1.6 resolves, and its archive holds
  libraries for the iPhone and for simulators on ARM and on Intel.
- The other Swift files, which are the screen, Bluetooth and the call of Moonshine,
  were checked for syntax only. Linux has none of Apple's libraries, so a mistake in
  the use of one shows only when the trial is built for iOS.

Nothing was built for iOS, and nothing ran on an iPhone or in a simulator.

## Not answered by this trial

- Whether the real speech engine builds for iOS, and how fast it is there.
- What the app may do in the background. iOS has nothing like the permanent service
  of Android.
- Whether the App Store takes an app under the GPL that is built this way.
