# Contributing

Bug reports, documentation fixes, new platforms and test reports from real radios
are all welcome. For anything large, please open an issue first.

By taking part you agree to the [code of conduct](CODE_OF_CONDUCT.md).

## Layout

| Directory | Language | Guide |
|---|---|---|
| `core/` | specification, JSON | [core/README.md](core/README.md) |
| `native/` | C++ with a C interface | [native/README.md](native/README.md) |
| `python/` | Python | [python/README.md](python/README.md) |
| `android/` | Kotlin | [android/README.md](android/README.md) |
| `demo/` | JavaScript | [demo/README.md](demo/README.md) |
| `docs/` | | [architecture](docs/architecture.md), [decisions](docs/decisions/README.md), [field test](docs/field-test.md) |

Each guide explains how to build and test its part.

## Rules

1. **The specification leads.** Behaviour visible on the radio is decided in
   `core/protocol.md`. Change the specification, the vectors and every
   implementation in one pull request.
2. **Airtime is shared.** Say how many packets a change adds and when they are
   sent. Nothing may transmit on a timer.
3. **Voices are biometric data.** Never commit recordings or voice profiles of real
   people, and never log profiles or message texts. Sharing stays off by default. The only
   recordings here are the published sample voices in `demo/`.
4. **Offline at run time.** Only the explicit model download may use the internet.
5. **Text from the radio is untrusted.**
6. **Document what you did.** Update the README of the part you changed and
   `CHANGELOG.md`. Record decisions that are hard to reverse in `docs/decisions`.

## Pull requests

- Keep one subject per pull request, and add tests.
- Run the checks of the part you changed. For the specification:

  ```bash
  python3 core/tools/generate.py --check
  ```

  After a change to `core/protocol.md`, also update its web page with
  `node demo/tools/build_spec.js`.

- Write commit subjects in the imperative mood: "Reject profiles with a zero scale".

## Adding a platform

A new implementation only needs `core/`. Put it in its own top-level directory with
a README, run both JSON test files in its test suite, and add a job to
`.github/workflows/ci.yml`. If the specification left you guessing anywhere, that is
a bug in the specification: please report it.

## Releases

Versions follow [Semantic Versioning](https://semver.org). The major version equals
the protocol version. To release: move the *Unreleased* entries of `CHANGELOG.md`
under the new version, set it in `python/pyproject.toml` and
`android/app/build.gradle.kts`, complete the [field test](docs/field-test.md), and tag
the commit `vX.Y.Z`.

## Licence

Contributions are accepted under the licence of the directory they touch:
Apache-2.0 for `core/`, GPL-3.0-or-later for everything else.
