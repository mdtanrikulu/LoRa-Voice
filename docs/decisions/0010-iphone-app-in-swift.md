# 10. Write the iPhone app in Swift

**Context.** The Android app is written in Kotlin. Its Meshtastic library is also
published for iOS, and Moonshine has a Swift package. Kotlin cannot make an iPhone
program on Linux, though: that takes a Mac. Swift can, with
[xtool](https://github.com/xtool-org/xtool) or the tools built on it, which are young.

**Options.** Share the Kotlin code with Kotlin Multiplatform, which keeps one code base
and needs a Mac for every build. Write the app in Swift, which is a second code base
and builds on Linux and with Xcode. Or move both apps to a framework for several
platforms, which means writing the Android app again.

**Decision.** Swift. What needs nothing of Apple lives in `ios/core` and is tested on
Linux: the protocol, held to the same test vectors and session scenarios as every
implementation, and the node, held to the tests of the Kotlin node. The node is a state
machine there, with events going in and effects coming out, because Swift has no way to
test code that waits in virtual time. What needs Apple's libraries, Bluetooth and the
screens, is `ios/app`, a project for Xcode.

**Consequences.** A change to the protocol or to the node has one more implementation to
update. We found no Meshtastic library for Swift: Meshtastic's own iPhone app has the
messages as a package and the rest inside the app. So the client for the radio is ours
to write and to keep up with the firmware, unlike decision 6 for Android. It reads and
writes the few fields it needs itself and is tested against bytes from Meshtastic's
library for Python, which keeps Meshtastic's generated code out of the app. The app
itself is built with Xcode on a Mac after all: a trial of the build tools for Linux was
written and dropped unbuilt once a Mac was at hand. The compiler on Linux does not know
which calls an iPhone lacks, so such mistakes show only in Xcode. The screens are
written a second time as well, in SwiftUI after the design of the Android app. Their
words and the numbers of their pictures are in `ios/core`, where tests hold them, so
that the two apps differ only where the phones do. Speech recognition is Moonshine's
Swift package, pinned to one version. It comes as a compiled framework that Xcode
downloads, where everything else in the app is built from source. Whether an app under
the GPL can be offered in the App Store is not settled by this.
