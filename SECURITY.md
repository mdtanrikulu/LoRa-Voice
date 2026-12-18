# Security and privacy

## Reporting a problem

Please report vulnerabilities and privacy problems
[privately on GitHub](https://github.com/mdtanrikulu/LoRa-Voice/security/advisories/new),
not in a public issue. Include the version, what an attacker can do, and how to
reproduce it. Do not include real voice recordings or profiles.

The latest release and the `main` branch receive fixes.

## What LoRa-Voice protects

- A voice leaves a device only after its owner turned sharing on, only when a node
  asks for it, and only to that node.
- Recordings are not kept. Only the 208-byte profile of your own voice is stored.
- Other people's profiles are kept in memory and are gone after a restart.
- Recognition and synthesis run on the device. After the models are installed,
  nothing uses the internet.

## What it does not protect

**A familiar voice is not proof of who is speaking.** Node numbers can be forged on
a shared channel, and anyone who has a person's profile can make it say anything.
Verify important messages in another way.

**A shared voice cannot be taken back.** A node that received your profile can keep
it. Turning sharing off only stops well-behaved nodes.

**Text on a channel is readable by everyone who has its key.** The key of
Meshtastic's default channel is public. Use a private channel.

**Radio transmissions reveal that you are there**, whatever they contain.

**Speech recognition makes mistakes.** Do not rely on LoRa-Voice in an emergency.

The protocol's threat notes are in
[section 7 of the specification](core/protocol.md#7-privacy-and-security).

## Cloning voices

Only record people who have agreed to it. In many places cloning somebody's voice
without permission is illegal.
