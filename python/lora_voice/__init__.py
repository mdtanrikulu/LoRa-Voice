"""Voice messages over LoRa mesh networks, offline, in the sender's own voice.

The building blocks are importable on their own:

* :mod:`lora_voice.protocol`: packets, text splitting and the profile exchange
* :mod:`lora_voice.speech`: synthesis, recognition, playback
* :mod:`lora_voice.radio`: the connection to a Meshtastic device
* :mod:`lora_voice.app`: all of it together, which is what the command runs
"""

from importlib.metadata import version as _version

__version__ = _version("lora-voice")
