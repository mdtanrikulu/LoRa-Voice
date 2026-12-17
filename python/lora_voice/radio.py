"""The radio: protocol.md, section 2, on top of the Meshtastic library."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable
from typing import Any, Final, Protocol, TypeAlias

from .config import RadioConfig
from .errors import RadioError
from .nodes import format_node
from .protocol import BROADCAST, CONTROL_PORT, MAX_CONTROL_BYTES, MAX_TEXT_BYTES, TEXT_PORT

logger = logging.getLogger(__name__)

_TCP_PORT: Final = 4403
_CONNECT_TIMEOUT: Final = 60
_MAX_BACKOFF: Final = 60.0
_CLOSE_TIMEOUT: Final = 2.0
_TEXT_INTERVAL: Final = 2.5
"""Seconds between two texts. Within 2 s of the last one, firmware refuses another."""
_MAX_EARLY_PACKETS: Final = 256

_TEXT_TOPIC: Final = "meshtastic.receive.text"
_CONTROL_TOPIC: Final = "meshtastic.receive.data.PRIVATE_APP"
_LOST_TOPIC: Final = "meshtastic.connection.lost"
_NODE_TOPIC: Final = "meshtastic.node.updated"
_NODE_INFO_TOPIC: Final = "meshtastic.receive.user"


_PacketListener: TypeAlias = Callable[[dict[str, Any], Any], None]


class RadioHandler(Protocol):
    """Receives events, on the radio's threads. Must return quickly."""

    def on_connected(self, local_node: int) -> None: ...

    def on_disconnected(self) -> None: ...

    def on_text(self, sender: int, to: int, text: str) -> None: ...

    def on_packet(self, sender: int, to: int, payload: bytes) -> None: ...


class Radio(Protocol):
    """A Meshtastic node that is attached to this computer."""

    def open(self, handler: RadioHandler) -> None: ...

    def send_text(self, text: str, to: int = BROADCAST) -> None:
        """Send one message. May block. Raises ``RadioError``."""
        ...

    def send_packet(self, payload: bytes, to: int) -> None:
        """Send a control packet to one node. May block. Raises ``RadioError``."""
        ...

    def node_name(self, node: int) -> str:
        """The name a node gave itself, unverified, or an empty string."""
        ...

    def close(self) -> None: ...


class MeshtasticRadio:
    """A device connected through a serial port, the network or Bluetooth.

    When the connection is lost, it is opened again in the background, with
    growing pauses between the attempts.
    """

    def __init__(
        self, config: RadioConfig, connect: Callable[[RadioConfig], Any] | None = None
    ) -> None:
        self._config = config
        self._connect = connect or open_interface
        self._handler: RadioHandler | None = None
        self._interface: Any = None
        # The library forgets a node's key when a NodeInfo without one arrives, and
        # anybody can send that. So nodes are only ever added here.
        self._nodes_with_key: set[int] = set()
        self._next_text_at = 0.0
        # Packets that arrive while a connection is being set up. The device hands over
        # what it kept for us before the library says that it is ready.
        self._early: list[tuple[_PacketListener, dict[str, Any], Any]] | None = None
        self._early_lock = threading.Lock()
        self._lost = threading.Event()
        self._closing = threading.Event()
        self._thread = threading.Thread(
            target=self._supervise, name="lora-voice-radio", daemon=True
        )

    def open(self, handler: RadioHandler) -> None:
        """Connect and start receiving. Raises ``RadioError`` if that fails."""
        from pubsub import pub

        self._handler = handler
        # Before connecting, because keys that arrive meanwhile must not be missed.
        for listener, topic in self._subscriptions():
            pub.subscribe(listener, topic)
        try:
            self._attach()
        except BaseException:
            self._unsubscribe()
            raise
        self._check_still_connected()
        self._thread.start()

    def send_text(self, text: str, to: int = BROADCAST) -> None:
        """Send one message, after a pause if there was another one just before.

        Not for use from several threads at the same time.
        """
        if self._closing.wait(max(0.0, self._next_text_at - time.monotonic())):
            raise RadioError("the radio is closed")
        try:
            self._send(text.encode(), to, TEXT_PORT, MAX_TEXT_BYTES)
        finally:
            self._next_text_at = time.monotonic() + _TEXT_INTERVAL

    def send_packet(self, payload: bytes, to: int) -> None:
        if to == BROADCAST:
            raise ValueError("control packets are never broadcast")
        self._send(payload, to, CONTROL_PORT, MAX_CONTROL_BYTES)

    def node_name(self, node: int) -> str:
        return str(self._user(node).get("longName", ""))

    def close(self) -> None:
        self._closing.set()
        self._lost.set()
        self._unsubscribe()
        if self._thread.is_alive():
            # An attempt to connect cannot be interrupted. If it succeeds after all,
            # _attach() closes the connection again.
            self._thread.join(_CLOSE_TIMEOUT)
        interface, self._interface = self._interface, None
        _close_interface(interface)

    def _subscriptions(self) -> tuple[tuple[Callable[..., None], str], ...]:
        return (
            (self._on_text, _TEXT_TOPIC),
            (self._on_control, _CONTROL_TOPIC),
            (self._on_lost, _LOST_TOPIC),
            (self._on_node, _NODE_TOPIC),
            (self._on_node_info, _NODE_INFO_TOPIC),
        )

    def _unsubscribe(self) -> None:
        from pubsub import pub

        for listener, topic in self._subscriptions():
            with contextlib.suppress(pub.TopicNameError):
                pub.unsubscribe(listener, topic)

    def _attach(self) -> None:
        """Connect, unless the radio is closed meanwhile."""
        with self._early_lock:
            self._early = []
        try:
            self._connect_and_tell()
        finally:
            with self._early_lock:
                self._early = None

    def _connect_and_tell(self) -> None:
        interface = self._connect(self._config)
        try:
            _check_channel(interface, self._config.channel)
            local_node = int(interface.myInfo.my_node_num)
            for number, node in list((getattr(interface, "nodesByNum", None) or {}).items()):
                self._remember_key(number, node.get("user"))
        except BaseException:
            _close_interface(interface)
            raise
        self._lost.clear()
        if self._closing.is_set():
            _close_interface(interface)
            return
        self._interface = interface
        assert self._handler is not None
        self._handler.on_connected(local_node)
        self._deliver_early_packets()

    def _deliver_early_packets(self) -> None:
        while True:
            with self._early_lock:
                packets, self._early = self._early, []
                if not packets:
                    # In the same step, or a packet could overtake one that waits.
                    self._early = None
                    return
            for listener, packet, interface in packets:
                listener(packet, interface)

    def _keep_for_later(
        self, listener: _PacketListener, packet: dict[str, Any], interface: Any
    ) -> bool:
        with self._early_lock:
            if self._early is None:
                return False
            if len(self._early) < _MAX_EARLY_PACKETS:
                self._early.append((listener, packet, interface))
            return True

    def _check_still_connected(self) -> None:
        # Catches a device that vanished before its events could be received.
        interface = self._interface
        if interface is not None and not interface.isConnected.is_set():
            self._lost.set()

    def _supervise(self) -> None:
        """Reopen the connection whenever it is lost."""
        assert self._handler is not None
        while not self._closing.is_set():
            self._lost.wait()
            if self._closing.is_set():
                return
            logger.warning("connection to the radio lost")
            interface, self._interface = self._interface, None
            self._handler.on_disconnected()
            _close_interface(interface)
            delay = 1.0
            while not self._closing.wait(delay):
                try:
                    self._attach()
                except Exception as error:
                    delay = min(2 * delay, _MAX_BACKOFF)
                    if isinstance(error, RadioError):
                        logger.info("%s; next attempt in %.0f s", error, delay)
                    else:
                        # Nothing may end this thread, or the radio stays lost.
                        logger.warning(
                            "unexpected error while connecting: %r; next attempt in %.0f s",
                            error,
                            delay,
                            exc_info=logger.isEnabledFor(logging.DEBUG),
                        )
                else:
                    self._check_still_connected()
                    break

    def _send(self, payload: bytes, to: int, port: int, limit: int) -> None:
        if not 0 < len(payload) <= limit:
            raise ValueError(f"a payload has 1 to {limit} bytes, got {len(payload)}")
        interface = self._interface
        if interface is None:
            raise RadioError("the radio is not connected")
        # The firmware encrypts direct messages with public keys on its own. It refuses
        # them if it lacks the key, and reports that later if at all. To the protocol
        # such a message is one that was lost.
        try:
            interface.sendData(
                payload,
                destinationId=to,
                portNum=port,
                wantAck=True,
                channelIndex=self._config.channel,
            )
        except Exception as error:
            raise RadioError(f"the radio did not accept the message: {error}") from error
        logger.debug("sent %d bytes to %s on port %d", len(payload), format_node(to), port)

    def _user(self, node: int) -> dict[str, Any]:
        nodes = getattr(self._interface, "nodesByNum", None) or {}
        user: dict[str, Any] = nodes.get(node, {}).get("user", {})
        return user

    def _remember_key(self, node: int, user: dict[str, Any] | None) -> None:
        if user and user.get("publicKey"):
            self._nodes_with_key.add(node)

    def _is_for_us(self, packet: dict[str, Any], interface: Any) -> bool:
        """Whether a packet came through our device on the configured channel.

        The device marks packets that were encrypted with public keys as channel 0,
        whatever channel is used. They always count.
        """
        return interface is self._interface and bool(
            packet.get("pkiEncrypted") or packet.get("channel", 0) == self._config.channel
        )

    def _on_text(self, packet: dict[str, Any], interface: Any) -> None:
        if not self._keep_for_later(self._handle_text, packet, interface):
            self._handle_text(packet, interface)

    def _on_control(self, packet: dict[str, Any], interface: Any) -> None:
        if not self._keep_for_later(self._handle_control, packet, interface):
            self._handle_control(packet, interface)

    def _handle_text(self, packet: dict[str, Any], interface: Any) -> None:
        if self._handler is None or not self._is_for_us(packet, interface):
            return
        if packet["decoded"].get("emoji"):
            return  # A reaction to an earlier message, not something somebody said.
        try:
            text = packet["decoded"]["payload"].decode("utf-8")
        except UnicodeDecodeError:
            logger.debug("ignored a text that is not UTF-8")
            return
        self._handler.on_text(packet["from"], packet["to"], text)

    def _handle_control(self, packet: dict[str, Any], interface: Any) -> None:
        if self._handler is None or not self._is_for_us(packet, interface):
            return
        sender = packet["from"]
        if packet.get("pkiEncrypted"):
            self._nodes_with_key.add(sender)
        elif sender in self._nodes_with_key:
            # Anybody on the channel could have sent this in the name of the node.
            logger.info("ignored an unauthenticated packet from %s", format_node(sender))
            return
        self._handler.on_packet(sender, packet["to"], packet["decoded"]["payload"])

    def _on_node(self, node: dict[str, Any], interface: Any) -> None:
        """The device told us about a node."""
        self._remember_key(node["num"], node.get("user"))

    def _on_node_info(self, packet: dict[str, Any], interface: Any) -> None:
        """A node introduced itself.

        This reads the packet and not the library's table, where a later packet may
        have replaced the entry already.
        """
        self._remember_key(packet["from"], packet["decoded"].get("user"))

    def _on_lost(self, interface: Any) -> None:
        if interface is self._interface:
            self._lost.set()


def open_interface(config: RadioConfig) -> Any:
    """Connect to the device and wait until it has sent its configuration."""
    try:
        if config.connection == "tcp":
            host, port = _parse_host(config.address)
            return _tcp_interface()(host, portNumber=port, timeout=_CONNECT_TIMEOUT)
        if config.connection == "ble":
            from meshtastic.ble_interface import BLEInterface

            return BLEInterface(config.address or None, timeout=_CONNECT_TIMEOUT)

        from meshtastic.serial_interface import SerialInterface

        return SerialInterface(config.address or _find_port(), timeout=_CONNECT_TIMEOUT)
    except RadioError:
        raise
    except PermissionError as error:
        raise RadioError(
            f"no permission to open {error.filename}",
            "On Linux, add yourself to the group that owns the port: "
            "sudo usermod -aG dialout $USER, then log in again.",
        ) from error
    except Exception as error:
        # The library and its transports have no common exception type.
        target = config.address or "the radio"
        raise RadioError(
            f"cannot connect to {target} ({config.connection}): {error or type(error).__name__}",
            "Check that the device is switched on and no other program is using it.",
        ) from error


def _tcp_interface() -> Any:
    from meshtastic.tcp_interface import TCPInterface

    class OneConnection(TCPInterface):  # type: ignore[misc]
        """Reports a broken connection, and leaves it to us to open a new one.

        The library would reconnect on its own. Until that succeeds it discards what we
        send, without an error, and cannot be closed.
        """

        def _reconnect(self) -> None:
            raise ConnectionError("the device closed the connection")

    return OneConnection


def _find_port() -> str:
    from meshtastic.util import findPorts

    ports: list[str] = findPorts(True)
    if not ports:
        raise RadioError(
            "no Meshtastic device found on a serial port",
            "Connect one, name its port with --address, or use --connection tcp or ble.",
        )
    if len(ports) > 1:
        raise RadioError(
            f"more than one serial device found: {', '.join(ports)}", "Choose one with --address."
        )
    return ports[0]


def _parse_host(address: str) -> tuple[str, int]:
    if not address:
        raise RadioError("a TCP connection needs an address", "Use --address HOST or HOST:PORT.")
    host, separator, port = address.rpartition(":")
    if not separator or ":" in host:  # No port, or a bare IPv6 address.
        return address, _TCP_PORT
    if not port.isdecimal():
        raise RadioError(f"{address!r} is not a valid address", "Use HOST or HOST:PORT.")
    return host, int(port)


def _check_channel(interface: Any, index: int) -> None:
    channel = interface.localNode.getChannelByChannelIndex(index)
    if channel is None or not channel.role:  # Role 0 is DISABLED.
        raise RadioError(
            f"channel {index} is not set up on the radio",
            "Choose another one with --channel, or add it with the Meshtastic app.",
        )


def _close_interface(interface: Any) -> None:
    if interface is None:
        return
    # A sender may be waiting for room in the queue of a device that is gone.
    # Without a queue status the library stops waiting.
    interface.queueStatus = None
    with contextlib.suppress(Exception):
        interface.close()
