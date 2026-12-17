#!/usr/bin/env python3
"""Generate test-vectors.json and session-scenarios.json.

Standard library only. The codec and splitter below are written straight from
protocol.md and share no code with any implementation in this repository. The
expected results of the session scenarios are written by hand.

    python3 core/tools/generate.py           rewrite both files
    python3 core/tools/generate.py --check   fail if they are out of date
"""

import argparse
import json
import math
import random
import struct
import sys
import zlib
from pathlib import Path

CORE = Path(__file__).resolve().parent.parent
HEADER = b"LV\x02"
PROFILE, REQUEST, STATUS = 1, 2, 3
MODEL = 0x0001
DIMENSION = 192
UNCHANGED, UNAVAILABLE = 1, 2

# --- codec (protocol.md, section 3) -----------------------------------------


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def quantise(values):
    scale = f32(max(abs(v) for v in values) / 8.75)
    return scale, [max(0, min(15, math.floor(v / scale) + 8)) for v in values]


def dequantise(scale, q):
    return [f32((x - 7.5) * scale) for x in q]


def seal(body):
    return body + struct.pack("<I", zlib.crc32(body))


def profile_body(scale, q, model=MODEL, encoding=2, dimension=None, padding=0):
    head = struct.pack("<BHBBf", PROFILE, model, encoding, len(q) if dimension is None else dimension, scale)
    digits = [*q, padding] if len(q) % 2 else q
    return HEADER + head + bytes(16 * high + low for high, low in zip(digits[::2], digits[1::2]))


def encode_profile(values, model=MODEL):
    return seal(profile_body(*quantise(values), model=model))


def profile_id(packet):
    return struct.unpack("<I", packet[-4:])[0]


def request(known=0, model=MODEL, reserved=0):
    return HEADER + struct.pack("<BHHI", REQUEST, model, reserved, known)


def status(code, reserved=b"\0\0\0"):
    return HEADER + struct.pack("<BB", STATUS, code) + reserved


# --- splitter (protocol.md, section 6) --------------------------------------

WHITESPACE = {*range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x2028, 0x2029, 0x3000}
TERMINATORS = ".!?…"
WIDE_TERMINATORS = "。！？"


def size(text):
    return len(text.encode("utf-8"))


def split(text, limit=200):
    text = " ".join("".join(" " if ord(c) in WHITESPACE else c for c in text).split(" ")).strip(" ")
    while "  " in text:
        text = text.replace("  ", " ")
    parts = []
    while text:
        if size(text) <= limit:
            parts.append(text)
            break
        end = max(i for i in range(1, len(text) + 1) if size(text[:i]) <= limit)
        sentence = [
            i for i in range(1, end + 1)
            if size(text[:i]) >= math.ceil(limit / 2)
            and (text[i - 1] in WIDE_TERMINATORS or (text[i - 1] in TERMINATORS and text[i:i + 1] == " "))
        ]
        if sentence:
            cut = sentence[-1]
        elif text[end] == " ":
            cut = end
        elif " " in text[:end]:
            cut = text[:end].rindex(" ")
        else:
            cut = end
        parts.append(text[:cut])
        text = text[cut:].removeprefix(" ")
    return parts


# --- test-vectors.json ------------------------------------------------------


def embedding(seed, spread=0.35):
    rng = random.Random(seed)
    return [f32(rng.gauss(0, spread)) for _ in range(DIMENSION)]


def floats_hex(values):
    return struct.pack(f"<{len(values)}f", *values).hex()


def bits(*words):
    """An embedding from the bit patterns of its first values; the rest is zero."""
    head = [struct.unpack(">f", bytes.fromhex(word))[0] for word in words]
    return head + [0.0] * (DIMENSION - len(head))


def foreign(name, model, values):
    packet = encode_profile(values, model=model)
    scale, q = quantise(values)
    return {"name": name, "model_id": model, "profile_id": profile_id(packet), "packet_hex": packet.hex(),
            "decoded_f32le_hex": floats_hex(dequantise(scale, q))}


# The peak of 1.09375 makes the scale exactly 0.125.
ZERO_ID_PEAK = [1.09375]


def with_zero_id():
    """A packet that is valid except that its CRC is 0, found by solving for its last 32 values."""
    body = bytearray(profile_body(*quantise(ZERO_ID_PEAK + [v / 4 for v in embedding(1)[1:]])))
    # CRC-32 is affine in its input, so solve for the last 32 value bits.
    base = zlib.crc32(body)
    rows = []
    for bit in range(8 * 16):
        probe = bytearray(body)
        probe[-16 + bit // 8] ^= 1 << (bit % 8)
        rows.append((zlib.crc32(probe) ^ base, 1 << bit))
    pivots = {}
    for value, mask in rows:
        for high in sorted(pivots, reverse=True):
            if value >> high & 1:
                value, mask = value ^ pivots[high][0], mask ^ pivots[high][1]
        if value:
            pivots[value.bit_length() - 1] = (value, mask)
    target, flips = base, 0
    for high in sorted(pivots, reverse=True):
        if target >> high & 1:
            target, flips = target ^ pivots[high][0], flips ^ pivots[high][1]
    body[-16:] = (int.from_bytes(body[-16:], "little") ^ flips).to_bytes(16, "little")
    assert zlib.crc32(body) == 0
    return seal(bytes(body))


def zero_id_embedding():
    """The values of :func:`with_zero_id`, which an encoder has to refuse."""
    digits = [int(digit, 16) for digit in with_zero_id()[12:-4].hex()]
    values = ZERO_ID_PEAK + dequantise(0.125, digits[1:])
    assert zlib.crc32(profile_body(*quantise(values))) == 0
    return values


def profile_vector(name, description, values):
    packet = encode_profile(values)
    scale, q = quantise(values)
    return {
        "name": name,
        "description": description,
        "model_id": MODEL,
        "embedding_f32le_hex": floats_hex(values),
        "scale_f32le_hex": struct.pack("<f", scale).hex(),
        "quantised": q,
        "profile_id": profile_id(packet),
        "packet_hex": packet.hex(),
        "decoded_f32le_hex": floats_hex(dequantise(scale, q)),
    }


def test_vectors():
    edges = [0.0] * DIMENSION
    # A peak of 8.75 makes the scale exactly 1, so that every step begins at a whole number.
    below = [struct.unpack(">f", bytes.fromhex(word))[0] for word in ("3f7fffff", "40dfffff", "80000001", "c0e00001")]
    edges[:16] = [8.75, -8.75, 1.0, -1.0, 7.0, -7.0, 8.0, -8.0, -0.0, 0.5, -0.5, 6.5, *below]
    one = [0.0] * DIMENSION
    one[100] = -3.25

    good = encode_profile(embedding(1))
    scale, q = quantise(embedding(1))
    flipped = bytearray(good)
    flipped[50] ^= 0x01

    def invalid(name, reason, packet):
        return {"name": name, "reason": reason, "packet_hex": bytes(packet).hex()}

    return {
        "$schema": "schema/test-vectors.schema.json",
        "protocol_version": 2,
        "profiles": [
            profile_vector("typical", "values in the range the encoder produces", embedding(1)),
            profile_vector("quiet", "very small values", embedding(2, 1e-6)),
            profile_vector("edges_of_steps", "the scale is 1: a step includes its lower edge, and the ends are clipped", edges),
            profile_vector("single_negative_peak", "the peak is negative and everything else is zero", one),
            profile_vector("near_edges_1", "differs when v / scale is done in binary32 or the scale is not rounded",
                           bits("3fa55c55", "bf62c7c6", "bf3cfbcf")),
            profile_vector("near_edges_2", "the same for positive values", bits("3f4e445d", "3e3c9646", "3eebbbd7")),
            profile_vector("largest_peak", "the largest peak that is allowed", [875.0, -875.0, 0.5] + one[3:]),
            profile_vector("subnormal", "a subnormal scale, which puts the peak far beyond the last step",
                           bits("0000000d", "00000005", "8000000d")),
        ],
        "foreign_profiles": [
            foreign("private_model_64", 0x8001, embedding(3)[:64]),
            foreign("one_value", 0x8002, [0.5]),
            foreign("two_values", 0x8003, [0.5, -0.25]),
            foreign("largest", 0xFFFF, (embedding(4) + embedding(5))[:255]),
        ],
        "unencodable_embeddings": [
            {"name": "all_zero", "embedding_f32le_hex": floats_hex([0.0] * DIMENSION)},
            {"name": "nan", "embedding_f32le_hex": floats_hex([math.nan] + [1.0] * (DIMENSION - 1))},
            {"name": "infinity", "embedding_f32le_hex": floats_hex([1.0] * (DIMENSION - 1) + [math.inf])},
            {"name": "scale_underflow",
             "embedding_f32le_hex": floats_hex(bits("00000001"))},
            {"name": "peak_too_large", "embedding_f32le_hex": floats_hex([876.0] + [0.5] * (DIMENSION - 1))},
            {"name": "peak_at_the_end_of_binary32", "embedding_f32le_hex": floats_hex(bits("7f7fffff"))},
            {"name": "profile_id_zero", "embedding_f32le_hex": floats_hex(zero_id_embedding())},
        ],
        "requests": [
            {"name": "first_request", "model_id": 1, "known_profile_id": 0, "packet_hex": request().hex()},
            {"name": "refresh", "model_id": 1, "known_profile_id": 0xDEADBEEF, "packet_hex": request(0xDEADBEEF).hex()},
            {"name": "private_model", "model_id": 0x8001, "known_profile_id": 1,
             "packet_hex": request(1, model=0x8001).hex()},
        ],
        "statuses": [
            {"name": "unchanged", "status": UNCHANGED, "packet_hex": status(UNCHANGED).hex()},
            {"name": "unavailable", "status": UNAVAILABLE, "packet_hex": status(UNAVAILABLE).hex()},
        ],
        "lenient": [
            {"name": "request_reserved_set", "description": "reserved bits are ignored", "type": "PROFILE_REQUEST",
             "model_id": 1, "known_profile_id": 7, "packet_hex": request(7, reserved=0xFFFF).hex()},
            {"name": "status_reserved_set", "description": "reserved bytes are ignored", "type": "PROFILE_STATUS",
             "status": UNCHANGED, "packet_hex": status(UNCHANGED, b"\x01\x02\x03").hex()},
        ],
        "invalid_packets": [
            invalid("empty", "shorter than the header", b""),
            invalid("header_cut", "shorter than the header", b"LV\x02"),
            invalid("wrong_magic", "magic is not LV", b"LX" + good[2:]),
            invalid("version_1", "a packet of the unreleased version 1", bytes.fromhex("01042a00000000000000000000")),
            invalid("future_version", "unknown version", b"LV\x03" + request()[3:]),
            invalid("unknown_type", "unknown packet type", HEADER + b"\x7f" + bytes(8)),
            invalid("profile_truncated", "one byte short", good[:-1]),
            invalid("profile_trailing_byte", "one byte too long", good + b"\0"),
            invalid("profile_bit_flip", "profile id does not match", flipped),
            invalid("profile_draft_encoding", "one byte per value, as in drafts of version 2, valid checksum",
                    seal(profile_body(scale, [0] * DIMENSION, encoding=1)[:12] + bytes(DIMENSION))),
            invalid("profile_unknown_encoding", "encoding 3, valid checksum", seal(profile_body(scale, q, encoding=3))),
            invalid("profile_wrong_dimension", "191 values for model 1, valid checksum",
                    seal(profile_body(scale, q[:-1]))),
            invalid("profile_dimension_mismatch", "dimension field does not match the length, valid checksum",
                    seal(profile_body(scale, q, dimension=191))),
            invalid("profile_zero_scale", "scale is zero, valid checksum", seal(profile_body(0.0, q))),
            invalid("profile_negative_scale", "scale is negative, valid checksum", seal(profile_body(-scale, q))),
            invalid("profile_nan_scale", "scale is NaN, valid checksum", seal(profile_body(math.nan, q))),
            invalid("profile_infinite_scale", "scale is infinite, valid checksum", seal(profile_body(math.inf, q))),
            invalid("profile_padding_set", "three values and a fourth where zero belongs, valid checksum",
                    seal(profile_body(scale, q[:3], model=0x8001, padding=1))),
            invalid("profile_scale_too_large", "the next number after 100, valid checksum",
                    seal(profile_body(struct.unpack(">f", bytes.fromhex("42c80001"))[0], q))),
            invalid("profile_huge_scale", "values would not be finite, valid checksum", seal(profile_body(f32(3e38), q))),
            invalid("profile_model_zero", "model id 0 is reserved, valid checksum", seal(profile_body(scale, q, model=0))),
            invalid("profile_no_values", "dimension 0, valid checksum", seal(profile_body(scale, [], model=0x8001))),
            invalid("profile_id_zero", "the checksum matches but is 0, which means no profile", with_zero_id()),
            invalid("request_truncated", "one byte short", request()[:-1]),
            invalid("request_trailing_byte", "one byte too long", request() + b"\0"),
            invalid("status_truncated", "one byte short", status(UNCHANGED)[:-1]),
            invalid("status_unknown_code", "unknown status", status(9)),
            invalid("status_zero", "status 0 is not defined", status(0)),
        ],
        "splits": [split_vector(*case) for case in SPLIT_CASES],
    }


SPLIT_CASES = [
    ("empty", "", 200),
    ("only_whitespace", " \t\r\n 　 ", 200),
    ("short", "Hello there.", 200),
    ("whitespace_collapsed", "  Hello\t\tthere \n world 　", 200),
    ("other_spaces_kept", "thin space and zero​width", 200),
    ("exactly_the_limit", "abcde fghi", 10),
    ("one_byte_over", "abcde fghij", 10),
    ("prefix_ends_at_space", "abcdefghij klm", 10),
    ("sentence_preferred", "One two. Three four five", 16),
    ("sentence_too_early", "Hi. Three four five six", 16),
    ("sentence_at_half", "abcd fg. ijk lmnop qr", 16),
    ("last_sentence_wins", "Go now! Run up? Stop it there", 20),
    ("decimal_point_is_not_an_end", "The value is 3.14159 and more", 18),
    ("terminator_at_prefix_end", "abcdefghi. klmnop", 10),
    ("decimal_point_at_prefix_end", "The value is 3.14159 and", 15),
    ("long_word", "abcdefghijklmnopqrstuvwxyz", 10),
    ("word_then_long_word", "hi abcdefghijklmnopqrstuvwxyz", 10),
    ("two_byte_characters", "üöäüöäü", 5),
    ("four_byte_characters", "\U0001f600\U0001f601\U0001f602", 10),
    ("smallest_limit", "\U0001f600a b", 4),
    ("wide_terminator", "今日は晴れ。明日は雨です。そうですね", 48),
    ("wide_without_terminator", "今日は晴れ明日は雨です", 20),
    ("ellipsis", "Well… I am not so sure about it", 14),
    ("half_rounds_up", "abc. ef ghij", 9),
    ("half_of_the_limit_not_of_the_prefix", "abcd. e f\U0001f600", 12),
    ("wide_terminator_too_early", "\u306f\u3044\u3002\u4eca\u65e5\u306f\u6674\u308c\u3067\u3059", 20),
    ("ellipsis_inside_a_word", "Wait\u2026what now then", 12),
    ("wide_exclamation_mark", "\u3059\u3054\u3044\uff01\u6b21\u3067\u3059", 16),
    ("wide_question_mark", "\u306a\u3093\u3067\uff1f\u6b21\u3067\u3059", 16),
    ("sentence_before_word", "abcd ef! gh ijk", 12),
    ("longest_sentence_prefix", "Go now. Run. Stop it", 12),
    ("word_cut_after_prefix", "ab cdefghi jkl", 10),
    ("combining_mark_moves_on", "abcdefghie\u0301x", 10),
    ("every_whitespace_character",
     "a\tb\nc\u000bd\u000ce\rf g\u0085h\u00a0i\u2028j\u2029k\u3000l", 200),
    ("not_whitespace", "a\u001cb\u001fc\ufeffd\u1680e\u202ff\u205fg", 200),
    ("fullwidth_full_stop_is_no_terminator", "\u4eca\u65e5\uff0e\u6b21 \u3067\u3059", 13),
    ("semicolon_is_no_terminator", "abcd e; fg hij", 12),
    ("default_limit",
     "We have reached the north ridge and set up camp near the old hut. The weather is turning and we expect snow "
     "before midnight. Please send the second team along the river path, because the upper trail is blocked by "
     "fallen trees. Bring two spare batteries and the long antenna. We will listen on this channel every half hour.",
     200),
]


def split_vector(name, text, limit):
    return {"name": name, "limit": limit, "text": text, "messages": split(text, limit)}


# --- session-scenarios.json -------------------------------------------------

ME, ANN, BOB = 0x0A0A0A0A, 0x11111111, 0x22222222
BROADCAST = 0xFFFFFFFF
DAY, WEEK = 86400, 604800

MINE, ANN_1, ANN_2 = (encode_profile(embedding(seed)) for seed in (10, 11, 12))
OTHER_MODEL = encode_profile(embedding(13), model=0x8001)


def send(to, payload, at):
    return {"at": at, "to": to, "payload_hex": payload.hex()}


def text(at, sender, *sends, voice=None, jitter=1.0):
    return {"at": at, "event": "text", "from": sender, "jitter": jitter,
            "expect": {"voice": voice, "sends": list(sends)}}


def packet(at, sender, payload, *sends, to=ME, voice=None, cancels=()):
    expect = {"voice": voice, "sends": list(sends)}
    if cancels:
        expect["cancels"] = list(cancels)
    return {"at": at, "event": "packet", "from": sender, "to": to, "payload_hex": payload.hex(), "expect": expect}


def share(at, sharing):
    return {"at": at, "event": "share", "sharing": sharing, "expect": {"sends": []}}


def record(at, own):
    return {"at": at, "event": "record", "own_profile_hex": own.hex() if own else None, "expect": {"sends": []}}


def scenario(name, description, *steps, sharing="nobody", own=MINE, model=MODEL):
    return {"name": name, "description": description, "local_node": ME, "model_id": model, "sharing": sharing,
            "own_profile_hex": own.hex() if own else None, "steps": list(steps)}


def ask_crowd(at, nodes):
    """Each node speaks once and is asked for its profile."""
    return [text(at, node, send(node, request(), at + 1)) for node in nodes]


def requester_scenarios():
    id_1, id_2 = profile_id(ANN_1), profile_id(ANN_2)
    ask, refresh = request(), request(id_1)
    crowd = [0x30000000 + i for i in range(62)]
    return [
        scenario(
            "first_contact", "a text triggers one request; the reply is cached and used",
            text(0, ANN, send(ANN, ask, 1)),
            packet(5, ANN, ANN_1, voice=id_1),
            text(10, ANN, voice=id_1)),
        scenario(
            "jitter_delays_the_request", "retry delays count from the planned sending time",
            text(0, ANN, send(ANN, ask, 2.5), jitter=2.5),
            text(1, ANN),
            text(302.25, ANN),
            text(302.5, ANN, send(ANN, ask, 303.5))),
        scenario(
            "retry_schedule", "300 s, 900 s, then a day; then the count restarts",
            text(0, ANN, send(ANN, ask, 1)),
            text(300.5, ANN),
            text(301, ANN, send(ANN, ask, 302)),
            text(1201.5, ANN),
            text(1202, ANN, send(ANN, ask, 1203)),
            text(5000, ANN),
            text(1202.5 + DAY, ANN),
            text(1203 + DAY, ANN, send(ANN, ask, 1204 + DAY)),
            text(1503.5 + DAY, ANN),
            text(1504 + DAY, ANN, send(ANN, ask, 1505 + DAY))),
        scenario(
            "own_text_ignored", "the local node never asks itself",
            text(0, ME)),
        scenario(
            "impossible_senders_ignored", "0 and the broadcast address are not nodes",
            text(0, 0),
            text(1, BROADCAST)),
        scenario(
            "nodes_are_independent", "each node has its own state",
            text(0, ANN, send(ANN, ask, 1)),
            text(0, BOB, send(BOB, ask, 1)),
            packet(3, BOB, ANN_2, voice=id_2),
            text(4, ANN),
            text(4, BOB, voice=id_2)),
        scenario(
            "unsolicited_profile_rejected", "no request was sent, so the profile is ignored",
            packet(0, ANN, ANN_1),
            text(1, ANN, send(ANN, ask, 2))),
        scenario(
            "reply_from_another_node_rejected", "a window is open for Ann, not for Bob",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, BOB, ANN_1),
            text(3, ANN)),
        scenario(
            "reply_window_closes", "a reply is accepted up to exactly 900 s after the request",
            text(0, ANN, send(ANN, ask, 1)),
            packet(901.5, ANN, ANN_1),
            text(902, ANN, send(ANN, ask, 903)),
            packet(1803, ANN, ANN_1, voice=id_1)),
        scenario(
            "retry_extends_the_window", "the window ends 900 s after the latest request",
            text(0, ANN, send(ANN, ask, 1)),
            text(301, ANN, send(ANN, ask, 302)),
            packet(1200, ANN, ANN_1, voice=id_1)),
        scenario(
            "reply_before_the_jitter_ends", "the window opens at the decision; the request is no longer needed",
            text(0, ANN, send(ANN, ask, 2.5), jitter=2.5),
            packet(1, ANN, ANN_1, voice=id_1, cancels=[ANN]),
            text(3, ANN, voice=id_1)),
        scenario(
            "late_reply_cancels_the_retry", "a reply to the first request arrives while the second is scheduled",
            text(0, ANN, send(ANN, ask, 1)),
            text(301, ANN, send(ANN, ask, 304), jitter=3.0),
            packet(302, ANN, status(UNAVAILABLE), cancels=[ANN]),
            text(303, ANN)),
        scenario(
            "second_reply_rejected", "a valid reply closes the window",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            packet(3, ANN, ANN_2, voice=id_1)),
        scenario(
            "corrupt_reply_keeps_window_open", "an invalid packet is ignored and a good one still counts",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1[:-1] + bytes([ANN_1[-1] ^ 1])),
            packet(3, ANN, ANN_1, voice=id_1)),
        scenario(
            "other_model_keeps_window_open", "a profile for a model that was not asked for changes nothing",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, OTHER_MODEL),
            text(4, ANN),
            packet(5, ANN, ANN_1, voice=id_1)),
        scenario(
            "node_with_another_model", "requests name the node's own model, and only that model is accepted",
            text(0, ANN, send(ANN, request(model=0x8001), 1)),
            packet(2, ANN, ANN_1),
            packet(3, ANN, OTHER_MODEL, voice=profile_id(OTHER_MODEL)),
            packet(4, BOB, request(model=0x8001), send(BOB, OTHER_MODEL, 4)),
            model=0x8001, own=OTHER_MODEL, sharing="everyone"),
        scenario(
            "refresh_changed", "after a day the profile is still used while a newer one is requested",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            text(1 + DAY, ANN, voice=id_1),
            text(2 + DAY, ANN, send(ANN, refresh, 3 + DAY), voice=id_1),
            packet(5 + DAY, ANN, ANN_2, voice=id_2)),
        scenario(
            "refresh_unchanged", "UNCHANGED confirms the profile for another day",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            text(2 + DAY, ANN, send(ANN, refresh, 3 + DAY), voice=id_1),
            packet(4 + DAY, ANN, status(UNCHANGED), voice=id_1),
            text(3 + 2 * DAY, ANN, voice=id_1),
            text(4 + 2 * DAY, ANN, send(ANN, refresh, 5 + 2 * DAY), voice=id_1)),
        scenario(
            "refresh_retries", "an unanswered refresh follows the same retry schedule",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            text(2 + DAY, ANN, send(ANN, refresh, 3 + DAY), voice=id_1),
            text(10 + DAY, ANN, voice=id_1),
            text(303 + DAY, ANN, send(ANN, refresh, 304 + DAY), voice=id_1),
            text(1000 + DAY, ANN, voice=id_1)),
        scenario(
            "unsolicited_unchanged_rejected", "it must not extend the life of a profile",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            packet(DAY - 100, ANN, status(UNCHANGED), voice=id_1),
            text(2 + DAY, ANN, send(ANN, refresh, 3 + DAY), voice=id_1)),
        scenario(
            "unchanged_without_profile", "there is nothing to confirm, so the reply changes nothing",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, status(UNCHANGED)),
            text(3, ANN),
            packet(4, ANN, ANN_1, voice=id_1)),
        scenario(
            "unconfirmed_profile_expires", "a profile is deleted a week after it was last confirmed",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            text(1 + WEEK, ANN, send(ANN, refresh, 2 + WEEK), voice=id_1),
            text(2 + WEEK, ANN),
            text(302 + WEEK, ANN, send(ANN, ask, 303 + WEEK))),
        scenario(
            "expired_profile_is_not_refreshed", "a text finds the profile expired, so the request carries the id 0",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            text(2 + WEEK, ANN, send(ANN, ask, 3 + WEEK))),
        scenario(
            "late_reply_keeps_the_count", "a reply after the window has closed changes nothing, so the next pause is longer",
            text(0, ANN, send(ANN, ask, 1)),
            packet(902, ANN, ANN_1),
            text(903, ANN, send(ANN, ask, 904)),
            text(1300, ANN)),
        scenario(
            "unavailable_holds_for_an_hour", "no request for 3600 s after the reply",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, status(UNAVAILABLE)),
            packet(3, ANN, ANN_1),
            text(3601.5, ANN),
            text(3602, ANN, send(ANN, ask, 3603))),
        scenario(
            "unavailable_withdraws_the_voice", "a node that stops sharing is forgotten",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            text(2 + DAY, ANN, send(ANN, refresh, 3 + DAY), voice=id_1),
            packet(4 + DAY, ANN, status(UNAVAILABLE)),
            text(5 + DAY, ANN)),
        scenario(
            "unsolicited_unavailable_rejected", "strangers cannot delete a voice",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            packet(10, ANN, status(UNAVAILABLE), voice=id_1)),
        scenario(
            "misaddressed_reply_ignored", "control packets must be addressed to the local node",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, to=BROADCAST),
            packet(3, ANN, ANN_1, to=BOB),
            packet(4, ANN, ANN_1, voice=id_1)),
        scenario(
            "request_budget", "at most 60 requests in an hour, however many nodes speak",
            *(text(i, node, send(node, ask, i + 0.5), jitter=0.5) for i, node in enumerate(crowd[:60])),
            text(60, crowd[60], jitter=0.5),
            text(3600.25, crowd[60], jitter=0.5),
            text(3600.5, crowd[60], send(crowd[60], ask, 3601), jitter=0.5),
            text(3600.75, crowd[61], jitter=0.5)),
        scenario(
            "count_survives_a_closed_window", "the retry schedule goes on although the window has closed",
            text(0, ANN, send(ANN, ask, 1)),
            text(1000, ANN, send(ANN, ask, 1001)),
            text(1400, ANN)),
        scenario(
            "age_counts_from_confirmation", "the week starts again with UNCHANGED",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            text(2 + DAY, ANN, send(ANN, refresh, 3 + DAY), voice=id_1),
            packet(4 + DAY, ANN, status(UNCHANGED), voice=id_1),
            packet(3 + WEEK, ANN, b"", voice=id_1),
            packet(4 + DAY + WEEK, ANN, b"")),
        scenario(
            "expired_profile_is_not_revived", "UNCHANGED arrives when the profile has just been deleted",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            text(WEEK - 800, ANN, send(ANN, refresh, WEEK - 799), voice=id_1),
            packet(2 + WEEK, ANN, status(UNCHANGED))),
        scenario(
            "reply_at_the_moment_of_sending", "a request whose time has come is sent and can no longer be cancelled",
            text(0, ANN, send(ANN, ask, 1)),
            text(301, ANN, send(ANN, ask, 302)),
            packet(302, ANN, ANN_1, voice=id_1)),
        scenario(
            "other_model_does_not_cancel", "an ignored packet leaves the scheduled request alone",
            text(0, ANN, send(ANN, ask, 1)),
            packet(0.5, ANN, OTHER_MODEL),
            packet(2, ANN, ANN_1, voice=id_1)),
        scenario(
            "unchanged_is_a_full_reply", "it cancels the retry, closes the window and resets the count",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            text(2 + DAY, ANN, send(ANN, refresh, 3 + DAY), voice=id_1),
            text(303 + DAY, ANN, send(ANN, refresh, 305 + DAY), voice=id_1, jitter=2.0),
            packet(304 + DAY, ANN, status(UNCHANGED), voice=id_1, cancels=[ANN]),
            packet(306 + DAY, ANN, status(UNAVAILABLE), voice=id_1),
            text(304 + 2 * DAY, ANN, send(ANN, refresh, 305 + 2 * DAY), voice=id_1),
            text(605 + 2 * DAY, ANN, send(ANN, refresh, 606 + 2 * DAY), voice=id_1)),
        scenario(
            "unavailable_resets_the_count", "after the hold the retry schedule starts from the beginning",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, status(UNAVAILABLE)),
            text(3602, ANN, send(ANN, ask, 3603)),
            text(3903, ANN, send(ANN, ask, 3904))),
        scenario(
            "blocked_request_opens_no_window", "without a request there is no reply to accept",
            *ask_crowd(0, crowd[:60]),
            text(1, ANN),
            packet(2, ANN, ANN_1)),
        scenario(
            "refresh_uses_the_budget", "a refresh is a request like any other",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            *ask_crowd(2 + DAY, crowd[:60]),
            text(3 + DAY, ANN, voice=id_1)),
        scenario(
            "retry_uses_the_budget", "a retry is a request like any other",
            *ask_crowd(0, crowd[:60]),
            text(301, crowd[0])),
        scenario(
            "answered_request_stays_in_the_budget", "the budget measures airtime, which is spent either way",
            text(0, ANN, send(ANN, ask, 1)),
            packet(2, ANN, ANN_1, voice=id_1),
            *ask_crowd(3, crowd[:59]),
            text(4, BOB)),
        scenario(
            "cancelled_request_frees_the_budget", "a request that was never sent does not count",
            text(0, ANN, send(ANN, ask, 1)),
            *ask_crowd(1, crowd[:58]),
            text(301, ANN, send(ANN, ask, 304), jitter=3.0),
            text(301.5, BOB),
            packet(302, ANN, ANN_1, voice=id_1, cancels=[ANN]),
            text(303, BOB, send(BOB, ask, 304))),
        scenario(
            "blocked_retry_keeps_the_count", "a request that the budget prevents is not an unanswered one",
            text(0, ANN, send(ANN, ask, 1)),
            text(301, ANN, send(ANN, ask, 302)),
            *ask_crowd(302, crowd[:58]),
            text(1202, ANN),
            text(3601, ANN, send(ANN, ask, 3602)),
            text(3902, ANN)),
    ]


def responder_scenarios():
    mine = profile_id(MINE)
    ask = request()
    crowd = [0x30000000 + i for i in range(62)]
    return [
        scenario(
            "sharing_is_off_by_default", "requests are answered with UNAVAILABLE",
            packet(0, ANN, ask, send(ANN, status(UNAVAILABLE), 0))),
        scenario(
            "share_with_everyone", "a request is answered with the profile",
            packet(0, ANN, ask, send(ANN, MINE, 0)),
            packet(1, BOB, ask, send(BOB, MINE, 1)), sharing="everyone"),
        scenario(
            "share_with_chosen_nodes", "only listed nodes receive the profile",
            packet(0, ANN, ask, send(ANN, MINE, 0)),
            packet(1, BOB, ask, send(BOB, status(UNAVAILABLE), 1)), sharing=[ANN]),
        scenario(
            "requester_is_up_to_date", "the requester already holds the current profile",
            packet(0, ANN, request(mine), send(ANN, status(UNCHANGED), 0)), sharing="everyone"),
        scenario(
            "up_to_date_but_not_shared", "UNAVAILABLE takes precedence over UNCHANGED",
            packet(0, ANN, request(mine), send(ANN, status(UNAVAILABLE), 0))),
        scenario(
            "model_not_supported", "the model is checked before the profile id",
            packet(0, ANN, request(model=0x8001), send(ANN, status(UNAVAILABLE), 0)),
            packet(1, BOB, request(mine, model=0x8001), send(BOB, status(UNAVAILABLE), 1)), sharing="everyone"),
        scenario(
            "no_own_profile", "nothing recorded yet",
            packet(0, ANN, ask, send(ANN, status(UNAVAILABLE), 0)), sharing="everyone", own=None),
        scenario(
            "replies_are_rate_limited", "one reply per node in 240 s",
            packet(0, ANN, ask, send(ANN, MINE, 0)),
            packet(239.5, ANN, ask),
            packet(240, ANN, ask, send(ANN, MINE, 240)), sharing="everyone"),
        scenario(
            "every_reply_counts", "the limit applies to status replies too, and ignored requests do not extend it",
            packet(0, ANN, ask, send(ANN, status(UNAVAILABLE), 0)),
            share(5, "everyone"),
            packet(10, ANN, ask),
            packet(240, ANN, ask, send(ANN, MINE, 240))),
        scenario(
            "invalid_request_does_not_count", "only a reply starts the interval",
            packet(0, ANN, ask[:-1]),
            packet(1, ANN, ask, send(ANN, MINE, 1)), sharing="everyone"),
        scenario(
            "reply_budget", "at most 60 replies in an hour, however many nodes ask",
            *(packet(i, node, ask, send(node, MINE, i)) for i, node in enumerate(crowd[:60])),
            packet(60, crowd[60], ask),
            packet(3599.5, crowd[60], ask),
            packet(3600, crowd[60], ask, send(crowd[60], MINE, 3600)),
            packet(3600.5, crowd[61], ask), sharing="everyone"),
        scenario(
            "misaddressed_request_ignored", "only requests to the local node are answered",
            packet(0, ANN, ask, to=BROADCAST),
            packet(1, ANN, ask, to=BOB),
            packet(2, ANN, ask, send(ANN, MINE, 2)), sharing="everyone"),
        scenario(
            "own_request_ignored", "a looped-back request is not answered",
            packet(0, ME, ask), sharing="everyone"),
        scenario(
            "impossible_requesters_ignored", "0 and the broadcast address are not nodes",
            packet(0, 0, ask),
            packet(1, BROADCAST, ask), sharing="everyone"),
        scenario(
            "sharing_turned_off", "takes effect for the next request",
            packet(0, ANN, ask, send(ANN, MINE, 0)),
            share(10, "nobody"),
            packet(300, ANN, request(mine), send(ANN, status(UNAVAILABLE), 300)), sharing="everyone"),
        scenario(
            "new_recording", "the next request gets the new voice; nothing is sent before",
            packet(0, ANN, ask, send(ANN, MINE, 0)),
            record(10, ANN_2),
            packet(300, ANN, request(mine), send(ANN, ANN_2, 300)),
            record(310, None),
            packet(600, ANN, request(mine), send(ANN, status(UNAVAILABLE), 600)), sharing="everyone"),
        scenario(
            "requests_do_not_open_reply_windows", "answering Ann does not mean trusting a profile from her",
            packet(0, ANN, ask, send(ANN, MINE, 0)),
            packet(1, ANN, ANN_1), sharing="everyone"),
        scenario(
            "both_roles_at_once", "asking a node and answering it do not affect each other",
            packet(0, ANN, ask, send(ANN, MINE, 0)),
            text(1, ANN, send(ANN, ask, 2)),
            packet(3, ANN, ANN_1, voice=profile_id(ANN_1)),
            packet(4, ANN, ask, voice=profile_id(ANN_1)), sharing="everyone"),
        scenario(
            "answering_keeps_the_request", "answering a node neither repeats nor ends the request to it",
            text(0, ANN, send(ANN, ask, 1)),
            packet(1.5, ANN, ask, send(ANN, MINE, 1.5)),
            text(2, ANN),
            packet(3, ANN, ANN_1, voice=profile_id(ANN_1)), sharing="everyone"),
        scenario(
            "unchanged_is_rate_limited", "asking again with another id does not help",
            packet(0, ANN, request(mine), send(ANN, status(UNCHANGED), 0)),
            packet(10, ANN, ask), sharing="everyone"),
        scenario(
            "unavailable_is_rate_limited", "a refusal is not repeated within the interval",
            packet(0, ANN, ask, send(ANN, status(UNAVAILABLE), 0)),
            packet(10, ANN, ask)),
        scenario(
            "interval_covers_all_models", "the interval is per node, not per model",
            packet(0, ANN, request(model=0x8001), send(ANN, status(UNAVAILABLE), 0)),
            packet(5, ANN, ask), sharing="everyone"),
        scenario(
            "asking_does_not_use_up_the_reply", "only replies start the interval",
            text(0, ANN, send(ANN, ask, 1)),
            packet(3, ANN, ask, send(ANN, MINE, 3)), sharing="everyone"),
        scenario(
            "status_replies_use_the_budget", "refusals take airtime too",
            *(packet(0, node, ask, send(node, status(UNAVAILABLE), 0)) for node in crowd[:60]),
            packet(1, ANN, ask)),
        scenario(
            "budgets_are_separate", "sending many requests does not prevent a reply",
            *ask_crowd(0, crowd[:60]),
            packet(2, ANN, ask, send(ANN, status(UNAVAILABLE), 2))),
        scenario(
            "request_for_model_zero", "a model id nobody has is answered like any other unknown one",
            packet(0, ANN, request(model=0), send(ANN, status(UNAVAILABLE), 0)), sharing="everyone"),
        scenario(
            "garbage_ignored", "another application uses the same port",
            packet(0, ANN, b"hello"),
            packet(1, ANN, b""), sharing="everyone"),
    ]


def session_scenarios():
    return {
        "$schema": "schema/session-scenarios.schema.json",
        "protocol_version": 2,
        "scenarios": requester_scenarios() + responder_scenarios(),
    }


# --- files ------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the files are out of date")
    check = parser.parse_args().check
    stale = False
    for name, build in (("test-vectors.json", test_vectors), ("session-scenarios.json", session_scenarios)):
        content = json.dumps(build(), indent=2, ensure_ascii=False) + "\n"
        path = CORE / name
        if not check:
            path.write_text(content, encoding="utf-8")
        elif not path.exists() or path.read_text(encoding="utf-8") != content:
            print(f"{path} is out of date; run core/tools/generate.py", file=sys.stderr)
            stale = True
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
