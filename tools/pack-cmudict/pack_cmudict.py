#!/usr/bin/env python3
"""Offline packer converting BSD-2-Clause CMUdict ARPAbet into a compact,
zero-allocation front-coded binary lexicon (`MSCM` v1) for `ms_engine`.

Format (`MSCM` v1, little-endian):
  Header (16 bytes):
    magic:       b"MSCM" (4 B)
    version:     u32 = 1
    num_blocks:  u32
    num_entries: u32
  Block Offset Table:
    num_blocks * u32 (byte offset of each block relative to start of `blocks_data`)
  Blocks Data:
    Each block holds up to BLOCK_SIZE (32) sorted ASCII words:
      block_count: u8 (1..=32)
      For each entry in block (first entry always has prefix_len = 0):
        prefix_len:   u8
        suffix_len:   u8
        suffix_bytes: [u8; suffix_len]
        phone_len:    u8
        phones:       [u8; phone_len]   # (stress_bits << 6) | (phone_id & 0x3F)
          stress_bits: 0 = Unstressed, 1 = Primary, 2 = Secondary
"""

from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path

BLOCK_SIZE = 32
MAX_WORD_LEN = 48
MAX_PHONES = 48

# Exact 56-phone inventory matching `crates/engine/src/model.rs` (`PHONE_SYMBOLS`).
PHONE_SYMBOLS = [
    "SIL", "BR",
    "i", "I", "e", "E", "{", "a", "A", "O", "o", "U", "u", "M", "@", "V", "3",
    "eI", "aI", "OI", "aU", "oU",
    "p", "b", "t", "d", "k", "g",
    "tS", "dZ", "ts", "dz",
    "f", "v", "T", "D", "s", "z", "S", "Z", "C", "p\\", "x", "h",
    "m", "n", "J", "N", "N\\",
    "l", "r\\", "4", "rr",
    "j", "w", "Q",
]
PHONE_TO_ID = {sym: idx for idx, sym in enumerate(PHONE_SYMBOLS)}

ARPA_TO_XSAMPA = {
    "AA": "A",
    "AE": "{",
    "AO": "O",
    "AW": "aU",
    "AY": "aI",
    "EH": "E",
    "ER": "3",
    "EY": "eI",
    "IH": "I",
    "IY": "i",
    "OW": "oU",
    "OY": "OI",
    "UH": "U",
    "UW": "u",
    "B": "b",
    "CH": "tS",
    "D": "d",
    "DH": "D",
    "F": "f",
    "G": "g",
    "HH": "h",
    "JH": "dZ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "N",
    "P": "p",
    "R": "r\\",
    "S": "s",
    "SH": "S",
    "T": "t",
    "TH": "T",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "Z",
}

# Helpful common abbreviations/tech words not always in CMUdict (or with clearer spoken forms).
EXTRA_WORDS: dict[str, list[tuple[str, int]]] = {
    "api": [("eI", 1), ("p", 0), ("i", 1), ("aI", 1)],
    "cpu": [("s", 0), ("i", 1), ("p", 0), ("i", 1), ("j", 0), ("u", 1)],
    "tts": [("t", 0), ("i", 1), ("t", 0), ("i", 1), ("E", 1), ("s", 0)],
    "dr": [("d", 0), ("A", 1), ("k", 0), ("t", 0), ("3", 0)],
    "mr": [("m", 0), ("I", 1), ("s", 0), ("t", 0), ("3", 0)],
    "ms": [("m", 0), ("I", 1), ("z", 0)],
}

WORD_RE = re.compile(r"^[a-z]+(?:'[a-z]+)?$")


def pack_phone(sym: str, stress: int) -> int:
    pid = PHONE_TO_ID[sym]
    assert 0 <= pid < 56 and 0 <= stress <= 2
    return ((stress & 0x3) << 6) | (pid & 0x3F)


def parse_cmudict(src_path: Path) -> list[tuple[bytes, bytes]]:
    entries: dict[str, bytes] = {}

    for raw_line in src_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        word = parts[0].lower()
        # Skip alternate pronunciations like `read(2)` and non-word tokens.
        if "(" in word or not WORD_RE.match(word) or len(word) > MAX_WORD_LEN:
            continue
        if word in entries:
            continue

        packed = bytearray()
        valid = True
        for tok in parts[1:]:
            stress = 0
            if tok[-1] in ("0", "1", "2"):
                stress = int(tok[-1])
                base = tok[:-1]
            else:
                base = tok

            if base == "AH":
                sym = "@" if stress == 0 else "V"
            else:
                sym = ARPA_TO_XSAMPA.get(base)
                if sym is None:
                    valid = False
                    break
            packed.append(pack_phone(sym, stress))

        if valid and 1 <= len(packed) <= MAX_PHONES:
            entries[word] = bytes(packed)

    for word, seq in EXTRA_WORDS.items():
        if word not in entries:
            entries[word] = bytes(pack_phone(sym, st) for sym, st in seq)

    return sorted((w.encode("ascii"), ph) for w, ph in entries.items())


def encode_mscm(sorted_entries: list[tuple[bytes, bytes]]) -> bytes:
    block_offsets: list[int] = []
    blocks_data = bytearray()

    for start in range(0, len(sorted_entries), BLOCK_SIZE):
        chunk = sorted_entries[start : start + BLOCK_SIZE]
        block_offsets.append(len(blocks_data))
        blocks_data.append(len(chunk))

        prev_word = b""
        for idx, (word, phones) in enumerate(chunk):
            if idx == 0:
                prefix_len = 0
            else:
                limit = min(len(prev_word), len(word), 255)
                prefix_len = 0
                while prefix_len < limit and prev_word[prefix_len] == word[prefix_len]:
                    prefix_len += 1
            suffix = word[prefix_len:]
            blocks_data.append(prefix_len)
            blocks_data.append(len(suffix))
            blocks_data.extend(suffix)
            blocks_data.append(len(phones))
            blocks_data.extend(phones)
            prev_word = word

    header = struct.pack("<4sIII", b"MSCM", 1, len(block_offsets), len(sorted_entries))
    offset_table = struct.pack(f"<{len(block_offsets)}I", *block_offsets)
    return header + offset_table + bytes(blocks_data)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack CMUdict into MSCM v1 binary table.")
    ap.add_argument("--input", default="artifacts/datasets/cmudict/cmudict.dict", help="CMUdict .dict path")
    ap.add_argument("--output", default="crates/engine/data/en_cmudict.bin", help="Output .bin path")
    args = ap.parse_args()

    src = Path(args.input)
    dst = Path(args.output)
    entries = parse_cmudict(src)
    blob = encode_mscm(entries)

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(blob)
    print(
        f"packed {len(entries)} words into {dst} "
        f"({len(blob):,} bytes / {len(blob) / 1024.0:.1f} KiB, {len(entries) // BLOCK_SIZE + 1} blocks)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
