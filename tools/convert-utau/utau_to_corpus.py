#!/usr/bin/env python3
"""Standalone UTAU voicebank (`oto.ini` + mono WAVs) -> native Mechanical_Speak `corpus.json` converter.

Lives strictly outside core Rust crates (`AGENTS.md` §2). Reads a read-only UTAU dataset under
`artifacts/datasets/<name>/` and writes a clean native `corpus.json` into
`artifacts/projects/<slug>/corpus.json` without duplicating raw WAV files.
"""

from __future__ import annotations

import argparse
import json
import os
import wave
from pathlib import Path

# Single-phone isolated WAV mappings (Japanese pure vowels + ASCII isolated clips).
SINGLE_PHONE_MAP: dict[str, list[str]] = {
    "あ": ["a"],
    "い": ["i"],
    "う": ["M", "u"],  # Share Adachi Rei's /u/ across ja /M/ and en/es /u/
    "え": ["e"],
    "お": ["o"],
    "ん": ["N\\"],
    "a": ["A"],
    "ae": ["{"],
    "ay": ["aI"],
    "b": ["b"],
    "ch": ["tS"],
    "d": ["d"],
    "f": ["f"],
    "g": ["g"],
    "h": ["h"],
    "k": ["k"],
    "l": ["l"],
    "o": ["o"],
    "p": ["p"],
    "ry": ["4"],
    "sh": ["S"],
    "t": ["t"],
    "ts": ["ts"],
    "z": ["z"],
}

# Multi-phone sequences (ASCII CV, palatalized kana, and VV/VN transitions for diphone extraction).
MULTI_PHONE_MAP: dict[str, list[str]] = {
    "ce": ["s", "e"],
    "zi": ["dZ", "i"],
    "きゃ": ["k", "j", "a"], "きゅ": ["k", "j", "M"], "きょ": ["k", "j", "o"], "きぇ": ["k", "j", "e"],
    "ぎゃ": ["g", "j", "a"], "ぎゅ": ["g", "j", "M"], "ぎょ": ["g", "j", "o"], "ぎぇ": ["g", "j", "e"],
    "しゃ": ["S", "a"], "しゅ": ["S", "M"], "しょ": ["S", "o"], "しぇ": ["S", "e"],
    "じゃ": ["dZ", "a"], "じゅ": ["dZ", "M"], "じょ": ["dZ", "o"], "じぇ": ["dZ", "e"],
    "あい": ["a", "i"], "あう": ["a", "M"], "あえ": ["a", "e"], "あお": ["a", "o"], "あん": ["a", "N\\"],
    "いう": ["i", "M"], "いえ": ["i", "e"], "いお": ["i", "o"], "いん": ["i", "N\\"],
    "うえ": ["M", "e"], "うお": ["M", "o"], "えお": ["e", "o"],
}

# Standard Japanese CV kana -> (consonant_xsampa, vowel_xsampa).
CV_KANA_MAP: dict[str, tuple[str, str]] = {
    "か": ("k", "a"), "き": ("k", "i"), "く": ("k", "M"), "け": ("k", "e"), "こ": ("k", "o"),
    "が": ("g", "a"), "ぎ": ("g", "i"), "ぐ": ("g", "M"), "げ": ("g", "e"), "ご": ("g", "o"),
    "さ": ("s", "a"), "し": ("S", "i"), "す": ("s", "M"), "せ": ("s", "e"), "そ": ("s", "o"),
    "ざ": ("z", "a"), "じ": ("dZ", "i"), "ず": ("dz", "M"), "ぜ": ("z", "e"), "ぞ": ("z", "o"),
    "た": ("t", "a"), "ち": ("tS", "i"), "つ": ("ts", "M"), "て": ("t", "e"), "と": ("t", "o"),
    "だ": ("d", "a"), "で": ("d", "e"), "ど": ("d", "o"),
    "な": ("n", "a"), "に": ("J", "i"), "ぬ": ("n", "M"), "ね": ("n", "e"), "の": ("n", "o"),
    "は": ("h", "a"), "ひ": ("C", "i"), "ふ": ("p\\", "M"), "へ": ("h", "e"), "ほ": ("h", "o"),
    "ば": ("b", "a"), "び": ("b", "i"), "ぶ": ("b", "M"), "べ": ("b", "e"), "ぼ": ("b", "o"),
    "ぱ": ("p", "a"), "ぴ": ("p", "i"), "ぷ": ("p", "M"), "ぺ": ("p", "e"), "ぽ": ("p", "o"),
    "ま": ("m", "a"), "み": ("m", "i"), "む": ("m", "M"), "め": ("m", "e"), "も": ("m", "o"),
    "や": ("j", "a"), "ゆ": ("j", "M"), "よ": ("j", "o"),
    "ら": ("4", "a"), "り": ("4", "i"), "る": ("4", "M"), "れ": ("4", "e"), "ろ": ("4", "o"),
    "わ": ("w", "a"),
    "ヴ": ("v", "M"),
}


def decode_oto(path: Path) -> list[str]:
    raw = path.read_bytes()
    for enc in ("cp932", "shift_jis", "utf-8-sig", "utf-8"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("cp932", errors="replace").splitlines()


def wav_duration_ms(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as w:
            if w.getnchannels() != 1:
                return None
            sr = w.getframerate()
            if sr <= 0:
                return None
            return w.getnframes() * 1000.0 / sr
    except Exception:
        return None


def parse_oto_entries(dataset_dir: Path) -> dict[str, tuple[float, float, float, float, float]]:
    oto_path = dataset_dir / "oto.ini"
    entries: dict[str, tuple[float, float, float, float, float]] = {}
    if not oto_path.is_file():
        return entries

    for line in decode_oto(oto_path):
        line = line.strip()
        if not line or "=" not in line:
            continue
        filename, rest = line.split("=", 1)
        if filename in entries:
            continue
        parts = rest.split(",")
        if len(parts) < 6:
            continue
        try:
            offset = float(parts[1])
            consonant = float(parts[2])
            cutoff = float(parts[3])
            preutt = float(parts[4])
            overlap = float(parts[5])
        except ValueError:
            continue
        entries[filename] = (offset, consonant, cutoff, preutt, overlap)
    return entries


def convert(dataset_dir: Path, project_dir: Path, sample_rate: int, base_lang: str) -> dict:
    oto = parse_oto_entries(dataset_dir)
    project_dir.mkdir(parents=True, exist_ok=True)

    clips = []
    observed_set: set[str] = set()
    clip_idx = 0

    for wav_path in sorted(dataset_dir.glob("*.wav")):
        stem = wav_path.stem
        # Skip special vocal-effect variants (growls, fry, breaths, compound strings).
        if any(ch in stem for ch in ("゛", "・", "_")) or stem.endswith("子音"):
            continue
        if stem not in SINGLE_PHONE_MAP and stem not in CV_KANA_MAP and stem not in MULTI_PHONE_MAP:
            continue

        dur_ms = wav_duration_ms(wav_path)
        if dur_ms is None or dur_ms < 25.0:
            continue

        offset, consonant, cutoff, preutt, _overlap = oto.get(
            wav_path.name, (0.0, 20.0, 20.0, 40.0, 0.0)
        )
        start_ms = max(0.0, min(offset, dur_ms - 15.0))
        if cutoff < 0.0:
            end_ms = min(dur_ms, start_ms - cutoff)
        else:
            end_ms = max(start_ms + 15.0, dur_ms - cutoff)
        end_ms = min(end_ms, dur_ms)
        if end_ms - start_ms < 15.0:
            start_ms, end_ms = 0.0, dur_ms

        rel_wav = os.path.relpath(wav_path.resolve(), project_dir.resolve())

        if stem in SINGLE_PHONE_MAP:
            phones = SINGLE_PHONE_MAP[stem]
            for p_idx, phone in enumerate(phones):
                clip_idx += 1
                # If consonant marker skips attack transient on long sustained vowels, use it as steady hint.
                seg: dict = {
                    "phone": phone,
                    "start_ms": round(start_ms, 2),
                    "end_ms": round(end_ms, 2),
                }
                if consonant > 10.0 and (end_ms - start_ms) > 250.0:
                    ss = min(start_ms + consonant, end_ms - 40.0)
                    se = max(ss + 30.0, end_ms - 30.0)
                    if se > ss + 20.0:
                        seg["steady_start_ms"] = round(ss, 2)
                        seg["steady_end_ms"] = round(se, 2)
                clips.append(
                    {
                        "id": f"single_{clip_idx:03d}_{phone.replace('\\', 'bs')}_{p_idx}",
                        "wav": rel_wav,
                        "segments": [seg],
                    }
                )
                observed_set.add(phone)
        elif stem in CV_KANA_MAP:
            cons, vow = CV_KANA_MAP[stem]
            split_ms = start_ms + max(25.0, preutt if preutt > 5.0 else consonant)
            split_ms = min(split_ms, end_ms - 40.0)
            if split_ms <= start_ms + 12.0 or end_ms <= split_ms + 25.0:
                continue
            clip_idx += 1
            clips.append(
                {
                    "id": f"cv_{clip_idx:03d}_{cons.replace('\\', 'bs')}_{vow}",
                    "wav": rel_wav,
                    "segments": [
                        {
                            "phone": cons,
                            "start_ms": round(start_ms, 2),
                            "end_ms": round(split_ms, 2),
                        },
                        {
                            "phone": vow,
                            "start_ms": round(split_ms, 2),
                            "end_ms": round(end_ms, 2),
                        },
                    ],
                }
            )
            observed_set.add(cons)
            observed_set.add(vow)
        elif stem in MULTI_PHONE_MAP:
            seq = MULTI_PHONE_MAP[stem]
            total = end_ms - start_ms
            if total < 25.0 * len(seq):
                continue
            segs = []
            if len(seq) == 2:
                split_ms = min(max(start_ms + 25.0, start_ms + (preutt if preutt > 5.0 else total * 0.42)), end_ms - 35.0)
                if split_ms <= start_ms + 12.0:
                    continue
                segs.append({"phone": seq[0], "start_ms": round(start_ms, 2), "end_ms": round(split_ms, 2)})
                segs.append({"phone": seq[1], "start_ms": round(split_ms, 2), "end_ms": round(end_ms, 2)})
            else:
                step = total / len(seq)
                for k, ph in enumerate(seq):
                    s0 = start_ms + k * step
                    s1 = start_ms + (k + 1) * step if k + 1 < len(seq) else end_ms
                    segs.append({"phone": ph, "start_ms": round(s0, 2), "end_ms": round(s1, 2)})
            clip_idx += 1
            tag = "_".join(ph.replace("\\", "bs") for ph in seq)
            clips.append(
                {
                    "id": f"multi_{clip_idx:03d}_{tag}",
                    "wav": rel_wav,
                    "segments": segs,
                }
            )
            observed_set.update(seq)

    manifest = {
        "format": "ms_corpus",
        "version": 1,
        "base_lang": base_lang,
        "sample_rate": sample_rate,
        "clips": clips,
    }
    out_path = project_dir / "corpus.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"wrote {out_path} ({len(clips)} clips, {len(observed_set)} unique observed phones: "
        f"{', '.join(sorted(observed_set))})"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert UTAU oto.ini voicebank to native corpus.json.")
    ap.add_argument("dataset_dir", type=Path, help="Input UTAU voicebank directory")
    ap.add_argument("project_dir", type=Path, help="Output project directory (writes corpus.json)")
    ap.add_argument("--sample-rate", type=int, default=24000, choices=[24000, 48000])
    ap.add_argument("--base-lang", default="ja", choices=["en", "ja", "es"])
    args = ap.parse_args()
    convert(args.dataset_dir, args.project_dir, args.sample_rate, args.base_lang)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
