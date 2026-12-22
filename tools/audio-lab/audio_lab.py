#!/usr/bin/env python3
"""Mechanical_Speak Audio Lab — zero-venv Python CLI for acoustic diagnostics,
spectrogram rendering, A/B comparison, parameter sweeps, and WAV slicing.

Uses only Python stdlib + numpy + Pillow (PIL). Keeps all generated outputs
strictly outside core Rust crates (write into git-ignored `artifacts/`).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BAND_EDGES_HZ = [0.0, 1000.0, 2500.0, 4500.0, 7500.0]
BAND_LABELS = ["0-1k", "1-2.5k", "2.5-4.5k", "4.5-7.5k", "7.5k-Nyq"]


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load mono/stereo PCM WAV (16/24/32-bit) as mono float64 in [-1.0, 1.0]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        fs = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        data = vals.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, fs


def save_wav_pcm16(path: Path, samples: np.ndarray, fs: int) -> None:
    """Write mono float array to 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.nan_to_num(samples, nan=0.0), -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm.tobytes())


def parse_window_ms(window_str: str | None, fs: int, n_samples: int) -> tuple[int, int]:
    if not window_str:
        return 0, n_samples
    parts = window_str.split(":")
    if len(parts) != 2:
        raise ValueError("--window must be 'start_ms:end_ms'")
    start_ms = float(parts[0]) if parts[0] else 0.0
    end_ms = float(parts[1]) if parts[1] else (1000.0 * n_samples / fs)
    i0 = max(0, min(n_samples, int(round(start_ms * fs / 1000.0))))
    i1 = max(i0, min(n_samples, int(round(end_ms * fs / 1000.0))))
    return i0, i1


def compute_stft(samples: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Hann-windowed STFT magnitude (frames x freq_bins), freqs_hz, times_s."""
    n_fft = 1024 if fs <= 24000 else 2048
    win_len = int(round(0.020 * fs))
    win_len = min(win_len, n_fft)
    hop = max(1, int(round(0.005 * fs)))

    if len(samples) < win_len:
        padded = np.zeros(win_len, dtype=np.float64)
        padded[: len(samples)] = samples
        samples = padded

    n_frames = 1 + (len(samples) - win_len) // hop
    win = np.hanning(win_len)
    win_norm = np.sum(win) * 0.5
    frames = np.lib.stride_tricks.as_strided(
        samples,
        shape=(n_frames, win_len),
        strides=(samples.strides[0] * hop, samples.strides[0]),
    )
    spec = np.fft.rfft(frames * win, n=n_fft, axis=1)
    mag = np.abs(spec) / max(win_norm, 1e-12)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    times = (np.arange(n_frames) * hop + win_len * 0.5) / fs
    return mag, freqs, times


def analyze_audio(
    samples: np.ndarray, fs: int, window_ms: str | None = None
) -> dict[str, Any]:
    i0, i1 = parse_window_ms(window_ms, fs, len(samples))
    seg = samples[i0:i1]
    n = len(seg)
    if n == 0:
        return {"error": "empty audio segment", "sample_rate": fs, "num_samples": 0}

    peak = float(np.max(np.abs(seg)))
    rms = float(np.sqrt(np.mean(seg * seg)))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    crest_db = peak_dbfs - rms_dbfs
    dc_offset = float(np.mean(seg))
    clipped = int(np.sum(np.abs(seg) >= 0.999))

    # Sub-block discontinuity / click detector (2.5 ms sub-blocks = fs // 400).
    sub = max(1, fs // 400)
    diffs = np.abs(np.diff(seg)) if n > 1 else np.zeros(1)
    indices = np.arange(1, n) + i0
    edge_mask = (indices % sub) == 0
    max_edge_dx = float(np.max(diffs[edge_mask])) if np.any(edge_mask) else 0.0
    max_interior_dx = float(np.max(diffs[~edge_mask])) if np.any(~edge_mask) else 0.0
    edge_ratio = max_edge_dx / max(max_interior_dx, 1e-6)

    top_k = min(5, len(diffs))
    top_idx = np.argpartition(diffs, -top_k)[-top_k:]
    top_idx = top_idx[np.argsort(diffs[top_idx])[::-1]]
    top_jumps = [
        {
            "t_ms": round(float((idx + 1 + i0) * 1000.0 / fs), 2),
            "sample": int(idx + 1 + i0),
            "dx": round(float(diffs[idx]), 4),
            "on_subblock_edge": bool(((idx + 1 + i0) % sub) == 0),
        }
        for idx in top_idx
    ]

    # STFT spectral metrics over active frames (top energy frames, excluding silence).
    mag, freqs, _ = compute_stft(seg, fs)
    power = mag * mag
    frame_energy = np.sum(power, axis=1)
    active_mask = frame_energy > (0.01 * np.max(frame_energy) + 1e-12)
    active_power = power[active_mask] if np.any(active_mask) else power
    mean_power = np.mean(active_power, axis=0)

    nyq = 0.5 * fs
    edges = BAND_EDGES_HZ + [nyq + 1.0]
    band_db: dict[str, float] = {}
    for b_idx, label in enumerate(BAND_LABELS):
        lo, hi = edges[b_idx], edges[b_idx + 1]
        bmask = (freqs >= lo) & (freqs < hi)
        bp = float(np.sum(mean_power[bmask])) if np.any(bmask) else 1e-12
        band_db[label] = round(10.0 * math.log10(max(bp, 1e-12)), 2)

    total_p = float(np.sum(mean_power)) + 1e-12
    centroid_hz = float(np.sum(freqs * mean_power) / total_p)

    # Spectral flatness (geometric / arithmetic mean) overall and in 2.5..8 kHz (static detector).
    def spectral_flatness(p_slice: np.ndarray) -> float:
        if len(p_slice) == 0:
            return 0.0
        p_safe = np.maximum(p_slice, 1e-15)
        geo = math.exp(float(np.mean(np.log(p_safe))))
        arith = float(np.mean(p_safe))
        return geo / max(arith, 1e-15)

    flat_all = spectral_flatness(mean_power[freqs >= 100.0])
    flat_hi = spectral_flatness(mean_power[(freqs >= 2500.0) & (freqs <= min(8000.0, nyq))])

    # F0 & Harmonic-to-Noise Ratio (HNR) via normalized autocorrelation on active 25 ms frames.
    f0_vals: list[float] = []
    hnr_vals: list[float] = []
    win_ac = int(round(0.025 * fs))
    hop_ac = max(1, int(round(0.010 * fs)))
    lag_min = max(2, int(fs / 650.0))
    lag_max = min(win_ac // 2, int(fs / 70.0))
    if n >= win_ac and lag_max > lag_min:
        frame_rms_thresh = 0.15 * rms
        for start in range(0, n - win_ac + 1, hop_ac):
            fr = seg[start : start + win_ac]
            fr_rms = float(np.sqrt(np.mean(fr * fr)))
            if fr_rms < frame_rms_thresh:
                continue
            fr0 = fr - np.mean(fr)
            r0 = float(np.dot(fr0, fr0))
            if r0 < 1e-10:
                continue
            # Full autocorrelation via FFT.
            n_ac = 1 << (2 * win_ac - 1).bit_length()
            F = np.fft.rfft(fr0, n=n_ac)
            ac = np.fft.irfft(F * np.conj(F), n=n_ac)[: lag_max + 1] / r0
            seg_ac = ac[lag_min : lag_max + 1]
            best_i = int(np.argmax(seg_ac))
            r_max = float(seg_ac[best_i])
            if r_max > 0.35:
                lag = lag_min + best_i
                f0_vals.append(fs / lag)
                r_clamped = min(max(r_max, 1e-4), 0.9995)
                hnr_vals.append(10.0 * math.log10(r_clamped / (1.0 - r_clamped)))

    f0_summary = (
        {
            "median_hz": round(float(np.median(f0_vals)), 2),
            "min_hz": round(float(np.min(f0_vals)), 2),
            "max_hz": round(float(np.max(f0_vals)), 2),
            "voiced_frames": len(f0_vals),
        }
        if f0_vals
        else {"median_hz": None, "min_hz": None, "max_hz": None, "voiced_frames": 0}
    )
    hnr_db = round(float(np.median(hnr_vals)), 2) if hnr_vals else None

    return {
        "duration_s": round(n / fs, 4),
        "sample_rate": fs,
        "num_samples": n,
        "window_ms": [round(i0 * 1000.0 / fs, 2), round(i1 * 1000.0 / fs, 2)],
        "peak": round(peak, 4),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms": round(rms, 4),
        "rms_dbfs": round(rms_dbfs, 2),
        "crest_db": round(crest_db, 2),
        "dc_offset": round(dc_offset, 6),
        "clipped_samples": clipped,
        "clicks": {
            "subblock_samples": sub,
            "max_edge_dx": round(max_edge_dx, 4),
            "max_interior_dx": round(max_interior_dx, 4),
            "edge_to_interior_ratio": round(edge_ratio, 3),
            "top_jumps": top_jumps,
        },
        "f0": f0_summary,
        "hnr_db": hnr_db,
        "spectral_centroid_hz": round(centroid_hz, 1),
        "spectral_flatness_all": round(flat_all, 4),
        "spectral_flatness_2p5_8k": round(flat_hi, 4),
        "band_db": band_db,
    }


def make_inferno_lut() -> np.ndarray:
    """256x3 uint8 RGB inferno-style colormap for high-contrast spectrograms."""
    anchors = np.array(
        [
            [0.00, 4, 4, 12],
            [0.20, 45, 14, 88],
            [0.45, 138, 34, 106],
            [0.70, 218, 78, 52],
            [0.88, 250, 165, 25],
            [1.00, 252, 252, 185],
        ],
        dtype=np.float64,
    )
    t = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(t, anchors[:, 0], anchors[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


def make_diverging_lut() -> np.ndarray:
    """256x3 uint8 blue-black-yellow diverging colormap for signed B - A spectral diffs."""
    anchors = np.array(
        [
            [0.00, 80, 210, 255],
            [0.25, 30, 90, 185],
            [0.50, 14, 14, 20],
            [0.75, 210, 65, 45],
            [1.00, 255, 235, 110],
        ],
        dtype=np.float64,
    )
    t = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(t, anchors[:, 0], anchors[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


def _build_spec_rgb(
    db_matrix: np.ndarray,
    width: int,
    height: int,
    vmin: float,
    vmax: float,
    lut: np.ndarray,
) -> Image.Image:
    # db_matrix is (frames, bins); transpose and flip vertically so 0 Hz is at bottom.
    norm = np.clip((db_matrix.T[::-1, :] - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    idx = np.round(norm * 255.0).astype(np.uint8)
    rgb = lut[idx]
    img = Image.fromarray(rgb, mode="RGB")
    return img.resize((width, height), resample=Image.Resampling.BILINEAR)


def render_spectrogram_png(
    samples: np.ndarray,
    fs: int,
    out_path: Path,
    title: str = "",
    stats: dict[str, Any] | None = None,
    markers_ms: list[tuple[float, str]] | None = None,
) -> None:
    if stats is None:
        stats = analyze_audio(samples, fs)

    mag, freqs, _ = compute_stft(samples, fs)
    db = 20.0 * np.log10(np.maximum(mag, 1e-6))

    left_margin = 58
    right_margin = 16
    top_margin = 26
    wave_h = 80
    gap_h = 10
    spec_h = 300
    footer_h = 46

    plot_w = min(max(640, mag.shape[0] * 4), 1600)
    total_w = left_margin + plot_w + right_margin
    total_h = top_margin + wave_h + gap_h + spec_h + footer_h

    canvas = Image.new("RGB", (total_w, total_h), (14, 15, 22))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Title bar.
    dur_s = len(samples) / fs
    hdr = title or f"Spectrogram ({dur_s:.2f}s @ {fs} Hz)"
    draw.text((left_margin, 7), hdr, fill=(230, 235, 245), font=font)

    # Top waveform envelope panel.
    wx0, wy0 = left_margin, top_margin
    draw.rectangle([wx0, wy0, wx0 + plot_w - 1, wy0 + wave_h - 1], fill=(20, 22, 32), outline=(55, 60, 78))
    mid_y = wy0 + wave_h // 2
    draw.line([(wx0, mid_y), (wx0 + plot_w - 1, mid_y)], fill=(45, 50, 66))
    n = len(samples)
    if n > 0:
        edges_px = np.linspace(0, n, plot_w + 1, dtype=np.int64)
        for px in range(plot_w):
            a, b = int(edges_px[px]), int(edges_px[px + 1])
            if b <= a:
                b = min(n, a + 1)
            chunk = samples[a:b]
            lo, hi = float(np.min(chunk)), float(np.max(chunk))
            y_hi = mid_y - int(round(hi * (wave_h * 0.45)))
            y_lo = mid_y - int(round(lo * (wave_h * 0.45)))
            draw.line([(wx0 + px, y_hi), (wx0 + px, y_lo)], fill=(95, 210, 255))

        # Highlight top sub-block edge jumps if edge_ratio > 1.2.
        clicks = stats.get("clicks", {})
        if clicks.get("edge_to_interior_ratio", 0.0) > 1.2:
            for jmp in clicks.get("top_jumps", []):
                if jmp.get("on_subblock_edge"):
                    x_pos = wx0 + int(round((jmp["sample"] / n) * (plot_w - 1)))
                    draw.line([(x_pos, wy0), (x_pos, wy0 + wave_h - 1)], fill=(255, 70, 70))

    draw.text((6, wy0 + 4), "+1.0", fill=(150, 160, 180), font=font)
    draw.text((6, wy0 + wave_h - 14), "-1.0", fill=(150, 160, 180), font=font)

    # Main log-magnitude STFT spectrogram panel (-80..0 dB).
    sx0, sy0 = left_margin, top_margin + wave_h + gap_h
    spec_img = _build_spec_rgb(db, plot_w, spec_h, -80.0, 0.0, make_inferno_lut())
    canvas.paste(spec_img, (sx0, sy0))
    draw.rectangle([sx0, sy0, sx0 + plot_w - 1, sy0 + spec_h - 1], outline=(70, 76, 98))

    # Horizontal 5-band frequency gridlines (1k, 2.5k, 4.5k, 7.5k Hz + Nyquist).
    nyq = 0.5 * fs
    grid_freqs = [1000.0, 2500.0, 4500.0, 7500.0, nyq]
    for f in grid_freqs:
        if f > nyq + 1.0:
            continue
        y = sy0 + spec_h - 1 - int(round((f / nyq) * (spec_h - 1)))
        if f < nyq:
            for x in range(sx0, sx0 + plot_w, 8):
                draw.line([(x, y), (min(x + 3, sx0 + plot_w - 1), y)], fill=(115, 130, 155))
        lbl = f"{f / 1000.0:.1f}k" if f >= 1000 else f"{int(f)}"
        draw.text((6, max(sy0, y - 6)), lbl, fill=(185, 195, 215), font=font)
    draw.text((6, sy0 + spec_h - 12), "0 Hz", fill=(185, 195, 215), font=font)

    # Vertical time ticks.
    tick_ms = 100.0 if dur_s <= 1.8 else (250.0 if dur_s <= 4.0 else 500.0)
    t_ms = tick_ms
    while t_ms < dur_s * 1000.0:
        x = sx0 + int(round((t_ms / (dur_s * 1000.0)) * (plot_w - 1)))
        draw.line([(x, sy0 + spec_h - 6), (x, sy0 + spec_h)], fill=(185, 195, 215))
        draw.text((x - 12, sy0 + spec_h + 3), f"{int(t_ms)}ms", fill=(165, 175, 195), font=font)
        t_ms += tick_ms

    # Optional sweep step markers.
    if markers_ms:
        for m_ms, label in markers_ms:
            x = sx0 + int(round((m_ms / max(dur_s * 1000.0, 1e-3)) * (plot_w - 1)))
            draw.line([(x, wy0), (x, sy0 + spec_h - 1)], fill=(120, 255, 160))
            draw.text((x + 3, sy0 + 4), label, fill=(150, 255, 180), font=font)

    # Footer summary stats.
    hnr = stats.get("hnr_db")
    hnr_str = f"{hnr:.1f}dB" if hnr is not None else "n/a"
    f0_med = stats.get("f0", {}).get("median_hz")
    f0_str = f"{f0_med:.1f}Hz" if f0_med is not None else "n/a"
    clicks = stats.get("clicks", {})
    footer = (
        f"peak={stats['peak']:.3f} ({stats['peak_dbfs']:.1f}dB) | "
        f"rms={stats['rms']:.3f} ({stats['rms_dbfs']:.1f}dB) | "
        f"F0={f0_str} | HNR={hnr_str} | "
        f"flat(2.5-8k)={stats['spectral_flatness_2p5_8k']:.3f} | "
        f"edge_dx={clicks.get('max_edge_dx', 0):.3f}/{clicks.get('max_interior_dx', 0):.3f}"
    )
    draw.text((left_margin, sy0 + spec_h + 22), footer, fill=(215, 222, 235), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))


def render_compare_png(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    fs: int,
    label_a: str,
    label_b: str,
    out_path: Path,
) -> None:
    mag_a, _, _ = compute_stft(samples_a, fs)
    mag_b, _, _ = compute_stft(samples_b, fs)
    frames = min(mag_a.shape[0], mag_b.shape[0])
    bins = min(mag_a.shape[1], mag_b.shape[1])

    db_a = 20.0 * np.log10(np.maximum(mag_a[:frames, :bins], 1e-6))
    db_b = 20.0 * np.log10(np.maximum(mag_b[:frames, :bins], 1e-6))
    db_diff = db_b - db_a

    left_margin = 58
    right_margin = 16
    panel_h = 190
    hdr_h = 22
    gap_h = 12
    plot_w = min(max(640, frames * 4), 1500)
    total_w = left_margin + plot_w + right_margin
    total_h = 3 * (hdr_h + panel_h) + 2 * gap_h + 16

    canvas = Image.new("RGB", (total_w, total_h), (14, 15, 22))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    inferno = make_inferno_lut()
    diverging = make_diverging_lut()
    nyq = 0.5 * fs

    panels = [
        (f"A: {label_a}", db_a, -80.0, 0.0, inferno),
        (f"B: {label_b}", db_b, -80.0, 0.0, inferno),
        ("Diff (B - A, dB | blue = quieter in B, red/yellow = louder in B, +-24 dB)", db_diff, -24.0, 24.0, diverging),
    ]

    y = 6
    for title, mat, vmin, vmax, lut in panels:
        draw.text((left_margin, y), title, fill=(230, 235, 245), font=font)
        y += hdr_h
        img = _build_spec_rgb(mat, plot_w, panel_h, vmin, vmax, lut)
        canvas.paste(img, (left_margin, y))
        draw.rectangle([left_margin, y, left_margin + plot_w - 1, y + panel_h - 1], outline=(70, 76, 98))
        for f in [1000.0, 2500.0, 4500.0, 7500.0]:
            if f < nyq:
                gy = y + panel_h - 1 - int(round((f / nyq) * (panel_h - 1)))
                draw.text((6, max(y, gy - 5)), f"{f / 1000.0:.1f}k", fill=(175, 185, 205), font=font)
        y += panel_h + gap_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))


def print_inspect_table(path: Path, stats: dict[str, Any]) -> None:
    print(f"=== {path} ===")
    print(
        f"  duration : {stats['duration_s']:.3f}s @ {stats['sample_rate']} Hz "
        f"(window {stats['window_ms'][0]:.1f}..{stats['window_ms'][1]:.1f} ms)"
    )
    print(
        f"  level    : peak={stats['peak']:.4f} ({stats['peak_dbfs']:+.1f} dBFS) | "
        f"rms={stats['rms']:.4f} ({stats['rms_dbfs']:+.1f} dBFS) | "
        f"crest={stats['crest_db']:.1f} dB | dc={stats['dc_offset']:+.5f} | clips={stats['clipped_samples']}"
    )
    f0 = stats["f0"]
    f0_line = (
        f"median={f0['median_hz']} Hz ({f0['min_hz']}..{f0['max_hz']} Hz, {f0['voiced_frames']} voiced frames)"
        if f0["median_hz"] is not None
        else "unvoiced / none"
    )
    hnr_str = f"{stats['hnr_db']:.2f} dB" if stats["hnr_db"] is not None else "n/a"
    print(f"  pitch/hnr: F0 {f0_line} | HNR={hnr_str}")
    print(
        f"  spectrum : centroid={stats['spectral_centroid_hz']:.1f} Hz | "
        f"flatness(all)={stats['spectral_flatness_all']:.4f} | "
        f"flatness(2.5-8k)={stats['spectral_flatness_2p5_8k']:.4f}"
    )
    bands = "  ".join(f"{k}={v:+.1f}dB" for k, v in stats["band_db"].items())
    print(f"  5-bands  : {bands}")
    c = stats["clicks"]
    print(
        f"  clicks   : max_edge_dx={c['max_edge_dx']:.4f} | max_interior_dx={c['max_interior_dx']:.4f} | "
        f"edge/interior={c['edge_to_interior_ratio']:.2f}x (subblock={c['subblock_samples']} smp)"
    )
    for j in c["top_jumps"][:3]:
        tag = " [EDGE]" if j["on_subblock_edge"] else ""
        print(f"             t={j['t_ms']:7.2f}ms  dx={j['dx']:.4f}{tag}")


def cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.wav)
    samples, fs = load_wav(path)
    stats = analyze_audio(samples, fs, args.window)
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print_inspect_table(path, stats)
    return 0


def cmd_spectrogram(args: argparse.Namespace) -> int:
    path = Path(args.wav)
    out = Path(args.out)
    samples, fs = load_wav(path)
    i0, i1 = parse_window_ms(args.window, fs, len(samples))
    seg = samples[i0:i1]
    stats = analyze_audio(seg, fs)
    render_spectrogram_png(seg, fs, out, title=args.title or str(path), stats=stats)
    print(f"wrote {out} ({stats['duration_s']:.2f}s @ {fs} Hz)")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    path_a, path_b = Path(args.wav_a), Path(args.wav_b)
    sa, fsa = load_wav(path_a)
    sb, fsb = load_wav(path_b)
    if fsa != fsb:
        print(f"error: sample rates differ ({fsa} vs {fsb})", file=sys.stderr)
        return 2
    st_a = analyze_audio(sa, fsa, args.window)
    st_b = analyze_audio(sb, fsb, args.window)

    print(f"=== Compare: A={path_a.name}  vs  B={path_b.name} ===")
    print(
        f"  RMS dBFS        : A={st_a['rms_dbfs']:+6.2f}  B={st_b['rms_dbfs']:+6.2f}  "
        f"(B-A = {st_b['rms_dbfs'] - st_a['rms_dbfs']:+.2f} dB)"
    )
    print(
        f"  Peak dBFS       : A={st_a['peak_dbfs']:+6.2f}  B={st_b['peak_dbfs']:+6.2f}  "
        f"(B-A = {st_b['peak_dbfs'] - st_a['peak_dbfs']:+.2f} dB)"
    )
    if st_a["hnr_db"] is not None and st_b["hnr_db"] is not None:
        print(
            f"  HNR dB          : A={st_a['hnr_db']:+6.2f}  B={st_b['hnr_db']:+6.2f}  "
            f"(B-A = {st_b['hnr_db'] - st_a['hnr_db']:+.2f} dB)"
        )
    print(
        f"  Centroid Hz     : A={st_a['spectral_centroid_hz']:6.1f}  B={st_b['spectral_centroid_hz']:6.1f}  "
        f"(B-A = {st_b['spectral_centroid_hz'] - st_a['spectral_centroid_hz']:+.1f} Hz)"
    )
    print(
        f"  Flatness 2.5-8k : A={st_a['spectral_flatness_2p5_8k']:6.4f}  B={st_b['spectral_flatness_2p5_8k']:6.4f}  "
        f"(B-A = {st_b['spectral_flatness_2p5_8k'] - st_a['spectral_flatness_2p5_8k']:+.4f})"
    )
    print("  5-Band Delta (B - A):")
    for lbl in BAND_LABELS:
        da, db_v = st_a["band_db"][lbl], st_b["band_db"][lbl]
        print(f"    {lbl:8s}: A={da:+6.1f} dB   B={db_v:+6.1f} dB   delta={db_v - da:+6.1f} dB")

    if args.out:
        i0a, i1a = parse_window_ms(args.window, fsa, len(sa))
        i0b, i1b = parse_window_ms(args.window, fsb, len(sb))
        render_compare_png(sa[i0a:i1a], sb[i0b:i1b], fsa, path_a.name, path_b.name, Path(args.out))
        print(f"wrote {args.out}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    values = [v.strip() for v in args.values.split(",") if v.strip()]
    if not values:
        print("error: --values must contain at least one comma-separated value", file=sys.stderr)
        return 2
    param_flag = args.param if args.param.startswith("-") else f"--{args.param}"

    repo_root = Path(__file__).resolve().parents[2]
    release_bin = repo_root / "target" / "release" / "ms_cli"
    base_cmd = (
        [str(release_bin)]
        if release_bin.is_file() and not args.rebuild
        else ["cargo", "run", "--release", "-q", "-p", "ms_cli", "--"]
    )
    extra = args.extra.split() if args.extra else []

    chunks: list[np.ndarray] = []
    markers: list[tuple[float, str]] = []
    fs_ref: int | None = None
    cursor_samples = 0

    if not args.phones and not args.text:
        print("error: sweep requires either --phones or --text", file=sys.stderr)
        return 2

    input_args: list[str] = []
    if args.text:
        input_args += ["--text", args.text]
        if args.lang:
            input_args += ["--lang", args.lang]
    else:
        input_args += ["--phones", args.phones]

    print(f"=== Parameter Sweep: {param_flag} in {values} ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_wav = Path(tmpdir) / "step.wav"
        for idx, val in enumerate(values):
            cmd = (
                base_cmd
                + input_args
                + ["--out", str(tmp_wav)]
                + extra
                + [param_flag, val]
            )
            res = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"error running ms_cli for {param_flag}={val}:\n{res.stderr}", file=sys.stderr)
                return res.returncode

            samples, fs = load_wav(tmp_wav)
            if fs_ref is None:
                fs_ref = fs
            elif fs != fs_ref:
                print(f"error: sample rate changed mid-sweep ({fs_ref} -> {fs})", file=sys.stderr)
                return 2

            stats = analyze_audio(samples, fs)
            hnr_s = f"{stats['hnr_db']:5.1f}dB" if stats["hnr_db"] is not None else "  n/a"
            print(
                f"  [{idx + 1}] {param_flag}={val:8s} | peak={stats['peak']:.3f} | "
                f"rms={stats['rms_dbfs']:+5.1f}dB | HNR={hnr_s} | "
                f"flat(2.5-8k)={stats['spectral_flatness_2p5_8k']:.3f} | "
                f"centroid={stats['spectral_centroid_hz']:6.0f}Hz"
            )

            if idx > 0:
                gap_samples = int(round(0.250 * fs))
                gap = np.zeros(gap_samples, dtype=np.float64)
                if args.beep:
                    pip_n = int(round(0.025 * fs))
                    t_pip = np.arange(pip_n) / fs
                    env = np.hanning(pip_n)
                    pip = 0.12 * env * np.sin(2.0 * math.pi * 1000.0 * t_pip)
                    start_pip = max(0, (gap_samples - pip_n) // 2)
                    gap[start_pip : start_pip + pip_n] = pip
                chunks.append(gap)
                cursor_samples += gap_samples

            markers.append((cursor_samples * 1000.0 / fs, f"{idx + 1}:{val}"))
            chunks.append(samples)
            cursor_samples += len(samples)

    assert fs_ref is not None
    combined = np.concatenate(chunks)
    out_wav = Path(args.out)
    save_wav_pcm16(out_wav, combined, fs_ref)
    print(f"wrote sweep WAV: {out_wav} ({len(combined) / fs_ref:.2f}s @ {fs_ref} Hz)")

    if args.png:
        out_png = Path(args.png)
        render_spectrogram_png(
            combined,
            fs_ref,
            out_png,
            title=f"Sweep {param_flag} = [{', '.join(values)}]",
            markers_ms=markers,
        )
        print(f"wrote sweep PNG: {out_png}")
    return 0


def _harmonic_trough_db(samples: np.ndarray, fs: int) -> tuple[float, float, float]:
    win = np.hanning(len(samples))
    nfft = 16384 if len(samples) < 16384 else 1 << int(np.ceil(np.log2(len(samples))))
    spec = np.abs(np.fft.rfft(samples * win, n=nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    mf0 = (freqs >= 120.0) & (freqs <= 500.0)
    f0 = float(freqs[mf0][int(np.argmax(spec[mf0]))]) if np.any(mf0) else 240.0
    peaks, troughs = [], []
    for h in range(4, 16):
        fh = h * f0
        if fh > 4500.0:
            break
        mp = (freqs >= fh - 25.0) & (freqs <= fh + 25.0)
        mt = (freqs >= fh + f0 * 0.35) & (freqs <= fh + f0 * 0.65)
        if np.any(mp) and np.any(mt):
            peaks.append(float(np.max(spec[mp])))
            troughs.append(float(np.mean(spec[mt])))
    hnr_db = 20.0 * math.log10((float(np.mean(peaks)) + 1e-12) / (float(np.mean(troughs)) + 1e-12)) if peaks else 0.0
    rms = float(np.sqrt(np.mean(samples ** 2))) + 1e-12
    crest_db = 20.0 * math.log10(float(np.max(np.abs(samples))) / rms)
    m_all = freqs <= 12000.0
    centroid = float(np.sum(freqs[m_all] * spec[m_all]) / (np.sum(spec[m_all]) + 1e-12))
    return hnr_db, crest_db, centroid


def cmd_match(args: argparse.Namespace) -> int:
    ref_x, ref_fs = load_wav(Path(args.ref_wav))
    syn_x, syn_fs = load_wav(Path(args.syn_wav))
    r0, r1 = parse_window_ms(args.ref_window, ref_fs, len(ref_x))
    s0, s1 = parse_window_ms(args.syn_window, syn_fs, len(syn_x))
    ref_seg = ref_x[r0:r1]
    syn_seg = syn_x[s0:s1]

    r_hnr, r_crest, r_cent = _harmonic_trough_db(ref_seg, ref_fs)
    s_hnr, s_crest, s_cent = _harmonic_trough_db(syn_seg, syn_fs)

    r_m = analyze_audio(ref_x, ref_fs, args.ref_window)
    s_m = analyze_audio(syn_x, syn_fs, args.syn_window)

    print(f"REF: {args.ref_wav} | SYNT: {args.syn_wav}")
    print(f"  harm/trough(1-4.5k): ref={r_hnr:5.1f} dB | synt={s_hnr:5.1f} dB | delta={s_hnr - r_hnr:+5.1f} dB")
    print(f"  centroid           : ref={r_cent:6.0f} Hz | synt={s_cent:6.0f} Hz | delta={s_cent - r_cent:+6.0f} Hz")
    print(f"  crest              : ref={r_crest:5.1f} dB | synt={s_crest:5.1f} dB | delta={s_crest - r_crest:+5.1f} dB")
    print(f"  flat(2.5-8k)       : ref={r_m['spectral_flatness_2p5_8k']:.4f} | synt={s_m['spectral_flatness_2p5_8k']:.4f}")
    bands = list(r_m["band_db"].keys())
    deltas = [f"{b}:{s_m['band_db'][b] - r_m['band_db'][b]:+5.1f}dB" for b in bands]
    print("  5-band delta       : " + "  ".join(deltas))
    return 0


def cmd_slice(args: argparse.Namespace) -> int:
    samples, fs = load_wav(Path(args.wav))
    i0 = max(0, min(len(samples), int(round(args.start_ms * fs / 1000.0))))
    i1 = max(i0, min(len(samples), int(round(args.end_ms * fs / 1000.0))))
    if i1 <= i0:
        print("error: empty slice range", file=sys.stderr)
        return 2
    out = Path(args.out)
    save_wav_pcm16(out, samples[i0:i1], fs)
    print(f"wrote {out} ({(i1 - i0) / fs:.3f}s, {args.start_ms:.1f}..{args.end_ms:.1f} ms)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audio_lab.py",
        description="Mechanical_Speak audio diagnostics, spectrograms, A/B compare, sweeps, and slicing.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Print acoustic metrics, 5-band energy, HNR, flatness, and click report.")
    p_ins.add_argument("wav", help="Input WAV path")
    p_ins.add_argument("--window", help="Optional time slice 'start_ms:end_ms'")
    p_ins.add_argument("--json", action="store_true", help="Emit JSON output")
    p_ins.set_defaults(func=cmd_inspect)

    p_sp = sub.add_parser("spectrogram", help="Render waveform + log-STFT spectrogram PNG.")
    p_sp.add_argument("wav", help="Input WAV path")
    p_sp.add_argument("--out", required=True, help="Output PNG path (keep inside artifacts/)")
    p_sp.add_argument("--window", help="Optional time slice 'start_ms:end_ms'")
    p_sp.add_argument("--title", help="Custom image title")
    p_sp.set_defaults(func=cmd_spectrogram)

    p_cmp = sub.add_parser("compare", help="Side-by-side acoustic delta and optional A/B/Diff spectrogram PNG.")
    p_cmp.add_argument("wav_a", help="Baseline WAV (A)")
    p_cmp.add_argument("wav_b", help="Candidate WAV (B)")
    p_cmp.add_argument("--window", help="Optional time slice 'start_ms:end_ms'")
    p_cmp.add_argument("--out", help="Optional stacked A / B / Diff PNG path")
    p_cmp.set_defaults(func=cmd_compare)

    p_sw = sub.add_parser("sweep", help="Render a concatenated ms_cli parameter sweep WAV (+ optional PNG).")
    p_sw.add_argument("--phones", help="X-SAMPA phone sequence passed to ms_cli")
    p_sw.add_argument("--text", help="UTF-8 text passed to ms_cli (alternative to --phones)")
    p_sw.add_argument("--lang", help="Language for --text (en | ja | es)")
    p_sw.add_argument("--param", required=True, help="ms_cli option name to sweep (e.g. breathiness, clarity, preset)")
    p_sw.add_argument("--values", required=True, help="Comma-separated values (e.g. 0.0,0.2,0.5,0.8)")
    p_sw.add_argument("--extra", default="", help="Extra ms_cli flags (e.g. '--preset soft --f0 260')")
    p_sw.add_argument("--out", required=True, help="Output combined WAV path (keep inside artifacts/)")
    p_sw.add_argument("--png", help="Optional combined spectrogram PNG path")
    p_sw.add_argument("--beep", action="store_true", help="Insert a soft 1 kHz pip between sweep steps")
    p_sw.add_argument("--rebuild", action="store_true", help="Force cargo run instead of cached target/release/ms_cli")
    p_sw.set_defaults(func=cmd_sweep)

    p_sl = sub.add_parser("slice", help="Extract a millisecond range from a WAV file.")
    p_sl.add_argument("wav", help="Input WAV path")
    p_sl.add_argument("--start-ms", type=float, required=True, help="Start time in ms")
    p_sl.add_argument("--end-ms", type=float, required=True, help="End time in ms")
    p_sl.add_argument("--out", required=True, help="Output WAV path")
    p_sl.set_defaults(func=cmd_slice)

    p_mt = sub.add_parser("match", help="Compare real reference vowel WAV vs synthesized vowel WAV.")
    p_mt.add_argument("ref_wav", help="Reference WAV path")
    p_mt.add_argument("syn_wav", help="Synthesized WAV path")
    p_mt.add_argument("--ref-window", help="Optional reference slice 'start_ms:end_ms'")
    p_mt.add_argument("--syn-window", help="Optional synthesized slice 'start_ms:end_ms'")
    p_mt.set_defaults(func=cmd_match)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
