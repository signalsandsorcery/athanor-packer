"""Synthetic multi-section stereo musical fixtures (100% synthetic test audio)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from athanor_packer.audio_io import TARGET_SR


def _chord_wave(t: np.ndarray, freqs: tuple[float, ...], amp: float, *, bright: bool = False) -> np.ndarray:
    left = np.zeros_like(t, dtype=np.float32)
    right = np.zeros_like(t, dtype=np.float32)
    for idx, f in enumerate(freqs):
        w = amp / (1.0 + 0.35 * idx)
        s1 = np.sin(2.0 * math.pi * f * t)
        if bright:
            # Add warm detuned saw-like harmonics across stereo field
            s_l = s1 + 0.45 * np.sin(2.0 * math.pi * (f * 2.002) * t) + 0.25 * np.sin(2.0 * math.pi * (f * 3.0) * t)
            s_r = np.sin(2.0 * math.pi * (f * 0.999) * t) + 0.45 * np.sin(2.0 * math.pi * (f * 1.998) * t) + 0.25 * np.sin(2.0 * math.pi * (f * 3.001) * t)
        else:
            s_l = s1
            s_r = np.sin(2.0 * math.pi * f * t + 0.15)
        left += (w * s_l).astype(np.float32)
        right += (w * s_r).astype(np.float32)
    return np.stack([left, right], axis=1)


def _drum_pattern(frames: int, bpm: float, *, hats: bool = True, level: float = 0.35) -> np.ndarray:
    rng = np.random.default_rng(12345)
    beat_f = int(round(60.0 * TARGET_SR / bpm))
    out = np.zeros((frames, 2), dtype=np.float32)

    # Kick on every beat (strongest on beat 1 of 4)
    kick_len = min(beat_f, int(0.14 * TARGET_SR))
    kt = np.arange(kick_len, dtype=np.float32) / float(TARGET_SR)
    # Pitch sweep 130 Hz -> 48 Hz
    k_phase = 2.0 * math.pi * (48.0 * kt + (82.0 / 18.0) * (1.0 - np.exp(-18.0 * kt)))
    kick = (np.sin(k_phase) * np.exp(-16.0 * kt)).astype(np.float32)

    # Snare on beats 2 & 4 (indices 1, 3 mod 4)
    sn_len = min(beat_f, int(0.11 * TARGET_SR))
    st = np.arange(sn_len, dtype=np.float32) / float(TARGET_SR)
    noise = rng.standard_normal(sn_len).astype(np.float32)
    snare = ((0.65 * noise + 0.35 * np.sin(2.0 * math.pi * 210.0 * st)) * np.exp(-24.0 * st)).astype(np.float32)

    # Hi-hat on 8th notes
    hat_len = min(beat_f // 2, int(0.04 * TARGET_SR))
    ht = np.arange(hat_len, dtype=np.float32) / float(TARGET_SR)
    h_noise = rng.standard_normal(hat_len).astype(np.float32)
    # High-frequency carrier modulation around 8.5 kHz
    hat = (h_noise * np.sin(2.0 * math.pi * 8500.0 * ht) * np.exp(-65.0 * ht)).astype(np.float32)

    beat_idx = 0
    for pos in range(0, frames, beat_f):
        accent = 1.25 if (beat_idx % 4 == 0) else 0.85
        end_k = min(frames, pos + kick_len)
        out[pos:end_k, 0] += level * accent * kick[: end_k - pos]
        out[pos:end_k, 1] += level * accent * kick[: end_k - pos]

        if beat_idx % 2 == 1:
            end_s = min(frames, pos + sn_len)
            out[pos:end_s, 0] += level * 0.85 * snare[: end_s - pos]
            out[pos:end_s, 1] += level * 0.85 * snare[: end_s - pos]

        if hats:
            for sub in (0, beat_f // 2):
                hp = pos + sub
                if hp < frames:
                    eh = min(frames, hp + hat_len)
                    out[hp:eh, 0] += level * 0.32 * hat[: eh - hp]
                    out[hp:eh, 1] += level * 0.28 * hat[: eh - hp]
        beat_idx += 1

    return out


def _vocal_lead(t: np.ndarray, notes_hz: tuple[float, ...], amp: float) -> np.ndarray:
    """Synthesize a center-panned vocal-formant lead melody (440-2600 Hz) with vibrato."""
    n = t.size
    seg_len = max(1, n // len(notes_hz))
    mono = np.zeros(n, dtype=np.float32)
    for idx, f0 in enumerate(notes_hz):
        i0 = idx * seg_len
        i1 = n if idx == len(notes_hz) - 1 else (idx + 1) * seg_len
        ts = t[i0:i1]
        vib = 1.0 + 0.008 * np.sin(2.0 * math.pi * 5.5 * ts)
        sig = (
            0.55 * np.sin(2.0 * math.pi * f0 * vib * ts)
            + 0.30 * np.sin(2.0 * math.pi * (2.0 * f0) * vib * ts)
            + 0.15 * np.sin(2.0 * math.pi * (3.0 * f0) * vib * ts)
        )
        # Smooth note envelope
        env = np.ones(i1 - i0, dtype=np.float32)
        fade = min(960, (i1 - i0) // 4)
        if fade > 1:
            env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        mono[i0:i1] = (amp * sig * env).astype(np.float32)
    return np.stack([mono, mono], axis=1)


def synthesize_four_section_song_48k() -> np.ndarray:
    """Create a 48-second (24-bar @ 120 BPM, 4/4, C minor) 4-section stereo song:
    - Intro  (0-8s,   4 bars): quiet C minor pad, no drums, no vocals
    - Verse  (8-24s,  8 bars): drums + C2 sub-bass + center vocal melody + gentle chords
    - Chorus (24-40s, 8 bars): loud bright Ab/G7/Cm supersaw chords + full drums/hats + sub-bass + high vocal lead
    - Outro  (40-48s, 4 bars): ambient C minor chord wash fading down
    """
    bpm = 120.0
    bar_frames = int(round((60.0 / bpm) * 4.0 * TARGET_SR))  # 96,000 frames = 2.0s

    # 1. Intro (4 bars = 8.0s)
    f_intro = 4 * bar_frames
    t_intro = np.arange(f_intro, dtype=np.float32) / float(TARGET_SR)
    intro = _chord_wave(t_intro, (261.63, 311.13, 392.00), amp=0.11, bright=False)

    # 2. Verse (8 bars = 16.0s)
    f_verse = 8 * bar_frames
    t_verse = np.arange(f_verse, dtype=np.float32) / float(TARGET_SR)
    verse_pad = _chord_wave(t_verse, (261.63, 311.13, 392.00), amp=0.13, bright=False)
    verse_bass = _chord_wave(t_verse, (65.41, 130.81), amp=0.20, bright=False)
    verse_drums = _drum_pattern(f_verse, bpm, hats=False, level=0.28)
    verse_vox = _vocal_lead(t_verse, (523.25, 587.33, 622.25, 587.33, 523.25, 466.16, 523.25, 392.00), amp=0.22)
    verse = verse_pad + verse_bass + verse_drums + verse_vox

    # 3. Chorus (8 bars = 16.0s)
    f_chorus = 8 * bar_frames
    t_chorus = np.arange(f_chorus, dtype=np.float32) / float(TARGET_SR)
    half = f_chorus // 2
    ch_part1 = _chord_wave(t_chorus[:half], (207.65, 261.63, 311.13, 415.30), amp=0.24, bright=True)  # Ab maj
    ch_part2 = _chord_wave(t_chorus[half:], (196.00, 246.94, 293.66, 349.23), amp=0.24, bright=True)  # G7
    chorus_chords = np.concatenate([ch_part1, ch_part2], axis=0)
    chorus_bass = np.concatenate(
        [
            _chord_wave(t_chorus[:half], (51.91, 103.83), amp=0.28, bright=False),
            _chord_wave(t_chorus[half:], (49.00, 98.00), amp=0.28, bright=False),
        ],
        axis=0,
    )
    chorus_drums = _drum_pattern(f_chorus, bpm, hats=True, level=0.42)
    chorus_vox = _vocal_lead(t_chorus, (783.99, 880.00, 932.33, 783.99, 698.46, 783.99, 932.33, 1046.50), amp=0.30)
    chorus = chorus_chords + chorus_bass + chorus_drums + chorus_vox

    # 4. Outro (4 bars = 8.0s)
    f_outro = 4 * bar_frames
    t_outro = np.arange(f_outro, dtype=np.float32) / float(TARGET_SR)
    fade_env = np.linspace(1.0, 0.08, f_outro, dtype=np.float32)[:, np.newaxis]
    outro = _chord_wave(t_outro, (130.81, 261.63, 311.13, 392.00), amp=0.14, bright=False) * fade_env

    song = np.concatenate([intro, verse, chorus, outro], axis=0)
    peak = float(np.max(np.abs(song)))
    if peak > 0.88:
        song = song * np.float32(0.88 / peak)
    return np.ascontiguousarray(song, dtype=np.float32)


@pytest.fixture(scope="session")
def synthetic_song_48k() -> np.ndarray:
    return synthesize_four_section_song_48k()
