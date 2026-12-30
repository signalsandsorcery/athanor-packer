"""Comprehensive permissive-licensed Music Information Retrieval (MIR) extractor.

Computes:
- Global & per-section ITU-R BS.1770-4 integrated LUFS, loudness range (LRA), and 4x oversampled true-peak dBTP.
- Tuning offset, Krumhansl-Schmuckler tonal center (`rootPitchClass`, `mode`, `label`), and Viterbi-smoothed
  bar-by-bar `chordTimeline` (`24` major/minor triads + `12` dominant-7th chords).
- Normalized `[0.0, 1.0]` Runepact expressive vectors (`energy`, `valence`, `density`, `tension`, `warmth`).
- Stem occupancy & transient telemetry (`vocalActivity` tick windows, `subBassOccupancy`, `drumTransientTicks`
  for `kick`, `snare`, `hat`, plus `pickupFrames` and `tailFrames`).
- Semantic `tags` compatible with `<minstrel-player>` `jumpToTag()`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import librosa
import numpy as np
from scipy import signal

from .audio_io import TARGET_SR
from .rhythm_and_sections import PPQ, TICK_SCALE, RhythmGrid, SectionSpan
from .stems import StemBundle

PITCH_CLASSES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

# Krumhansl-Kessler key profiles
_KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)

# ITU-R BS.1770-4 48 kHz K-weighting filter coefficients (matching sas-gateway bridge_level.py)
_K_STAGE1_B = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
_K_STAGE1_A = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
_K_STAGE2_B = np.array([1.0, -2.0, 1.0], dtype=np.float64)
_K_STAGE2_A = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)


@dataclass
class LoudnessMetrics:
    integrated_lufs: float
    short_term_max_lufs: float
    lra_lu: float
    true_peak_dbtp: float
    sample_peak_dbfs: float


@dataclass
class TonalCenter:
    root_pitch_class: int
    root_name: str
    mode: str
    label: str
    confidence: float
    tuning_cents: float


@dataclass
class ChordSpan:
    start_tick: int
    end_tick: int
    start_frame: int
    end_frame: int
    root_pitch_class: int
    quality: str
    symbol: str
    confidence: float


@dataclass
class SceneMir:
    scene_id: str
    display_name: str
    role: str
    start_frame: int
    end_frame: int
    duration_seconds: float
    bpm: int
    length_ticks: int
    tonal_center: TonalCenter
    loudness: LoudnessMetrics
    energy: float
    valence: float
    density: float
    tension: float
    warmth: float
    pickup_frames: int
    tail_frames: int
    vocal_activity_ratio: float
    sub_bass_occupancy: float
    vocal_windows_ticks: list[list[int]]
    drum_transient_ticks: dict[str, list[int]]
    chords: list[ChordSpan]
    tags: list[str]


@dataclass
class SongMirReport:
    bpm: float
    bpm_int: int
    milli_bpm: int
    meter: str
    beats_per_bar: int
    tonal_center: TonalCenter
    loudness: LoudnessMetrics
    stem_backend: str
    total_frames: int
    duration_seconds: float
    scenes: list[SceneMir]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure_bs1770_loudness(audio_48k: np.ndarray) -> LoudnessMetrics:
    """Compute ITU-R BS.1770-4 gated integrated LUFS, EBU R128 LRA, and 4x oversampled true peak dBTP."""
    arr = np.asarray(audio_48k, dtype=np.float64)
    if arr.shape[0] == 0:
        return LoudnessMetrics(-70.0, -70.0, 0.0, -120.0, -120.0)

    sample_peak = float(np.max(np.abs(arr)))
    sample_peak_db = 20.0 * math.log10(sample_peak) if sample_peak > 1e-12 else -120.0

    # 4x polyphase Kaiser oversampling for inter-sample true peak
    oversampled = signal.resample_poly(arr, up=4, down=1, axis=0, window=("kaiser", 8.0))
    tp = float(np.max(np.abs(oversampled)))
    tp_db = 20.0 * math.log10(tp) if tp > 1e-12 else -120.0

    # Apply 2-stage K-weighting IIR filter across both stereo channels
    y = signal.lfilter(_K_STAGE1_B, _K_STAGE1_A, arr, axis=0)
    y = signal.lfilter(_K_STAGE2_B, _K_STAGE2_A, y, axis=0)
    power_per_frame = np.sum(y * y, axis=1)  # G_L = G_R = 1.0

    # 400 ms gating blocks (19,200 frames) with 75% overlap (100 ms step = 4,800 frames)
    block_len = int(0.4 * TARGET_SR)
    step = int(0.1 * TARGET_SR)
    if power_per_frame.size < block_len:
        mean_p = float(np.mean(power_per_frame))
        lufs = -0.691 + 10.0 * math.log10(mean_p) if mean_p > 1e-14 else -70.0
        return LoudnessMetrics(
            integrated_lufs=round(max(-70.0, lufs), 2),
            short_term_max_lufs=round(max(-70.0, lufs), 2),
            lra_lu=0.0,
            true_peak_dbtp=round(tp_db, 2),
            sample_peak_dbfs=round(sample_peak_db, 2),
        )

    csum = np.concatenate([[0.0], np.cumsum(power_per_frame)])
    starts = np.arange(0, power_per_frame.size - block_len + 1, step)
    block_means = (csum[starts + block_len] - csum[starts]) / float(block_len)
    block_lufs = np.where(block_means > 1e-14, -0.691 + 10.0 * np.log10(np.maximum(block_means, 1e-14)), -120.0)

    # Absolute gate at -70 LUFS, then relative gate at -10 LU below ungated mean
    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        integrated = -70.0
    else:
        gamma_a = float(np.mean(block_means[abs_mask]))
        rel_thresh = (-0.691 + 10.0 * math.log10(max(gamma_a, 1e-14))) - 10.0
        rel_mask = abs_mask & (block_lufs > rel_thresh)
        gamma_r = float(np.mean(block_means[rel_mask])) if np.any(rel_mask) else gamma_a
        integrated = -0.691 + 10.0 * math.log10(max(gamma_r, 1e-14))

    # 3-second short-term blocks (144,000 frames) for short-term max & LRA
    st_len = min(power_per_frame.size, 3 * TARGET_SR)
    st_starts = np.arange(0, power_per_frame.size - st_len + 1, step)
    st_means = (csum[st_starts + st_len] - csum[st_starts]) / float(st_len)
    st_lufs = np.where(st_means > 1e-14, -0.691 + 10.0 * np.log10(np.maximum(st_means, 1e-14)), -120.0)
    st_max = float(np.max(st_lufs)) if st_lufs.size > 0 else integrated

    st_valid = st_lufs[st_lufs > -70.0]
    if st_valid.size >= 4:
        st_rel_floor = (-0.691 + 10.0 * math.log10(float(np.mean(st_means[st_lufs > -70.0])))) - 20.0
        st_gated = st_valid[st_valid >= st_rel_floor]
        lra = float(np.percentile(st_gated, 95) - np.percentile(st_gated, 10)) if st_gated.size >= 2 else 0.0
    else:
        lra = 0.0

    return LoudnessMetrics(
        integrated_lufs=round(max(-70.0, integrated), 2),
        short_term_max_lufs=round(max(-70.0, st_max), 2),
        lra_lu=round(max(0.0, lra), 2),
        true_peak_dbtp=round(tp_db, 2),
        sample_peak_dbfs=round(sample_peak_db, 2),
    )


def estimate_tonal_center(chroma_12_by_t: np.ndarray, tuning_cents: float = 0.0) -> TonalCenter:
    """Estimate musical key & mode via Krumhansl-Schmuckler correlation over 12-bin chroma."""
    if chroma_12_by_t.size == 0 or float(np.sum(chroma_12_by_t)) <= 1e-9:
        return TonalCenter(0, "C", "major", "C major", 0.0, round(tuning_cents, 1))

    vec = np.mean(chroma_12_by_t, axis=1).astype(np.float64)
    if np.std(vec) <= 1e-9:
        return TonalCenter(0, "C", "major", "C major", 0.0, round(tuning_cents, 1))
    vec_z = (vec - np.mean(vec)) / np.std(vec)

    maj_z = (_KK_MAJOR - np.mean(_KK_MAJOR)) / np.std(_KK_MAJOR)
    min_z = (_KK_MINOR - np.mean(_KK_MINOR)) / np.std(_KK_MINOR)

    best_r = -2.0
    best_root = 0
    best_mode = "major"
    for root in range(12):
        r_maj = float(np.dot(vec_z, np.roll(maj_z, root)) / 12.0)
        if r_maj > best_r:
            best_r = r_maj
            best_root = root
            best_mode = "major"
        r_min = float(np.dot(vec_z, np.roll(min_z, root)) / 12.0)
        if r_min > best_r:
            best_r = r_min
            best_root = root
            best_mode = "minor"

    conf = float(np.clip((best_r + 1.0) * 0.5, 0.0, 1.0))
    rname = PITCH_CLASSES[best_root]
    return TonalCenter(
        root_pitch_class=best_root,
        root_name=rname,
        mode=best_mode,
        label=f"{rname} {best_mode}",
        confidence=round(conf, 3),
        tuning_cents=round(tuning_cents, 1),
    )


def _build_chord_templates() -> tuple[np.ndarray, list[tuple[int, str, str]]]:
    """Build 36 normalized harmonic templates: 12 major, 12 minor, 12 dominant-7th chords."""
    templates: list[np.ndarray] = []
    meta: list[tuple[int, str, str]] = []
    qualities = (
        ("maj", "", (0, 4, 7), (1.0, 0.82, 0.90)),
        ("min", "m", (0, 3, 7), (1.0, 0.85, 0.90)),
        ("dom7", "7", (0, 4, 7, 10), (1.0, 0.78, 0.82, 0.68)),
    )
    for qual, suffix, intervals, weights in qualities:
        for root in range(12):
            t = np.full(12, 0.04, dtype=np.float64)
            for iv, w in zip(intervals, weights):
                t[(root + iv) % 12] = w
            t /= np.linalg.norm(t)
            templates.append(t)
            meta.append((root, qual, f"{PITCH_CLASSES[root]}{suffix}"))
    return np.vstack(templates), meta


_CHORD_TEMPLATES, _CHORD_META = _build_chord_templates()


def decode_bar_chords(
    chroma_12_by_t: np.ndarray,
    hop_48k: int,
    scene: SectionSpan,
    beats_per_bar: int,
) -> list[ChordSpan]:
    """Viterbi-smoothed bar-aligned chord recognition inside `scene`."""
    s_f, e_f = scene.start_frame, scene.end_frame
    n_frames = e_f - s_f
    if n_frames <= 0:
        return []

    # Bar boundaries local to scene
    dbs = sorted(set([0] + [d for d in scene.downbeat_frames_local if 480 <= d <= n_frames - 480] + [n_frames]))
    if len(dbs) < 2:
        bar_len = max(480, int(round((60.0 * TARGET_SR / scene.bpm) * beats_per_bar)))
        dbs = list(range(0, n_frames, bar_len)) + [n_frames]

    n_bars = len(dbs) - 1
    obs_scores = np.zeros((n_bars, len(_CHORD_META)), dtype=np.float64)
    for b in range(n_bars):
        h0 = min(chroma_12_by_t.shape[1] - 1, max(0, (s_f + dbs[b]) // hop_48k))
        h1 = min(chroma_12_by_t.shape[1], max(h0 + 1, (s_f + dbs[b + 1]) // hop_48k))
        c_bar = np.median(chroma_12_by_t[:, h0:h1], axis=1).astype(np.float64)
        norm = float(np.linalg.norm(c_bar))
        if norm > 1e-8:
            c_bar /= norm
            obs_scores[b] = _CHORD_TEMPLATES @ c_bar
        else:
            obs_scores[b] = 1.0 / len(_CHORD_META)

    # Viterbi dynamic programming with self-transition smoothness bonus
    n_states = len(_CHORD_META)
    stay_bonus = 0.08
    dp = np.zeros((n_bars, n_states), dtype=np.float64)
    back = np.zeros((n_bars, n_states), dtype=np.int32)
    dp[0] = obs_scores[0]
    for b in range(1, n_bars):
        prev = dp[b - 1][:, np.newaxis] + np.eye(n_states, dtype=np.float64) * stay_bonus
        best_prev = np.argmax(prev, axis=0)
        back[b] = best_prev
        dp[b] = obs_scores[b] + prev[best_prev, np.arange(n_states)]

    path = [0] * n_bars
    path[-1] = int(np.argmax(dp[-1]))
    for b in range(n_bars - 1, 0, -1):
        path[b - 1] = int(back[b, path[b]])

    # Coalesce adjacent bars sharing the exact same chord symbol
    spans: list[ChordSpan] = []
    for b, st in enumerate(path):
        root, qual, sym = _CHORD_META[st]
        conf = float(np.clip(obs_scores[b, st], 0.0, 1.0))
        bf0, bf1 = dbs[b], dbs[b + 1]
        t0 = int(round(bf0 * scene.bpm / float(TICK_SCALE)))
        t1 = scene.length_ticks if b == n_bars - 1 else int(round(bf1 * scene.bpm / float(TICK_SCALE)))
        t1 = max(t0 + 1, min(scene.length_ticks, t1))
        if spans and spans[-1].symbol == sym:
            prev_s = spans[-1]
            prev_s.end_tick = t1
            prev_s.end_frame = bf1
            prev_s.confidence = round(0.5 * (prev_s.confidence + conf), 3)
        else:
            spans.append(
                ChordSpan(
                    start_tick=t0,
                    end_tick=t1,
                    start_frame=bf0,
                    end_frame=bf1,
                    root_pitch_class=root,
                    quality=qual,
                    symbol=sym,
                    confidence=round(conf, 3),
                )
            )
    return spans


def _extract_drum_transient_ticks(drum_audio: np.ndarray, bpm: int, length_ticks: int) -> dict[str, list[int]]:
    """Detect band-separated kick (45-130 Hz), snare (180-2500 Hz), and hi-hat (5000-14000 Hz) transient ticks."""
    if drum_audio.shape[0] < 1024:
        return {"kick": [], "snare": [], "hat": []}
    mono = 0.5 * (drum_audio[:, 0] + drum_audio[:, 1])
    sr = TARGET_SR
    nyq = sr * 0.5
    hop = 256

    bands = {
        "kick": (45.0 / nyq, 135.0 / nyq),
        "snare": (180.0 / nyq, 2600.0 / nyq),
        "hat": (5200.0 / nyq, 14500.0 / nyq),
    }
    result: dict[str, list[int]] = {}
    for name, (lo, hi) in bands.items():
        sos = signal.butter(3, [lo, hi], btype="bandpass", output="sos")
        y_b = signal.sosfilt(sos, mono).astype(np.float32)
        if float(np.max(np.abs(y_b))) < 0.015:
            result[name] = []
            continue
        env = librosa.onset.onset_strength(y=y_b, sr=sr, hop_length=hop)
        onsets = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, backtrack=False, delta=0.22)
        frames = onsets * hop
        ticks = sorted(
            {
                min(length_ticks, max(0, int(round(int(f) * bpm / float(TICK_SCALE)))))
                for f in frames
            }
        )
        # Cap stored transient list to keep manifest.json compact
        result[name] = ticks[:256]
    return result


def _extract_vocal_windows_ticks(
    vocal_audio: np.ndarray,
    full_audio: np.ndarray,
    bpm: int,
    length_ticks: int,
) -> tuple[float, list[list[int]]]:
    """Compute vocal activity ratio `[0..1]` and tick-indexed `[startTick, endTick]` active windows."""
    n = vocal_audio.shape[0]
    if n < 2400:
        return 0.0, []
    win = TARGET_SR // 4  # 250 ms windows
    n_wins = n // win
    if n_wins == 0:
        return 0.0, []
    v_trimmed = vocal_audio[: n_wins * win].reshape(n_wins, win, 2)
    f_trimmed = full_audio[: n_wins * win].reshape(n_wins, win, 2)
    v_rms = np.sqrt(np.mean(v_trimmed ** 2, axis=(1, 2)))
    f_rms = np.sqrt(np.mean(f_trimmed ** 2, axis=(1, 2))) + 1e-7

    # Active when vocal stem exceeds -38 dBFS (~0.0126) and accounts for >= 16% of local RMS
    active = (v_rms > 0.0126) & ((v_rms / f_rms) >= 0.16)
    ratio = float(np.mean(active))

    windows: list[list[int]] = []
    in_run = False
    run_start = 0
    for idx, flag in enumerate(active):
        if flag and not in_run:
            in_run = True
            run_start = idx * win
        elif not flag and in_run:
            in_run = False
            run_end = idx * win
            t0 = min(length_ticks, int(round(run_start * bpm / float(TICK_SCALE))))
            t1 = min(length_ticks, max(t0 + 1, int(round(run_end * bpm / float(TICK_SCALE)))))
            windows.append([t0, t1])
    if in_run:
        t0 = min(length_ticks, int(round(run_start * bpm / float(TICK_SCALE))))
        windows.append([t0, length_ticks])

    return round(ratio, 3), windows[:64]


def extract_song_mir(
    audio_48k: np.ndarray,
    grid: RhythmGrid,
    sections: list[SectionSpan],
    stems: StemBundle | None = None,
) -> SongMirReport:
    """Extract global and per-section MIR metadata for an entire 48 kHz stereo song."""
    total_frames = int(audio_48k.shape[0])
    global_loudness = measure_bs1770_loudness(audio_48k)

    # Compute 24 kHz harmonic CQT chroma once across the song
    mono_24 = (0.5 * (audio_48k[:, 0] + audio_48k[:, 1]))[::2].astype(np.float32)
    hop_24 = 512
    hop_48 = hop_24 * 2
    try:
        tuning_bins = float(librosa.estimate_tuning(y=mono_24, sr=24_000))
    except Exception:
        tuning_bins = 0.0
    tuning_cents = tuning_bins * 100.0
    chroma = librosa.feature.chroma_cqt(y=mono_24, sr=24_000, hop_length=hop_24, tuning=tuning_bins)
    centroid = librosa.feature.spectral_centroid(y=mono_24, sr=24_000, hop_length=hop_24)[0]
    onset_env = librosa.onset.onset_strength(y=mono_24, sr=24_000, hop_length=hop_24)

    global_key = estimate_tonal_center(chroma, tuning_cents=tuning_cents)

    # Gather raw section loudness & spectral stats first so energy is calibrated across both absolute LUFS & song arc
    sec_louds: list[LoudnessMetrics] = []
    sec_centroids: list[float] = []
    sec_onset_rates: list[float] = []
    for sec in sections:
        s = min(sec.start_frame, total_frames - 1)
        e = min(max(s + 1, sec.end_frame), total_frames)
        sec_louds.append(measure_bs1770_loudness(audio_48k[s:e]))
        h0 = min(centroid.size - 1, s // hop_48)
        h1 = min(centroid.size, max(h0 + 1, e // hop_48))
        sec_centroids.append(float(np.mean(centroid[h0:h1])))
        sec_onset_rates.append(float(np.mean(onset_env[h0:h1])))

    lufs_vals = np.array([m.integrated_lufs for m in sec_louds], dtype=np.float64)
    lufs_max = float(np.max(lufs_vals)) if lufs_vals.size > 0 else -14.0
    lufs_min = float(np.min(lufs_vals)) if lufs_vals.size > 0 else -30.0
    lufs_span = max(6.0, lufs_max - lufs_min)
    max_onset = max(sec_onset_rates + [1e-6])

    scene_mirs: list[SceneMir] = []
    for idx, sec in enumerate(sections):
        s = min(sec.start_frame, total_frames - 1)
        e = min(max(s + 1, sec.end_frame), total_frames)
        seg = audio_48k[s:e]
        loud = sec_louds[idx]

        h0 = min(chroma.shape[1] - 1, s // hop_48)
        h1 = min(chroma.shape[1], max(h0 + 1, e // hop_48))
        sec_key = estimate_tonal_center(chroma[:, h0:h1], tuning_cents=tuning_cents)
        chords = decode_bar_chords(chroma, hop_48, sec, grid.beats_per_bar)

        # Expressive [0..1] vectors
        abs_loud_norm = float(np.clip((loud.integrated_lufs + 34.0) / 24.0, 0.0, 1.0))
        rel_loud_norm = float(np.clip((loud.integrated_lufs - lufs_min) / lufs_span, 0.0, 1.0))
        onset_norm = float(np.clip(sec_onset_rates[idx] / max_onset, 0.0, 1.0))
        bright_norm = float(np.clip((sec_centroids[idx] - 700.0) / 3500.0, 0.0, 1.0))

        energy = float(np.clip(0.38 * abs_loud_norm + 0.34 * rel_loud_norm + 0.18 * onset_norm + 0.10 * bright_norm, 0.0, 1.0))
        mode_bonus = 0.66 if sec_key.mode == "major" else 0.36
        tempo_mood = float(np.clip((grid.bpm - 70.0) / 95.0, 0.0, 1.0))
        valence = float(np.clip(0.50 * mode_bonus + 0.25 * tempo_mood + 0.25 * bright_norm, 0.0, 1.0))
        warmth = float(np.clip(1.0 - 0.75 * bright_norm, 0.05, 0.98))

        if stems is not None:
            st_slice = stems.slice_frames(s, e)
            voc_ratio, voc_windows = _extract_vocal_windows_ticks(st_slice.vocals, seg, sec.bpm, sec.length_ticks)
            drum_ticks = _extract_drum_transient_ticks(st_slice.drums, sec.bpm, sec.length_ticks)
            bass_rms = float(np.sqrt(np.mean(st_slice.bass ** 2)))
            full_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-7
            sub_occ = float(np.clip((bass_rms / full_rms) * 1.4, 0.0, 1.0))
            active_roles = sum(
                1
                for stem_arr in (st_slice.vocals, st_slice.drums, st_slice.bass, st_slice.other)
                if float(np.sqrt(np.mean(stem_arr ** 2))) / full_rms > 0.12
            )
            density = float(np.clip(0.55 * (active_roles / 4.0) + 0.45 * onset_norm, 0.0, 1.0))
        else:
            voc_ratio, voc_windows = 0.0, []
            drum_ticks = {"kick": [], "snare": [], "hat": []}
            sub_occ = round(0.4 * energy, 3)
            density = float(np.clip(0.5 * energy + 0.5 * onset_norm, 0.0, 1.0))

        # Harmonic tension from dominant-7th / minor prevalence + brightness
        dom_ratio = (
            sum(c.end_tick - c.start_tick for c in chords if c.quality == "dom7") / float(max(1, sec.length_ticks))
        )
        tension = float(np.clip(0.40 * energy + 0.35 * bright_norm + 0.25 * min(1.0, dom_ratio * 2.0), 0.0, 1.0))

        pickup_frames = int(sec.downbeat_frames_local[0]) if sec.downbeat_frames_local and sec.downbeat_frames_local[0] < TARGET_SR * 2 else 0
        tail_frames = 0
        if idx == len(sections) - 1 and seg.shape[0] > TARGET_SR:
            tail_rms = float(np.sqrt(np.mean(seg[-TARGET_SR // 2 :] ** 2)))
            head_rms = float(np.sqrt(np.mean(seg[: TARGET_SR // 2] ** 2))) + 1e-7
            if tail_rms < 0.35 * head_rms:
                tail_frames = min(TARGET_SR, seg.shape[0] // 4)

        tags = _build_semantic_tags(
            role=sec.role,
            energy=energy,
            valence=valence,
            vocal_ratio=voc_ratio,
            mode=sec_key.mode,
            bpm=sec.bpm,
        )

        scene_mirs.append(
            SceneMir(
                scene_id=sec.scene_id,
                display_name=sec.display_name,
                role=sec.role,
                start_frame=sec.start_frame,
                end_frame=sec.end_frame,
                duration_seconds=round(sec.duration_seconds, 4),
                bpm=sec.bpm,
                length_ticks=sec.length_ticks,
                tonal_center=sec_key,
                loudness=loud,
                energy=round(energy, 3),
                valence=round(valence, 3),
                density=round(density, 3),
                tension=round(tension, 3),
                warmth=round(warmth, 3),
                pickup_frames=pickup_frames,
                tail_frames=tail_frames,
                vocal_activity_ratio=voc_ratio,
                sub_bass_occupancy=round(sub_occ, 3),
                vocal_windows_ticks=voc_windows,
                drum_transient_ticks=drum_ticks,
                chords=chords,
                tags=tags,
            )
        )

    return SongMirReport(
        bpm=grid.bpm,
        bpm_int=grid.bpm_int,
        milli_bpm=grid.milli_bpm,
        meter=grid.meter,
        beats_per_bar=grid.beats_per_bar,
        tonal_center=global_key,
        loudness=global_loudness,
        stem_backend=stems.backend if stems is not None else "none",
        total_frames=total_frames,
        duration_seconds=round(total_frames / float(TARGET_SR), 4),
        scenes=scene_mirs,
    )


def _build_semantic_tags(
    *,
    role: str,
    energy: float,
    valence: float,
    vocal_ratio: float,
    mode: str,
    bpm: int,
) -> list[str]:
    """Produce game/player-friendly semantic cues for `<minstrel-player>` `jumpToTag()`."""
    tags: list[str] = [role]
    if energy >= 0.72:
        tags.extend(["high-energy", "intense"])
    elif energy <= 0.38:
        tags.extend(["low-energy", "calm"])
    else:
        tags.append("mid-energy")

    if vocal_ratio >= 0.22:
        tags.append("vocal")
    else:
        tags.append("instrumental")

    tags.append("bright" if valence >= 0.58 else ("moody" if mode == "minor" else "balanced"))
    if bpm >= 132:
        tags.append("uptempo")
    elif bpm <= 92:
        tags.append("downtempo")

    # Preserve insertion order, deduplicate
    seen: set[str] = set()
    out: list[str] = []
    for t in tags:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out
