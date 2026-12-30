"""Transition Synthesis Engine & Stay Seam Selector for `athanor-packer`.

Synthesizes all `(N + 1) * N` directed edges for an `N`-scene `.sasplay` v3 song:
1. Natural Linear Adjacency (`Scene i -> Scene i+1`):
   Uses a 960-frame (`trim = 480`) Bit-Exact Continuity Join (`concat(A[-480:], B[:480])`) so linear hands-off
   playback reproduces 100.000% of the artist's original master recording with zero skipped frames.
2. Silence Entrances & Exits (`Silence -> Scene i`, `Scene i -> Silence`):
   Clean 480-frame (10 ms) cosine/linear edge fades (`trim = 480`).
3. Non-Adjacent Interactive Jumps (`Scene i -> Scene j`, `j != i + 1`):
   - `stem-dj` (default): 4-stem choreography (vocal-clash prevention, beat-1 sub-bass swap, stereo phase-coherent
     WSOLA tempo lock, and MIR Δenergy treatments: HPF resonant riser, dub-delay + 8-line Hadamard FDN reverb wash,
     or bar-aligned DJ stem blend).
   - `fast`: Zero-weight beat-aligned equal-power + RBJ filter-sweep crossfades.
   - `stable-audio-3` / `ace-step` / `webhook`: Generative AI bridge inpainting on top-K hero jump edges
     (bar-exact splice with 10 ms equal-power edges + `provenance.json` record), with `stem-dj` on remaining edges.
4. ITU-R BS.1770-4 Bridge Level & True-Peak Guard + trim-safe `Stay` repeat window.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy import signal

from .audio_io import CHANNELS, TARGET_SR, float32_to_pcm16_interleaved
from .mir import SceneMir, SongMirReport, measure_bs1770_loudness
from .providers import (
    AceStepProvider,
    GeneratedBridgeResult,
    StableAudio3Provider,
    TransitionProvider,
    WebhookTransitionProvider,
)
from .rhythm_and_sections import SectionSpan
from .stems import StemBundle

FADE_FRAMES = 480  # 10 ms standard edge fade
QUIET_FRAMES = 96  # 2 ms Stay endpoint zero dip
MAX_JOIN_FRAMES = 480_000  # 10.0s (< 499,999 format cap)


@dataclass
class SynthesizedJoin:
    """One directed join between two scenes (or Silence `None`) ready for `.sasplay` v3 packaging."""

    from_idx: int | None
    to_idx: int | None
    pcm16_interleaved: np.ndarray  # 1D int16 of length `frames * 2`
    trim_frames: int
    join_kind: str  # "continuity" | "entrance" | "exit" | "stem-dj-riser" | "stem-dj-wash" | "stem-dj-blend" | "ai-bridge" | "fast-fade"
    provenance: dict[str, Any] | None = None

    @property
    def frames(self) -> int:
        return int(self.pcm16_interleaved.size // CHANNELS)


@dataclass
class StaySelection:
    """Selected `Stay` repeat region satisfying all incoming/outgoing join trim margins and silent endpoints."""

    occurrence_place: int
    scene_idx: int
    start_frame: int
    end_frame: int


# ---------------------------------------------------------------------------
# Clean-Room Musical DSP Primitives (WSOLA, RBJ Filter Sweep, Dub Delay, 8-FDN)
# ---------------------------------------------------------------------------


def wsola_stretch_stereo(audio: np.ndarray, target_frames: int) -> np.ndarray:
    """Phase-coherent stereo WSOLA time-stretcher (pitch preserved, stereo image locked)."""
    src = np.asarray(audio, dtype=np.float32)
    in_frames = src.shape[0]
    if target_frames <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    if abs(in_frames - target_frames) <= 8 or in_frames < 2048:
        # Micro-resample or return as-is when difference is negligible
        if in_frames == target_frames:
            return src.copy()
        idx = np.linspace(0.0, max(0, in_frames - 1), target_frames)
        i0 = np.floor(idx).astype(np.int64)
        i1 = np.minimum(in_frames - 1, i0 + 1)
        frac = (idx - i0)[:, np.newaxis].astype(np.float32)
        return (src[i0] * (1.0 - frac) + src[i1] * frac).astype(np.float32)

    win_len = 1920  # 40 ms @ 48 kHz
    syn_hop = win_len // 2
    search_tol = 480  # +-10 ms pitch-period search
    window = np.hanning(win_len).astype(np.float32)[:, np.newaxis]

    out = np.zeros((target_frames + win_len, 2), dtype=np.float32)
    norm = np.zeros((target_frames + win_len, 1), dtype=np.float32)
    padded_src = np.pad(src, ((0, win_len + search_tol * 2), (0, 0)), mode="constant")

    rate = (in_frames - win_len) / float(max(1, target_frames - win_len))
    out_pos = 0
    natural_next_in = 0

    while out_pos < target_frames:
        ideal_in = int(round(out_pos * rate))
        if out_pos == 0:
            chosen_in = 0
        else:
            lo = max(0, ideal_in - search_tol)
            hi = min(in_frames - 1, ideal_in + search_tol)
            if hi <= lo or natural_next_in + syn_hop >= padded_src.shape[0]:
                chosen_in = max(0, min(in_frames - 1, ideal_in))
            else:
                ref = np.mean(padded_src[natural_next_in : natural_next_in + syn_hop], axis=1)
                ref_norm = float(np.linalg.norm(ref))
                if ref_norm < 1e-5:
                    chosen_in = ideal_in
                else:
                    # Coarse-to-fine stride correlation (step 4, then +-4) for speed
                    best_corr = -1e18
                    best_off = ideal_in
                    for cand in range(lo, hi + 1, 4):
                        seg = np.mean(padded_src[cand : cand + syn_hop], axis=1)
                        c = float(np.dot(ref, seg)) / (float(np.linalg.norm(seg)) + 1e-6)
                        if c > best_corr:
                            best_corr = c
                            best_off = cand
                    for cand in range(max(lo, best_off - 3), min(hi, best_off + 3) + 1):
                        seg = np.mean(padded_src[cand : cand + syn_hop], axis=1)
                        c = float(np.dot(ref, seg)) / (float(np.linalg.norm(seg)) + 1e-6)
                        if c > best_corr:
                            best_corr = c
                            best_off = cand
                    chosen_in = best_off

        grain = padded_src[chosen_in : chosen_in + win_len] * window
        out[out_pos : out_pos + win_len] += grain
        norm[out_pos : out_pos + win_len] += window
        natural_next_in = chosen_in + syn_hop
        out_pos += syn_hop

    valid = out[:target_frames] / np.maximum(norm[:target_frames], 1e-4)
    return np.ascontiguousarray(valid, dtype=np.float32)


def _rbj_biquad_sos(kind: str, cutoff_hz: float, q: float = 0.85, sr: int = TARGET_SR) -> np.ndarray:
    """Compute a single RBJ Audio-EQ-Cookbook second-order section `[b0, b1, b2, 1, a1, a2]`."""
    f0 = float(np.clip(cutoff_hz, 25.0, sr * 0.46))
    w0 = 2.0 * math.pi * f0 / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(0.2, q))

    if kind == "highpass":
        b0 = (1.0 + cos_w0) * 0.5
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) * 0.5
    else:  # lowpass
        b0 = (1.0 - cos_w0) * 0.5
        b1 = 1.0 - cos_w0
        b2 = (1.0 - cos_w0) * 0.5

    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def apply_filter_sweep(
    audio: np.ndarray,
    *,
    kind: str,
    start_hz: float,
    end_hz: float,
    q: float = 0.95,
) -> np.ndarray:
    """Apply smooth exponential cutoff sweep (`highpass` or `lowpass`) across `audio` preserving filter state."""
    arr = np.asarray(audio, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return np.zeros_like(audio, dtype=np.float32)

    step = 256  # 5.3 ms smooth sub-block updates
    out = np.zeros_like(arr)
    zi = np.zeros((1, 2, 2), dtype=np.float64)
    n_blocks = max(1, (n + step - 1) // step)

    for b in range(n_blocks):
        i0 = b * step
        i1 = min(n, i0 + step)
        t = b / float(max(1, n_blocks - 1))
        fc = start_hz * ((end_hz / max(1.0, start_hz)) ** t)
        sos = _rbj_biquad_sos(kind, fc, q=q)
        if b == 0:
            zi = signal.sosfilt_zi(sos)[:, :, np.newaxis] * arr[0:1, :]
        out[i0:i1], zi = signal.sosfilt(sos, arr[i0:i1], axis=0, zi=zi)

    return np.ascontiguousarray(out, dtype=np.float32)


def apply_dub_delay_throw(audio: np.ndarray, bpm: int, *, wet: float = 0.34, feedback: float = 0.42) -> np.ndarray:
    """Apply a warm bandpass-filtered tempo-synced dotted-eighth stereo dub delay throw."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n < 1024:
        return arr.copy()

    # Dotted-eighth note delay = 0.75 beats
    delay_frames = max(480, int(round(0.75 * 60.0 * TARGET_SR / float(max(40, min(240, bpm))))))
    # Warm tape bandpass (240 Hz - 3,400 Hz)
    nyq = TARGET_SR * 0.5
    sos_bp = signal.butter(2, [240.0 / nyq, 3400.0 / nyq], btype="bandpass", output="sos")
    filtered_src = signal.sosfilt(sos_bp, arr, axis=0).astype(np.float32)

    wet_buf = np.zeros_like(arr)
    gain = 1.0
    tap = 1
    while tap * delay_frames < n and gain > 0.03:
        off = tap * delay_frames
        span = n - off
        # Subtle stereo ping-pong swap on alternating taps
        src_slice = filtered_src[:span, ::-1] if (tap % 2 == 1) else filtered_src[:span]
        wet_buf[off:] += src_slice * np.float32(gain)
        gain *= feedback
        tap += 1

    return np.ascontiguousarray(arr + wet * wet_buf, dtype=np.float32)


def apply_fdn_reverb_wash(audio: np.ndarray, *, wet: float = 0.32, decay: float = 0.80) -> np.ndarray:
    """8-line prime-length Hadamard Feedback Delay Network (FDN) reverb wash for smooth energy drops."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n < 1024:
        return arr.copy()

    # Co-prime delay lengths (~23 ms to ~67 ms @ 48 kHz)
    delays = (1103, 1361, 1627, 1949, 2269, 2593, 2909, 3229)
    # 8x8 normalized orthogonal Hadamard feedback matrix
    h2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32)
    h4 = np.kron(h2, h2)
    h8 = (np.kron(h4, h2) / math.sqrt(8.0)) * np.float32(decay)

    # Low-pass pre-filter on reverb send so wash stays warm & non-sibilant
    sos_lp = signal.butter(2, 4800.0 / (TARGET_SR * 0.5), btype="lowpass", output="sos")
    send = signal.sosfilt(sos_lp, arr, axis=0).astype(np.float32)

    # Block-vectorized FDN simulation (chunk size = min_delay = 1103 frames -> fast in NumPy!)
    min_d = min(delays)
    max_d = max(delays)
    lines = np.zeros((8, n + max_d + min_d), dtype=np.float32)
    for k in range(8):
        ch = k & 1
        lines[k, delays[k] : delays[k] + n] += send[:, ch] * np.float32(0.35)

    pos = 0
    while pos < n:
        blk = min(min_d, n - pos)
        cur = lines[:, pos : pos + blk]  # (8, blk)
        mixed = h8 @ cur  # (8, blk)
        # Simple 1-pole damping via adjacent sample average
        if blk > 1:
            mixed[:, 1:] = 0.72 * mixed[:, 1:] + 0.28 * mixed[:, :-1]
        for k, d in enumerate(delays):
            lines[k, pos + d : pos + d + blk] += mixed[k]
        pos += blk

    wet_l = np.sum(lines[0::2, :n], axis=0) * np.float32(0.5)
    wet_r = np.sum(lines[1::2, :n], axis=0) * np.float32(0.5)
    wet_st = np.stack([wet_l, wet_r], axis=1)
    return np.ascontiguousarray(arr * np.float32(1.0 - 0.22 * wet) + wet_st * np.float32(wet), dtype=np.float32)


# ---------------------------------------------------------------------------
# Equal-Power Curves, Seam De-Clicking & BS.1770 Loudness Guard
# ---------------------------------------------------------------------------


def equal_power_crossfade_f32(tail: np.ndarray, head: np.ndarray) -> np.ndarray:
    """Equal-power (`cos`/`sin`) stereo float32 crossfade over matching-length arrays."""
    n = min(tail.shape[0], head.shape[0])
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    phase = np.linspace(0.0, 0.5 * math.pi, n, dtype=np.float32)[:, np.newaxis]
    return np.ascontiguousarray(tail[:n] * np.cos(phase) + head[:n] * np.sin(phase), dtype=np.float32)


def linear_silence_fade_f32(clip: np.ndarray, *, entrance: bool) -> np.ndarray:
    """Linear fade from/to exact digital zero at Silence boundaries (matches `stream_reference.py`)."""
    n = clip.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, np.newaxis]
    if not entrance:
        ramp = 1.0 - ramp
    return np.ascontiguousarray(clip * ramp, dtype=np.float32)


def pin_seam_boundaries_f32(
    join_audio: np.ndarray,
    outgoing_boundary_sample: np.ndarray | None,
    incoming_boundary_sample: np.ndarray | None,
    blend_frames: int = 96,
) -> np.ndarray:
    """Micro-blend join start/end (2 ms = 96 frames) into exact neighboring scene boundary samples so cuts never click."""
    out = join_audio.copy()
    n = out.shape[0]
    k = min(blend_frames, n // 4)
    if k < 2:
        return out
    if outgoing_boundary_sample is not None:
        # Ramp out[0] smoothly from outgoing_boundary_sample
        w = np.linspace(0.0, 1.0, k, dtype=np.float32)[:, np.newaxis]
        out[:k] = outgoing_boundary_sample[np.newaxis, :] * (1.0 - w) + out[:k] * w
    if incoming_boundary_sample is not None:
        w = np.linspace(0.0, 1.0, k, dtype=np.float32)[:, np.newaxis]
        out[-k:] = out[-k:] * (1.0 - w) + incoming_boundary_sample[np.newaxis, :] * w
    return out


def guard_join_loudness(
    join_audio: np.ndarray,
    from_context: np.ndarray | None,
    to_context: np.ndarray | None,
    *,
    is_riser_or_sweep: bool = False,
) -> np.ndarray:
    """Enforce `bridge_level.py` BS.1770-4 loudness rule (attenuate if > 1 LU hotter than both sides) + true-peak cap."""
    out = join_audio.copy()
    if out.shape[0] < 480:
        return out

    join_metrics = measure_bs1770_loudness(out)
    side_peaks: list[float] = [-1.0]
    side_lufs: list[float] = []

    for ctx in (from_context, to_context):
        if ctx is not None and ctx.shape[0] >= 4800:
            m = measure_bs1770_loudness(ctx)
            side_peaks.append(m.true_peak_dbtp)
            if m.integrated_lufs > -68.0:
                side_lufs.append(m.integrated_lufs)

    if not is_riser_or_sweep and len(side_lufs) == 2 and out.shape[0] >= TARGET_SR:
        d_in = join_metrics.integrated_lufs - side_lufs[0]
        d_out = join_metrics.integrated_lufs - side_lufs[1]
        if d_in > 1.0 and d_out > 1.0:
            gain_db = -0.5 * (d_in + d_out)
            out *= np.float32(10.0 ** (gain_db / 20.0))
            join_metrics = measure_bs1770_loudness(out)

    ceiling_dbtp = max(side_peaks)
    if join_metrics.true_peak_dbtp > ceiling_dbtp:
        atten_db = ceiling_dbtp - join_metrics.true_peak_dbtp - 0.15
        out *= np.float32(10.0 ** (atten_db / 20.0))

    return np.clip(out, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Stem-Aware DJ Transition Synthesizer & Stay Window Selector
# ---------------------------------------------------------------------------


def synthesize_stem_dj_join(
    *,
    scene_a_audio: np.ndarray,
    scene_b_audio: np.ndarray,
    stems_a: StemBundle,
    stems_b: StemBundle,
    mir_a: SceneMir,
    mir_b: SceneMir,
    overlap_frames: int,
) -> tuple[np.ndarray, str]:
    """Choreograph a 4-stem DJ transition of `overlap_frames` (`trim = overlap_frames`)."""
    L = overlap_frames
    # Slice outgoing tail of A and incoming head of B
    v_a, d_a, b_a, o_a = (
        stems_a.vocals[-L:].copy(),
        stems_a.drums[-L:].copy(),
        stems_a.bass[-L:].copy(),
        stems_a.other[-L:].copy(),
    )
    v_b, d_b, b_b, o_b = (
        stems_b.vocals[:L].copy(),
        stems_b.drums[:L].copy(),
        stems_b.bass[:L].copy(),
        stems_b.other[:L].copy(),
    )

    # 0. Optional WSOLA tempo alignment when local BPM differs across sections
    if abs(mir_a.bpm - mir_b.bpm) >= 2 and L >= 4800:
        ratio = mir_a.bpm / float(mir_b.bpm)
        src_a_len = min(stems_a.frames, max(480, int(round(L * ratio))))
        v_a = wsola_stretch_stereo(stems_a.vocals[-src_a_len:], L)
        d_a = wsola_stretch_stereo(stems_a.drums[-src_a_len:], L)
        b_a = wsola_stretch_stereo(stems_a.bass[-src_a_len:], L)
        o_a = wsola_stretch_stereo(stems_a.other[-src_a_len:], L)

    t = np.linspace(0.0, 1.0, L, dtype=np.float32)[:, np.newaxis]

    # 1. VOCAL CLASH GUARD: Never let two active vocal lines sing simultaneously!
    rms_va = float(np.sqrt(np.mean(v_a ** 2)))
    rms_vb = float(np.sqrt(np.mean(v_b ** 2)))
    both_vocals_active = rms_va > 0.012 and rms_vb > 0.012
    if both_vocals_active:
        # Fade A's vocals out completely by 45% of the bar (with subtle dub echo) and keep B's vocals silent until 52%
        va_thrown = apply_dub_delay_throw(v_a, mir_a.bpm, wet=0.24, feedback=0.32)
        env_va = np.clip(1.0 - (t / 0.45), 0.0, 1.0)
        env_va = np.cos((1.0 - env_va) * 0.5 * math.pi).astype(np.float32)
        env_vb = np.clip((t - 0.52) / 0.48, 0.0, 1.0)
        env_vb = np.sin(env_vb * 0.5 * math.pi).astype(np.float32)
        voc_mix = va_thrown * env_va + v_b * env_vb
    else:
        voc_mix = equal_power_crossfade_f32(v_a, v_b)

    # 2. BEAT-1 / MID-BAR SUB-BASS SWAP: Avoid low-end phase/key clash
    swap_pt = L // 2
    swap_fade = min(720, max(96, L // 12))  # ~15 ms zero-mud bass swap
    b_b_hp = apply_filter_sweep(b_b, kind="highpass", start_hz=210.0, end_hz=32.0, q=0.707)
    env_ba = np.ones((L, 1), dtype=np.float32)
    env_bb = np.zeros((L, 1), dtype=np.float32)
    s0 = max(0, swap_pt - swap_fade // 2)
    s1 = min(L, s0 + swap_fade)
    sw_phase = np.linspace(0.0, 0.5 * math.pi, max(1, s1 - s0), dtype=np.float32)[:, np.newaxis]
    env_ba[s0:s1] = np.cos(sw_phase)
    env_ba[s1:] = 0.0
    env_bb[:s0] = 0.25  # light high-passed bass presence before swap
    env_bb[s0:s1] = 0.25 * np.cos(sw_phase) + np.sin(sw_phase)
    env_bb[s1:] = 1.0
    bass_mix = b_a * env_ba + np.where(t < (s0 / float(max(1, L))), b_b_hp, b_b) * env_bb

    # 3. ENERGY-DRIVEN DRUM & HARMONY TREATMENT
    delta_e = mir_b.energy - mir_a.energy
    if delta_e > 0.18 and L >= TARGET_SR // 2:
        # Build-up / High-Pass Filter Riser into higher-energy Chorus/Drop
        kind = "stem-dj-riser"
        swept_a = apply_filter_sweep(d_a + o_a, kind="highpass", start_hz=45.0, end_hz=1900.0, q=1.15)
        harm_drum_mix = equal_power_crossfade_f32(swept_a, d_b + o_b)
    elif delta_e < -0.18 and L >= TARGET_SR // 2:
        # Dub Delay + 8-Line FDN Reverb Wash into lower-energy Verse/Breakdown/Intro
        kind = "stem-dj-wash"
        washed_oa = apply_fdn_reverb_wash(apply_dub_delay_throw(o_a, mir_a.bpm, wet=0.30), wet=0.36, decay=0.82)
        swept_da = apply_filter_sweep(d_a, kind="lowpass", start_hz=15000.0, end_hz=420.0, q=0.8)
        harm_drum_mix = equal_power_crossfade_f32(washed_oa + swept_da, o_b + d_b)
    else:
        kind = "stem-dj-blend"
        harm_drum_mix = equal_power_crossfade_f32(d_a + o_a, d_b + o_b)

    combined = voc_mix + bass_mix + harm_drum_mix
    # Pin outer 2 ms edges strictly to Scene A[end-L-1] and Scene B[L] so joins are 100% click-free!
    out_sample = scene_a_audio[-L - 1] if scene_a_audio.shape[0] > L else None
    in_sample = scene_b_audio[L] if scene_b_audio.shape[0] > L else None
    combined = pin_seam_boundaries_f32(combined, out_sample, in_sample, blend_frames=96)
    combined = guard_join_loudness(
        combined,
        scene_a_audio[max(0, scene_a_audio.shape[0] - 3 * TARGET_SR) :],
        scene_b_audio[: min(scene_b_audio.shape[0], 3 * TARGET_SR)],
        is_riser_or_sweep=(kind == "stem-dj-riser"),
    )
    return combined, kind


def quiet_ends_f32_and_pcm16(scene_pcm16: np.ndarray, start_frame: int, end_frame: int) -> None:
    """In-place 2 ms (`QUIET_FRAMES = 96`) linear dip to exact `[0, 0]` at `start_frame` and `end_frame - 1`."""
    frames = scene_pcm16.size // CHANNELS
    for middle in (start_frame, max(0, end_frame - 1)):
        lo = max(0, middle - QUIET_FRAMES)
        hi = min(frames - 1, middle + QUIET_FRAMES)
        for f in range(lo, hi + 1):
            far = abs(f - middle)
            scene_pcm16[f * 2] = int(int(scene_pcm16[f * 2]) * far // QUIET_FRAMES)
            scene_pcm16[f * 2 + 1] = int(int(scene_pcm16[f * 2 + 1]) * far // QUIET_FRAMES)


def select_stay_window(
    scene_pcms: list[np.ndarray],
    sections: list[SectionSpan],
    mir: SongMirReport,
    order: list[int],
    max_trim_per_scene: list[int],
) -> StaySelection:
    """Choose the most musical `Stay` repeat bar window guaranteed to lie strictly inside audible trim margins."""
    # Prefer Chorus / Groove scenes with ample headroom
    ranked_places = sorted(
        range(len(order)),
        key=lambda place: (
            1 if sections[order[place]].role in {"chorus", "drop", "verse"} else 0,
            mir.scenes[order[place]].energy,
            sections[order[place]].frames,
        ),
        reverse=True,
    )

    for place in ranked_places:
        s_idx = order[place]
        pcm = scene_pcms[s_idx]
        frames = pcm.size // CHANNELS
        margin = max(FADE_FRAMES, max_trim_per_scene[s_idx]) + QUIET_FRAMES + 48
        start_min = margin
        end_max = frames - margin
        if end_max <= start_min + FADE_FRAMES:
            continue

        bpm = max(1, min(999, sections[s_idx].bpm))
        beat = max(FADE_FRAMES, (TARGET_SR * 60) // bpm)
        bar = beat * mir.beats_per_bar
        avail = end_max - start_min
        # Pick 2-4 bars (or 1 bar / 1 beat on short fixtures) so Stay feels tight and musical
        if avail >= 4 * bar:
            span = 4 * bar
        elif avail >= 2 * bar:
            span = 2 * bar
        elif avail >= bar:
            span = bar
        elif avail >= beat:
            span = (avail // beat) * beat
        else:
            span = avail

        step = max(64, min(2048, beat // 8))
        abs_mono = np.abs(pcm[0::2].astype(np.int64)) + np.abs(pcm[1::2].astype(np.int64))
        csum = np.concatenate([[0], np.cumsum(abs_mono)])

        def _seam_cost(center: int) -> int:
            lo = max(0, center - QUIET_FRAMES)
            hi = min(frames, center + QUIET_FRAMES + 1)
            return int(csum[hi] - csum[lo])

        best_cost: int | None = None
        best_range = (start_min, start_min + span)
        pos = start_min
        while pos + span <= end_max:
            c = _seam_cost(pos) + _seam_cost(pos + span - 1)
            if best_cost is None or c < best_cost:
                best_cost = c
                best_range = (pos, pos + span)
            pos += step

        return StaySelection(
            occurrence_place=place,
            scene_idx=s_idx,
            start_frame=best_range[0],
            end_frame=best_range[1],
        )

    # Ultimate fallback on ultra-short 1-scene micro-fixtures
    s_idx = order[0]
    frames = scene_pcms[s_idx].size // CHANNELS
    s0 = min(frames - 2, FADE_FRAMES + QUIET_FRAMES)
    s1 = max(s0 + 2, frames - FADE_FRAMES - QUIET_FRAMES)
    return StaySelection(occurrence_place=0, scene_idx=s_idx, start_frame=s0, end_frame=s1)


def _priority_non_adjacent_pairs(
    sections: list[SectionSpan],
    mir: SongMirReport,
    max_rich_edges: int = 24,
    max_ai_edges: int = 10,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Rank non-adjacent scene pairs `(i, j)` (`j != i + 1`, `j != i`) by musical traversal likelihood."""
    n = len(sections)
    scored: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(n):
            if i == j or j == i + 1:
                continue
            score = 0.0
            # High value: wrap-around loop (last -> first / first verse)
            if i == n - 1 and j in {0, 1}:
                score += 5.0
            # High value: chorus -> earlier verse/chorus reprise, or verse -> any chorus
            if sections[j].role == "chorus":
                score += 3.2
            if sections[i].role == "chorus" and sections[j].role in {"verse", "bridge", "breakdown"}:
                score += 2.8
            # Closer structural jumps and matching-key jumps
            score += max(0.0, 1.5 - 0.15 * abs(i - j))
            if mir.scenes[i].tonal_center.root_pitch_class == mir.scenes[j].tonal_center.root_pitch_class:
                score += 0.6
            scored.append((score, i, j))

    scored.sort(reverse=True)
    rich = {(i, j) for _, i, j in scored[:max_rich_edges]}
    ai_hero = {(i, j) for _, i, j in scored[:max_ai_edges]}
    return rich, ai_hero


def _resolve_ai_provider(mode: str, transition_url: str | None) -> TransitionProvider | None:
    if mode == "stable-audio-3":
        return WebhookTransitionProvider(transition_url) if transition_url else StableAudio3Provider()
    if mode == "ace-step":
        return WebhookTransitionProvider(transition_url) if transition_url else AceStepProvider()
    if mode == "webhook":
        if not transition_url:
            raise ValueError("--transitions webhook requires --transition-url <https://...>")
        return WebhookTransitionProvider(transition_url)
    return None


def synthesize_all_transitions_and_stay(
    *,
    audio_48k: np.ndarray,
    sections: list[SectionSpan],
    mir: SongMirReport,
    stems: StemBundle | None,
    order: list[int],
    mode: str = "stem-dj",
    transition_url: str | None = None,
    max_ai_edges: int = 10,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[SynthesizedJoin], StaySelection]:
    """Prepare scene PCM16 buffers (with `Stay` zeroed endpoints) and synthesize all `(N + 1) * N` joins."""
    n = len(sections)
    total_src = audio_48k.shape[0]

    # Slice exact tick-quantized float32 & PCM16 buffers per scene
    scene_f32: list[np.ndarray] = []
    scene_stems: list[StemBundle | None] = []
    for sec in sections:
        s, e = sec.start_frame, sec.end_frame
        if e <= total_src:
            seg = audio_48k[s:e].copy()
            st = stems.slice_frames(s, e) if stems is not None else None
        else:
            pad_len = e - total_src
            valid_seg = audio_48k[min(s, total_src) : total_src]
            seg = np.pad(valid_seg, ((0, sec.frames - valid_seg.shape[0]), (0, 0)), mode="constant")
            if stems is not None:
                vs = stems.slice_frames(min(s, total_src), total_src)
                pad_fn = lambda a: np.pad(a, ((0, sec.frames - a.shape[0]), (0, 0)), mode="constant")
                st = StemBundle(pad_fn(vs.vocals), pad_fn(vs.drums), pad_fn(vs.bass), pad_fn(vs.other), vs.backend)
            else:
                st = None
        scene_f32.append(seg)
        scene_stems.append(st)

    rich_pairs, ai_pairs = _priority_non_adjacent_pairs(sections, mir, max_rich_edges=24, max_ai_edges=max_ai_edges)
    ai_provider = _resolve_ai_provider(mode, transition_url)

    # Pre-calculate exact trim budgets per scene so `Stay` sits strictly inside all trims!
    beat_frames_avg = max(FADE_FRAMES, (TARGET_SR * 60) // max(1, mir.bpm_int))
    bar_frames_avg = beat_frames_avg * mir.beats_per_bar
    desired_rich_overlap = min(MAX_JOIN_FRAMES // 2, max(FADE_FRAMES, bar_frames_avg))
    desired_compact_overlap = min(desired_rich_overlap, max(FADE_FRAMES, beat_frames_avg))

    pair_trim: dict[tuple[int | None, int | None], int] = {}
    max_trim_per_scene = [FADE_FRAMES] * n

    for i in range(n):
        pair_trim[(None, i)] = FADE_FRAMES
        pair_trim[(i, None)] = FADE_FRAMES
        for j in range(n):
            if i == j:
                continue
            if j == i + 1:
                # Bit-Exact Continuity Join uses trim = 480 and 960-frame original seam bridge!
                pair_trim[(i, j)] = FADE_FRAMES
            elif ai_provider is not None and (i, j) in ai_pairs:
                pair_trim[(i, j)] = FADE_FRAMES
            else:
                cap = min(scene_f32[i].shape[0] // 5, scene_f32[j].shape[0] // 5, MAX_JOIN_FRAMES)
                if cap < FADE_FRAMES * 2:
                    t_len = FADE_FRAMES
                elif (i, j) in rich_pairs:
                    t_len = min(cap, desired_rich_overlap)
                else:
                    t_len = min(cap, desired_compact_overlap)
                pair_trim[(i, j)] = max(FADE_FRAMES, t_len)
                max_trim_per_scene[i] = max(max_trim_per_scene[i], pair_trim[(i, j)])
                max_trim_per_scene[j] = max(max_trim_per_scene[j], pair_trim[(i, j)])

    # Convert scenes to PCM16, pick Stay window outside trims, and apply 2 ms quiet_ends BEFORE join synthesis
    scene_pcms = [float32_to_pcm16_interleaved(seg) for seg in scene_f32]
    stay = select_stay_window(scene_pcms, sections, mir, order, max_trim_per_scene)
    quiet_ends_f32_and_pcm16(scene_pcms[stay.scene_idx], stay.start_frame, stay.end_frame)
    # Sync float32 view of the Stay scene so any joins reading it match exact PCM16
    scene_f32[stay.scene_idx] = (scene_pcms[stay.scene_idx].reshape(-1, 2).astype(np.float32)) / np.float32(32767.0)

    joins: list[SynthesizedJoin] = []
    sides: list[int | None] = [None, *range(n)]

    for from_edge in sides:
        for to_edge in sides:
            if from_edge == to_edge:
                continue

            # Case 1: Entrance from Silence
            if from_edge is None and to_edge is not None:
                head_f32 = linear_silence_fade_f32(scene_f32[to_edge][:FADE_FRAMES], entrance=True)
                pcm = float32_to_pcm16_interleaved(head_f32)
                # Ensure frame 0 is exact silence
                pcm[0], pcm[1] = 0, 0
                joins.append(SynthesizedJoin(None, to_edge, pcm, FADE_FRAMES, "entrance"))
                continue

            # Case 2: Exit to Silence
            if from_edge is not None and to_edge is None:
                tail_f32 = linear_silence_fade_f32(scene_f32[from_edge][-FADE_FRAMES:], entrance=False)
                pcm = float32_to_pcm16_interleaved(tail_f32)
                pcm[-2], pcm[-1] = 0, 0
                joins.append(SynthesizedJoin(from_edge, None, pcm, FADE_FRAMES, "exit"))
                continue

            assert from_edge is not None and to_edge is not None

            # Case 3: Natural Linear Continuity (`Scene i -> Scene i + 1`) — ZERO LOST FRAMES!
            if to_edge == from_edge + 1:
                tail_pcm = scene_pcms[from_edge][-FADE_FRAMES * CHANNELS :]
                head_pcm = scene_pcms[to_edge][: FADE_FRAMES * CHANNELS]
                seam_pcm = np.concatenate([tail_pcm, head_pcm]).astype(np.int16)
                joins.append(SynthesizedJoin(from_edge, to_edge, seam_pcm, FADE_FRAMES, "continuity"))
                continue

            # Case 4: Generative AI Inpainted Hero Bridge (`stable-audio-3`, `ace-step`, `webhook`)
            if ai_provider is not None and (from_edge, to_edge) in ai_pairs:
                ctx_len = min(2 * bar_frames_avg, scene_f32[from_edge].shape[0], scene_f32[to_edge].shape[0])
                st_a, st_b = scene_stems[from_edge], scene_stems[to_edge]
                # Strip vocals from context so vocal-sensitive generators never refuse or mumble
                if st_a is not None and st_b is not None:
                    tail_ctx = (st_a.drums + st_a.bass + st_a.other)[-ctx_len:]
                    head_ctx = (st_b.drums + st_b.bass + st_b.other)[:ctx_len]
                else:
                    tail_ctx = scene_f32[from_edge][-ctx_len:]
                    head_ctx = scene_f32[to_edge][:ctx_len]

                bridge_bars = 2 if (2 * bar_frames_avg + 2 * FADE_FRAMES) <= MAX_JOIN_FRAMES else 1
                bridge_body_len = min(MAX_JOIN_FRAMES - 2 * FADE_FRAMES, bridge_bars * bar_frames_avg)
                gen: GeneratedBridgeResult = ai_provider.generate_bridge(
                    tail_audio_48k=tail_ctx,
                    head_audio_48k=head_ctx,
                    from_mir=mir.scenes[from_edge],
                    to_mir=mir.scenes[to_edge],
                    target_bars=bridge_bars,
                    target_bridge_frames=bridge_body_len,
                    seed=seed + from_edge * 31 + to_edge,
                )
                body = guard_join_loudness(
                    gen.audio_48k,
                    scene_f32[from_edge][-ctx_len:],
                    scene_f32[to_edge][:ctx_len:],
                )
                # Splice with 480-frame (10 ms) equal-power crossfades into A[-480:] and B[:480]
                in_xf = equal_power_crossfade_f32(scene_f32[from_edge][-FADE_FRAMES:], body[:FADE_FRAMES])
                out_xf = equal_power_crossfade_f32(body[-FADE_FRAMES:], scene_f32[to_edge][:FADE_FRAMES])
                mid = body[FADE_FRAMES:-FADE_FRAMES] if body.shape[0] > 2 * FADE_FRAMES else np.zeros((0, 2), dtype=np.float32)
                spliced = np.concatenate([in_xf, mid, out_xf], axis=0)
                pcm = float32_to_pcm16_interleaved(spliced)
                prov_rec = {
                    "model": gen.model_name,
                    "prompt": gen.prompt,
                    "generatedAt": gen.generated_at,
                    "sourceOptionSha256": gen.source_option_sha256,
                }
                joins.append(SynthesizedJoin(from_edge, to_edge, pcm, FADE_FRAMES, "ai-bridge", provenance=prov_rec))
                continue

            # Case 5: Stem-Aware DJ Choreography (`stem-dj`) or Fast Stereo DSP (`fast`)
            L = pair_trim[(from_edge, to_edge)]
            st_a, st_b = scene_stems[from_edge], scene_stems[to_edge]
            if mode != "fast" and st_a is not None and st_b is not None and L > FADE_FRAMES:
                join_f32, jkind = synthesize_stem_dj_join(
                    scene_a_audio=scene_f32[from_edge],
                    scene_b_audio=scene_f32[to_edge],
                    stems_a=st_a,
                    stems_b=st_b,
                    mir_a=mir.scenes[from_edge],
                    mir_b=mir.scenes[to_edge],
                    overlap_frames=L,
                )
            else:
                tail_s = scene_f32[from_edge][-L:].copy()
                head_s = scene_f32[to_edge][:L].copy()
                delta_e = mir.scenes[to_edge].energy - mir.scenes[from_edge].energy
                if L >= TARGET_SR // 2 and delta_e > 0.20:
                    tail_s = apply_filter_sweep(tail_s, kind="highpass", start_hz=40.0, end_hz=1500.0)
                    jkind = "fast-filter-riser"
                elif L >= TARGET_SR // 2 and delta_e < -0.20:
                    tail_s = apply_filter_sweep(tail_s, kind="lowpass", start_hz=16000.0, end_hz=450.0)
                    jkind = "fast-filter-drop"
                else:
                    jkind = "fast-fade"
                join_f32 = equal_power_crossfade_f32(tail_s, head_s)
                out_s = scene_f32[from_edge][-L - 1] if scene_f32[from_edge].shape[0] > L else None
                in_s = scene_f32[to_edge][L] if scene_f32[to_edge].shape[0] > L else None
                join_f32 = pin_seam_boundaries_f32(join_f32, out_s, in_s, blend_frames=96)
                join_f32 = guard_join_loudness(
                    join_f32,
                    scene_f32[from_edge][-min(scene_f32[from_edge].shape[0], 3 * TARGET_SR) :],
                    scene_f32[to_edge][: min(scene_f32[to_edge].shape[0], 3 * TARGET_SR)],
                )

            joins.append(SynthesizedJoin(from_edge, to_edge, float32_to_pcm16_interleaved(join_f32), L, jkind))

    return scene_pcms, joins, stay
