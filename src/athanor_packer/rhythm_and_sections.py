"""Beat/downbeat grid extraction, bar-locked structural section splitting, and functional labeling.

Enforces all `.sasplay` v3 structural invariants automatically:
- 1 to 15 contiguous scenes (`MOST_SCENES = 15`).
- Each scene <= 5,520,000 frames (115 s, safely below `LARGE_SCENE_FRAMES = 5,760,000` = 120 s).
- Exact `960 PPQ` tick quantization (`abs(frames * bpm - ticks * 3000) < bpm`) with zero lost frames across cuts.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import librosa
import numpy as np
from scipy import ndimage, signal
from sklearn.cluster import AgglomerativeClustering

from .audio_io import TARGET_SR
from .stems import StemBundle

PPQ = 960
TICK_SCALE = TARGET_SR * 60 // PPQ  # 3000
MOST_SCENES = 15
MAX_SAFE_SCENE_FRAMES = 5_520_000  # 115.0s (< 120.0s hard reader cap)
MIN_SCENE_FRAMES = 24_000  # 0.5s minimum


@dataclass
class RhythmGrid:
    """Global and beat-level rhythmic structure at 48,000 Hz."""

    bpm: float
    bpm_int: int
    milli_bpm: int
    beats_per_bar: int
    meter: str
    beat_frames: np.ndarray  # shape (B,), int64 monotonic frame indices
    downbeat_frames: np.ndarray  # shape (D,), int64 subset/extrapolated bar start frames


@dataclass
class SectionSpan:
    """A single contiguous bar-aligned & tick-quantized musical section."""

    index: int
    scene_id: str
    display_name: str
    role: str
    cluster_id: int
    start_frame: int
    end_frame: int
    bpm: int
    length_ticks: int
    beat_frames_local: list[int]
    downbeat_frames_local: list[int]

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def duration_seconds(self) -> float:
        return self.frames / float(TARGET_SR)


def valid_tick_frames_near(raw_frames: int, bpm_int: int) -> tuple[int, int]:
    """Return `(quantized_frames, length_ticks)` nearest to `raw_frames` satisfying Runepact 960-PPQ math."""
    safe_bpm = int(max(1, min(999, bpm_int)))
    ticks = max(1, int(round(raw_frames * safe_bpm / float(TICK_SCALE))))

    def _is_valid(f: int, t: int) -> bool:
        if f < 480 or t < 1:
            return False
        whole = (f * safe_bpm) // TICK_SCALE
        over = (f * safe_bpm) % TICK_SCALE
        if over < safe_bpm:
            return whole == t
        if TICK_SCALE - over < safe_bpm:
            return (whole + 1) == t
        return False

    best: tuple[int, int, int] | None = None
    for delta_t in range(0, 64):
        for sign in (1, -1) if delta_t > 0 else (1,):
            cand_t = ticks + sign * delta_t
            if cand_t < 1:
                continue
            cand_f = int(round(cand_t * TICK_SCALE / float(safe_bpm)))
            for f_adj in (cand_f, cand_f - 1, cand_f + 1):
                if _is_valid(f_adj, cand_t):
                    err = abs(f_adj - raw_frames)
                    if best is None or err < best[0]:
                        best = (err, f_adj, cand_t)
        if best is not None and best[0] <= (TICK_SCALE // safe_bpm) + 1:
            break

    if best is None:
        fallback_t = max(1, (max(480, raw_frames) * safe_bpm) // TICK_SCALE)
        fallback_f = (fallback_t * TICK_SCALE + safe_bpm // 2) // safe_bpm
        return int(fallback_f), int(fallback_t)
    return best[1], best[2]


def extract_rhythm_grid(
    audio_48k: np.ndarray,
    stems: StemBundle | None = None,
    *,
    bpm_override: float | None = None,
    meter_override: str | None = None,
) -> RhythmGrid:
    """Estimate BPM, beat frame grid, meter (4/4 vs 3/4), and bar downbeat frames at 48 kHz."""
    total_frames = int(audio_48k.shape[0])
    # Downsample mono mix to 24 kHz for crisp, fast percussive onset & beat tracking
    mono_48 = 0.5 * (audio_48k[:, 0] + audio_48k[:, 1])
    if stems is not None:
        drums_mono = 0.5 * (stems.drums[:, 0] + stems.drums[:, 1])
        if float(np.sqrt(np.mean(drums_mono ** 2))) > 0.004:
            perc_mix = 0.85 * drums_mono + 0.15 * mono_48
        else:
            perc_mix = mono_48
    else:
        perc_mix = mono_48

    sr_track = 24_000
    hop = 256  # 10.67 ms resolution
    y_24 = perc_mix[::2].astype(np.float32)

    # Extract percussive STFT magnitude so harmonic vibrato / tremolo never masquerades as a beat pulse
    stft_mag = np.abs(librosa.stft(y_24, n_fft=1024, hop_length=hop))
    _, perc_mag = librosa.decompose.hpss(stft_mag, kernel_size=(17, 17), margin=1.5)
    log_perc = librosa.amplitude_to_db(perc_mag, ref=float(np.max(perc_mag)) + 1e-8)
    onset_env = librosa.onset.onset_strength(S=log_perc, sr=sr_track, hop_length=hop, aggregate=np.mean)

    # Estimate global tempo from active percussive regions so drumless intros/outros don't skew BPM
    if bpm_override is not None and 20.0 <= bpm_override <= 300.0:
        tempo_est = float(bpm_override)
        _, beat_hops = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr_track, hop_length=hop, start_bpm=tempo_est, tightness=130
        )
    else:
        env_p90 = float(np.percentile(onset_env, 90)) if onset_env.size > 0 else 0.0
        if env_p90 > 1e-5:
            win = max(1, int(round(2.0 * sr_track / hop)))
            smooth_act = ndimage.uniform_filter1d(onset_env.astype(np.float64), size=win)
            act_idx = np.where(smooth_act >= 0.25 * float(np.max(smooth_act)))[0]
            active_env = onset_env[act_idx[0] : act_idx[-1] + 1] if act_idx.size >= win else onset_env
        else:
            active_env = onset_env

        tempo_fn = getattr(librosa.feature, "tempo", None) or getattr(librosa.beat, "tempo")
        tempo_cands = tempo_fn(
            onset_envelope=active_env, sr=sr_track, hop_length=hop, start_bpm=120.0, max_tempo=200.0
        )
        prior_bpm = float(np.atleast_1d(tempo_cands)[0]) if np.size(tempo_cands) > 0 else 120.0
        tempo_raw, beat_hops = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr_track, hop_length=hop, start_bpm=prior_bpm, tightness=130
        )
        tempo_arr = np.atleast_1d(tempo_raw)
        tempo_est = float(tempo_arr[0]) if tempo_arr.size > 0 and tempo_arr[0] > 0 else prior_bpm

    # Refine BPM from median inter-beat interval when sufficient beats exist
    beat_frames_detected = np.asarray(beat_hops, dtype=np.int64) * (hop * 2)
    beat_frames_detected = beat_frames_detected[(beat_frames_detected >= 0) & (beat_frames_detected < total_frames)]

    if bpm_override is None and beat_frames_detected.size >= 8:
        ibis = np.diff(beat_frames_detected).astype(np.float64)
        med_ibi = float(np.median(ibis))
        if med_ibi > 0:
            ibi_bpm = (60.0 * TARGET_SR) / med_ibi
            # Fold half/double-time outliers into natural [72, 168] musical range unless input clearly faster
            while ibi_bpm < 68.0:
                ibi_bpm *= 2.0
            while ibi_bpm > 185.0:
                ibi_bpm *= 0.5
            tempo_est = ibi_bpm

    tempo_est = float(np.clip(tempo_est, 40.0, 240.0))
    beat_period = (60.0 * TARGET_SR) / tempo_est

    # Extrapolate beat grid cleanly back to start and forward to end so intros/outros are covered
    if beat_frames_detected.size < 2:
        grid = np.arange(0.0, float(total_frames), beat_period)
        beat_frames = np.rint(grid).astype(np.int64)
    else:
        first_b = float(beat_frames_detected[0])
        pre = []
        cur = first_b - beat_period
        while cur >= 0.0:
            pre.append(int(round(cur)))
            cur -= beat_period
        pre.reverse()

        last_b = float(beat_frames_detected[-1])
        post = []
        cur = last_b + beat_period
        while cur < float(total_frames):
            post.append(int(round(cur)))
            cur += beat_period

        combined = np.concatenate(
            [
                np.asarray(pre, dtype=np.int64),
                beat_frames_detected,
                np.asarray(post, dtype=np.int64),
            ]
        )
        beat_frames = np.unique(np.clip(combined, 0, max(0, total_frames - 1)))

    # Resolve meter (4/4 vs 3/4) and bar-1 downbeat phase using low-band accent + harmonic chord-flux
    if meter_override:
        parts = meter_override.split("/")
        bpb = max(2, min(12, int(parts[0])))
        meter_str = meter_override
    else:
        bpb, meter_str = _estimate_meter_and_downbeat_phase(y_24, sr_track, hop, beat_frames)[0:2]

    phase = _estimate_meter_and_downbeat_phase(y_24, sr_track, hop, beat_frames, fixed_bpb=bpb)[2]
    downbeat_frames = beat_frames[phase::bpb]
    if downbeat_frames.size == 0:
        downbeat_frames = beat_frames[:1]

    bpm_int = int(np.clip(round(tempo_est), 1, 999))
    milli_bpm = int(round(tempo_est * 1000.0))
    return RhythmGrid(
        bpm=round(tempo_est, 3),
        bpm_int=bpm_int,
        milli_bpm=milli_bpm,
        beats_per_bar=bpb,
        meter=meter_str,
        beat_frames=beat_frames,
        downbeat_frames=downbeat_frames,
    )


def _estimate_meter_and_downbeat_phase(
    y_24: np.ndarray,
    sr_track: int,
    hop: int,
    beat_frames_48k: np.ndarray,
    *,
    fixed_bpb: int | None = None,
) -> tuple[int, str, int]:
    """Score candidate bar groupings (4/4 vs 3/4) and beat phase via kick energy + harmonic change."""
    if beat_frames_48k.size < 4:
        b = fixed_bpb or 4
        return b, f"{b}/4", 0

    # Low-pass < 150 Hz for kick/bass downbeat weight
    sos = signal.butter(3, 150.0 / (sr_track * 0.5), btype="lowpass", output="sos")
    low_y = signal.sosfilt(sos, y_24).astype(np.float32)
    low_env = librosa.onset.onset_strength(y=low_y, sr=sr_track, hop_length=hop)
    chroma = librosa.feature.chroma_stft(y=y_24, sr=sr_track, hop_length=hop, n_fft=2048)

    beat_hops = np.clip(beat_frames_48k // (hop * 2), 0, low_env.shape[0] - 1)
    # Sample small window around each beat for low-band punch
    beat_low = np.array(
        [float(np.max(low_env[max(0, h - 1) : min(low_env.shape[0], h + 2)])) for h in beat_hops],
        dtype=np.float64,
    )
    chroma_sync = librosa.util.sync(chroma, beat_hops, aggregate=np.median)
    if chroma_sync.shape[1] > beat_low.size:
        chroma_sync = chroma_sync[:, : beat_low.size]
    elif chroma_sync.shape[1] < beat_low.size:
        pad = np.zeros((12, beat_low.size - chroma_sync.shape[1]), dtype=np.float64)
        chroma_sync = np.concatenate([chroma_sync, pad], axis=1)
    chroma_flux = np.zeros(beat_low.size, dtype=np.float64)
    if beat_low.size > 1:
        diffs = np.linalg.norm(np.diff(chroma_sync, axis=1), axis=0)
        chroma_flux[1:] = diffs

    # Normalize both cues
    if np.std(beat_low) > 1e-6:
        beat_low = (beat_low - np.mean(beat_low)) / np.std(beat_low)
    if np.std(chroma_flux) > 1e-6:
        chroma_flux = (chroma_flux - np.mean(chroma_flux)) / np.std(chroma_flux)
    accent = 0.60 * beat_low + 0.40 * chroma_flux

    candidates = [fixed_bpb] if fixed_bpb is not None else [4, 3]
    best_score = -1e9
    best_bpb = 4
    best_phase = 0
    for bpb in candidates:
        prior = 0.18 if bpb == 4 else 0.0  # slight musical prior toward 4/4 in popular recordings
        for p in range(bpb):
            idx = np.arange(p, accent.size, bpb)
            if idx.size == 0:
                continue
            mask = np.zeros(accent.size, dtype=bool)
            mask[idx] = True
            non_mean = float(np.mean(accent[~mask])) if np.any(~mask) else 0.0
            score = float(np.mean(accent[mask])) - non_mean + prior
            if score > best_score:
                best_score = score
                best_bpb = bpb
                best_phase = p

    return best_bpb, f"{best_bpb}/4", best_phase


def _checkerboard_novelty(ssm: np.ndarray, kernel_half: int) -> np.ndarray:
    """Compute Foote Gaussian-tapered checkerboard novelty curve along the main diagonal of `ssm`."""
    n = ssm.shape[0]
    if n < 4 or kernel_half < 1:
        return np.zeros(n, dtype=np.float64)
    k = min(kernel_half, max(1, n // 3))
    grid = np.arange(-k, k) + 0.5
    xx, yy = np.meshgrid(grid, grid)
    signs = np.sign(xx) * np.sign(yy)
    sigma = max(1.0, k * 0.5)
    gauss = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel = signs * gauss
    kernel /= max(1e-8, float(np.sum(np.abs(kernel))))

    padded = np.pad(ssm, pad_width=k, mode="edge")
    nov = np.zeros(n, dtype=np.float64)
    for i in range(n):
        patch = padded[i : i + 2 * k, i : i + 2 * k]
        nov[i] = max(0.0, float(np.sum(patch * kernel)))
    if np.max(nov) > 1e-8:
        nov /= float(np.max(nov))
    return nov


def split_sections(
    audio_48k: np.ndarray,
    grid: RhythmGrid,
    stems: StemBundle | None = None,
    *,
    min_scenes: int = 3,
    max_scenes: int = 12,
    min_bars: int = 4,
) -> list[SectionSpan]:
    """Segment the song along bar downbeats into `min_scenes..=max_scenes` tick-quantized sections (`<= 115 s` each).

    Defaults `min_scenes = 3` on tracks >= 3 s so every output `.sasplay` has >= 16 stored ZIP members and passes both
    Rust `runepact-reader` and `sas-gateway` `publish_check.py` / `stream_reference.py` out of the box.
    """
    max_scenes = int(np.clip(max_scenes, 1, MOST_SCENES))
    min_scenes = int(np.clip(min_scenes, 1, max_scenes))
    total_frames = int(audio_48k.shape[0])

    # Build bar boundaries `[0, db_1, db_2, ..., total_frames]`
    dbs = grid.downbeat_frames
    bar_starts = [0]
    min_first_gap = int(0.45 * (60.0 * TARGET_SR / grid.bpm) * grid.beats_per_bar)
    for f in dbs:
        fi = int(f)
        if fi >= min_first_gap and (total_frames - fi) >= min_first_gap and fi > bar_starts[-1]:
            bar_starts.append(fi)
    bar_edges = np.asarray(bar_starts + [total_frames], dtype=np.int64)
    n_bars = len(bar_edges) - 1

    # Short clips (< 2 bars or max_scenes == 1) become a single scene (subdivided only if > 115s)
    if n_bars < max(2, min_bars) or max_scenes == 1:
        raw_cuts = [0, total_frames]
        raw_cuts = _enforce_max_scene_length(raw_cuts, bar_edges, np.ones(max(1, n_bars)))
        return _finalize_sections(audio_48k, grid, stems, raw_cuts[: MOST_SCENES + 1])

    # Extract per-bar multi-modal feature vectors
    mono_24 = (0.5 * (audio_48k[:, 0] + audio_48k[:, 1]))[::2].astype(np.float32)
    sr_f = 24_000
    hop_f = 512
    bar_hops = np.clip(bar_edges // (hop_f * 2), 0, max(1, len(mono_24) // hop_f))

    chroma = librosa.feature.chroma_cqt(y=mono_24, sr=sr_f, hop_length=hop_f)
    mfcc = librosa.feature.mfcc(y=mono_24, sr=sr_f, hop_length=hop_f, n_mfcc=13)
    rms = librosa.feature.rms(y=mono_24, hop_length=hop_f)

    bar_feats: list[np.ndarray] = []
    for b in range(n_bars):
        h0 = min(int(bar_hops[b]), chroma.shape[1] - 1)
        h1 = max(h0 + 1, min(int(bar_hops[b + 1]), chroma.shape[1]))
        c_vec = np.median(chroma[:, h0:h1], axis=1)
        c_vec = c_vec / (np.linalg.norm(c_vec) + 1e-6)
        m_vec = np.mean(mfcc[1:, h0:h1], axis=1)
        m_vec = m_vec / (np.linalg.norm(m_vec) + 1e-6)
        r_val = float(np.mean(rms[:, min(h0, rms.shape[1] - 1) : max(h0 + 1, min(h1, rms.shape[1]))]))

        f0, f1 = int(bar_edges[b]), int(bar_edges[b + 1])
        if stems is not None and f1 > f0:
            v_rms = float(np.sqrt(np.mean(stems.vocals[f0:f1] ** 2)))
            d_rms = float(np.sqrt(np.mean(stems.drums[f0:f1] ** 2)))
            b_rms = float(np.sqrt(np.mean(stems.bass[f0:f1] ** 2)))
            o_rms = float(np.sqrt(np.mean(stems.other[f0:f1] ** 2)))
            tot_s = v_rms + d_rms + b_rms + o_rms + 1e-6
            stem_vec = np.array([v_rms / tot_s, d_rms / tot_s, b_rms / tot_s, o_rms / tot_s], dtype=np.float64)
        else:
            stem_vec = np.zeros(4, dtype=np.float64)

        bar_feats.append(np.concatenate([1.15 * c_vec, 1.0 * m_vec, np.array([2.2 * r_val]), 1.6 * stem_vec]))

    feat_mat = np.vstack(bar_feats)  # shape (n_bars, D)
    # Cosine + Euclidean self-similarity matrix
    norms = np.linalg.norm(feat_mat, axis=1, keepdims=True) + 1e-8
    normed = feat_mat / norms
    ssm_cos = np.clip(normed @ normed.T, -1.0, 1.0)
    dists = np.linalg.norm(feat_mat[:, np.newaxis, :] - feat_mat[np.newaxis, :, :], axis=2)
    sigma_d = float(np.median(dists)) + 1e-6
    ssm_rbf = np.exp(-(dists ** 2) / (2.0 * sigma_d ** 2))
    ssm = 0.55 * ((ssm_cos + 1.0) * 0.5) + 0.45 * ssm_rbf

    # Combine multi-scale checkerboard novelty (2-bar, 4-bar, 8-bar) + 4-bar phrase alignment bonus
    nov_short = _checkerboard_novelty(ssm, kernel_half=2)
    nov_mid = _checkerboard_novelty(ssm, kernel_half=4)
    nov_long = _checkerboard_novelty(ssm, kernel_half=8)
    novelty = 0.25 * nov_short + 0.45 * nov_mid + 0.30 * nov_long
    novelty = ndimage.gaussian_filter1d(novelty, sigma=0.65)

    # Slight musical phrase prior on 4-bar multiples from first downbeat
    for b in range(1, n_bars):
        if b % 4 == 0:
            novelty[b] *= 1.12

    effective_min_bars = min_bars if n_bars >= min_bars * 3 else max(2, n_bars // 4)
    peaks, _ = signal.find_peaks(novelty, distance=effective_min_bars, prominence=0.06)
    # Filter boundary candidates within `effective_min_bars` of song edges
    valid_bar_idxs = [int(p) for p in peaks if effective_min_bars <= int(p) <= (n_bars - effective_min_bars)]

    # If song is >= 8 bars and completely smooth (0 peaks), split into balanced 2-3 phrase sections
    if not valid_bar_idxs and n_bars >= 6 and max_scenes >= 2:
        step = max(2, n_bars // min(3, max_scenes))
        valid_bar_idxs = list(range(step, n_bars - 1, step))[: max_scenes - 1]

    # Rank candidate boundaries by novelty score to respect `max_scenes` budget (leaving headroom for >115s splits)
    if len(valid_bar_idxs) > max_scenes - 1:
        ranked = sorted(valid_bar_idxs, key=lambda idx: float(novelty[idx]), reverse=True)[: max_scenes - 1]
        valid_bar_idxs = sorted(ranked)

    raw_cuts = [0] + [int(bar_edges[idx]) for idx in valid_bar_idxs] + [total_frames]
    raw_cuts = _enforce_max_scene_length(raw_cuts, bar_edges, novelty)

    # Ensure at least `min_scenes` when the recording is long enough (>= min_scenes * MIN_SCENE_FRAMES)
    if total_frames >= min_scenes * MIN_SCENE_FRAMES:
        while len(raw_cuts) - 1 < min_scenes:
            # Split the longest current span at its best internal bar boundary (or midpoint)
            spans = [(raw_cuts[i + 1] - raw_cuts[i], i) for i in range(len(raw_cuts) - 1)]
            longest_len, idx = max(spans)
            if longest_len < 2 * MIN_SCENE_FRAMES:
                break
            s, e = raw_cuts[idx], raw_cuts[idx + 1]
            cands = [int(b) for b in bar_edges if (s + MIN_SCENE_FRAMES) <= int(b) <= (e - MIN_SCENE_FRAMES)]
            if cands:
                mid_target = (s + e) // 2
                chosen = min(cands, key=lambda b: abs(b - mid_target))
            else:
                chosen = (s + e) // 2
            raw_cuts.insert(idx + 1, chosen)

    # If long-scene subdivision pushed section count above MOST_SCENES, coalesce smallest/weakest adjacent spans
    while len(raw_cuts) - 1 > max_scenes:
        best_merge_idx = None
        best_merge_cost = 1e18
        for i in range(1, len(raw_cuts) - 1):
            merged_len = raw_cuts[i + 1] - raw_cuts[i - 1]
            if merged_len > MAX_SAFE_SCENE_FRAMES:
                continue
            # Prefer merging short adjacent sections with low novelty at cut `i`
            bar_i = int(np.argmin(np.abs(bar_edges - raw_cuts[i])))
            nov_score = float(novelty[min(bar_i, len(novelty) - 1)])
            cost = nov_score + (merged_len / float(MAX_SAFE_SCENE_FRAMES))
            if cost < best_merge_cost:
                best_merge_cost = cost
                best_merge_idx = i
        if best_merge_idx is None:
            break
        raw_cuts.pop(best_merge_idx)

    return _finalize_sections(audio_48k, grid, stems, raw_cuts)


def _enforce_max_scene_length(
    cuts: list[int],
    bar_edges: np.ndarray,
    novelty: np.ndarray,
) -> list[int]:
    """Subdivide any section > `MAX_SAFE_SCENE_FRAMES` (115 s) at its highest-novelty internal bar boundary."""
    out = [cuts[0]]
    for i in range(len(cuts) - 1):
        start, end = cuts[i], cuts[i + 1]
        queue = [(start, end)]
        while queue:
            s, e = queue.pop(0)
            if e - s <= MAX_SAFE_SCENE_FRAMES:
                out.append(e)
                continue
            # Find internal bar boundaries inside [s + 15s, e - 15s]
            margin = min(15 * TARGET_SR, (e - s) // 3)
            cand_mask = (bar_edges >= s + margin) & (bar_edges <= e - margin)
            cand_idxs = np.where(cand_mask)[0]
            if cand_idxs.size > 0:
                valid_cands = [int(idx) for idx in cand_idxs if int(idx) < novelty.size]
                if valid_cands:
                    best_b = max(valid_cands, key=lambda idx: float(novelty[idx]))
                    mid = int(bar_edges[best_b])
                else:
                    mid = int(bar_edges[cand_idxs[cand_idxs.size // 2]])
            else:
                mid = (s + e) // 2
            queue.insert(0, (mid, e))
            queue.insert(0, (s, mid))
    return out


def _finalize_sections(
    audio_48k: np.ndarray,
    grid: RhythmGrid,
    stems: StemBundle | None,
    raw_cuts: list[int],
) -> list[SectionSpan]:
    """Quantize contiguous cut frames to exact 960-PPQ ticks and assign functional musical labels."""
    n_scenes = len(raw_cuts) - 1
    bpm_int = grid.bpm_int

    # Contiguous tick-quantized frame layout
    quantized_starts: list[int] = []
    quantized_ends: list[int] = []
    ticks_list: list[int] = []
    cursor = 0
    for i in range(n_scenes):
        target_end = raw_cuts[i + 1]
        desired_len = max(MIN_SCENE_FRAMES if audio_48k.shape[0] >= MIN_SCENE_FRAMES else 480, target_end - cursor)
        desired_len = min(desired_len, MAX_SAFE_SCENE_FRAMES)
        q_len, q_ticks = valid_tick_frames_near(desired_len, bpm_int)
        quantized_starts.append(cursor)
        quantized_ends.append(cursor + q_len)
        ticks_list.append(q_ticks)
        cursor += q_len

    # Compute per-section embeddings & loudness/stem descriptors for clustering and functional labeling
    sec_vecs: list[np.ndarray] = []
    sec_energies: list[float] = []
    sec_vocal_ratios: list[float] = []
    sec_drum_ratios: list[float] = []

    for i in range(n_scenes):
        s = min(quantized_starts[i], audio_48k.shape[0] - 1)
        e = min(max(s + 1, quantized_ends[i]), audio_48k.shape[0])
        seg_mono = 0.5 * (audio_48k[s:e, 0] + audio_48k[s:e, 1])
        rms_e = float(np.sqrt(np.mean(seg_mono ** 2) + 1e-12))
        sec_energies.append(rms_e)

        seg_24 = seg_mono[::2].astype(np.float32)
        if seg_24.size >= 2048:
            ch = np.mean(librosa.feature.chroma_stft(y=seg_24, sr=24_000, n_fft=2048), axis=1)
            mf = np.mean(librosa.feature.mfcc(y=seg_24, sr=24_000, n_mfcc=8)[1:], axis=1)
        else:
            ch = np.zeros(12, dtype=np.float32)
            mf = np.zeros(7, dtype=np.float32)
        ch_n = ch / (np.linalg.norm(ch) + 1e-6)
        mf_n = mf / (np.linalg.norm(mf) + 1e-6)
        sec_vecs.append(np.concatenate([1.2 * ch_n, 0.8 * mf_n]))

        if stems is not None and e > s:
            vr = float(np.sqrt(np.mean(stems.vocals[s:e] ** 2)))
            dr = float(np.sqrt(np.mean(stems.drums[s:e] ** 2)))
            tot = rms_e + 1e-6
            sec_vocal_ratios.append(vr / tot)
            sec_drum_ratios.append(dr / tot)
        else:
            sec_vocal_ratios.append(0.35)
            sec_drum_ratios.append(0.35)

    # Cluster repeating sections (Verse 1/2, Chorus 1/2, etc.)
    if n_scenes >= 3:
        n_clusters = max(2, min(n_scenes - 1, int(round(n_scenes * 0.65))))
        clust = AgglomerativeClustering(n_clusters=n_clusters, metric="euclidean", linkage="average")
        cluster_ids = [int(c) for c in clust.fit_predict(np.vstack(sec_vecs))]
    else:
        cluster_ids = list(range(n_scenes))

    roles, display_names, scene_ids = _assign_functional_labels(
        n_scenes=n_scenes,
        cluster_ids=cluster_ids,
        energies=sec_energies,
        vocal_ratios=sec_vocal_ratios,
        drum_ratios=sec_drum_ratios,
        durations=[((quantized_ends[i] - quantized_starts[i]) / float(TARGET_SR)) for i in range(n_scenes)],
    )

    sections: list[SectionSpan] = []
    for i in range(n_scenes):
        sf_i, ef_i = quantized_starts[i], quantized_ends[i]
        b_loc = [int(b - sf_i) for b in grid.beat_frames if sf_i <= int(b) < ef_i]
        db_loc = [int(d - sf_i) for d in grid.downbeat_frames if sf_i <= int(d) < ef_i]
        sections.append(
            SectionSpan(
                index=i,
                scene_id=scene_ids[i],
                display_name=display_names[i],
                role=roles[i],
                cluster_id=cluster_ids[i],
                start_frame=sf_i,
                end_frame=ef_i,
                bpm=bpm_int,
                length_ticks=ticks_list[i],
                beat_frames_local=b_loc,
                downbeat_frames_local=db_loc,
            )
        )
    return sections


def _slugify_scene_id(text: str, used: set[str]) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not slug or slug == "silence":
        slug = "scene"
    slug = slug[:20].rstrip("-") or "scene"
    cand = slug
    suffix = 2
    while cand in used or cand == "silence":
        tail = f"-{suffix}"
        cand = f"{slug[: max(1, 24 - len(tail))]}{tail}"
        suffix += 1
    used.add(cand)
    return cand


def _assign_functional_labels(
    *,
    n_scenes: int,
    cluster_ids: list[int],
    energies: list[float],
    vocal_ratios: list[float],
    drum_ratios: list[float],
    durations: list[float],
) -> tuple[list[str], list[str], list[str]]:
    """Assign musical roles (`intro`, `verse`, `chorus`, `bridge`, `breakdown`, `outro`) and unique IDs."""
    if n_scenes == 1:
        return ["main"], ["Full Track"], ["main"]
    if n_scenes == 2:
        roles = ["verse", "chorus"] if energies[1] >= energies[0] else ["intro", "outro"]
        names = [r.title() for r in roles]
        used: set[str] = set()
        ids = [_slugify_scene_id(n, used) for n in names]
        return roles, names, ids

    max_e = max(energies) + 1e-8
    norm_e = [e / max_e for e in energies]
    total_dur = sum(durations) + 1e-8

    # Count cluster occurrences across interior scenes
    cluster_counts: dict[int, int] = {}
    cluster_mean_e: dict[int, list[float]] = {}
    for idx, cid in enumerate(cluster_ids):
        cluster_counts[cid] = cluster_counts.get(cid, 0) + 1
        cluster_mean_e.setdefault(cid, []).append(norm_e[idx])

    # Identify Chorus cluster (highest mean energy among repeating or peak sections)
    sorted_clusters = sorted(
        cluster_mean_e.keys(),
        key=lambda c: (np.mean(cluster_mean_e[c]) + (0.12 if cluster_counts[c] >= 2 else 0.0)),
        reverse=True,
    )
    chorus_cluster = sorted_clusters[0]
    verse_clusters = set(sorted_clusters[1:])

    roles: list[str] = []
    for i in range(n_scenes):
        cid = cluster_ids[i]
        if i == 0 and (norm_e[0] < 0.88 or durations[0] / total_dur <= 0.24):
            roles.append("intro")
        elif i == n_scenes - 1 and (norm_e[-1] < 0.82 or durations[-1] / total_dur <= 0.22):
            roles.append("outro")
        elif cid == chorus_cluster and norm_e[i] >= 0.72:
            roles.append("chorus")
        elif i > 0 and drum_ratios[i] < 0.14 and norm_e[i] < 0.60 and norm_e[i - 1] > 0.72:
            roles.append("breakdown")
        elif i >= n_scenes // 2 and cluster_counts.get(cid, 1) == 1 and cid != chorus_cluster:
            roles.append("bridge")
        elif cid in verse_clusters or vocal_ratios[i] >= 0.18:
            roles.append("verse")
        else:
            roles.append("chorus" if norm_e[i] >= 0.78 else "verse")

    # Number repeated roles (`Verse 1`, `Verse 2`, `Chorus 1`, `Chorus 2`) cleanly
    role_totals: dict[str, int] = {}
    for r in roles:
        role_totals[r] = role_totals.get(r, 0) + 1
    role_seen: dict[str, int] = {}
    display_names: list[str] = []
    used_ids: set[str] = set()
    scene_ids: list[str] = []

    for r in roles:
        role_seen[r] = role_seen.get(r, 0) + 1
        title_base = r.replace("-", " ").title()
        if role_totals[r] > 1:
            dname = f"{title_base} {role_seen[r]}"
        else:
            dname = title_base
        display_names.append(dname)
        scene_ids.append(_slugify_scene_id(dname, used_ids))

    return roles, display_names, scene_ids
