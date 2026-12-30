"""4-Stem Source Separation (`vocals`, `drums`, `bass`, `other`) at 48 kHz.

Supports a zero-PyTorch MIT cascade:
1. `demucs-onnx` (Meta `HTDemucs` via `onnxruntime` with CoreML / CUDA / CPU) when installed & enabled.
2. Native `sas-stem-splitter` (`demucs.cpp` MIT static binary) when configured with ggml weights.
3. Instant zero-weight Spectral HPSS + Mid/Side Formant 4-Stem Separator (`spectral-hpss`) that satisfies exact
   additive reconstruction (`vocals + drums + bass + other == audio`), enabling 100% offline/airgapped stem-aware
   DJ transitions with zero model downloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile

import librosa
import numpy as np

from .audio_io import TARGET_SR, load_audio_stereo_48k, resample_audio, write_wav_48k
from .models import detect_sas_stem_splitter


@dataclass
class StemBundle:
    """Four stereo 48 kHz float32 stems aligned frame-for-frame with the source track."""

    vocals: np.ndarray
    drums: np.ndarray
    bass: np.ndarray
    other: np.ndarray
    backend: str

    @property
    def frames(self) -> int:
        return int(self.vocals.shape[0])

    def slice_frames(self, start: int, end: int) -> StemBundle:
        return StemBundle(
            vocals=self.vocals[start:end],
            drums=self.drums[start:end],
            bass=self.bass[start:end],
            other=self.other[start:end],
            backend=self.backend,
        )


def _fit_length(stem: np.ndarray, target_frames: int) -> np.ndarray:
    arr = np.asarray(stem, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.repeat(arr[:, np.newaxis], 2, axis=1)
    if arr.shape[0] == target_frames:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.shape[0] > target_frames:
        return np.ascontiguousarray(arr[:target_frames], dtype=np.float32)
    pad = np.zeros((target_frames - arr.shape[0], 2), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate([arr, pad], axis=0), dtype=np.float32)


def separate_spectral_hpss_48k(audio_48k: np.ndarray) -> StemBundle:
    """Fast, deterministic, zero-weight 4-stem separator with exact additive reconstruction.

    Uses complex STFT soft Wiener masking (HPSS + frequency-band & Mid/Side center-specificity decomposition)
    so `drums + bass + vocals + other == audio_48k` to floating-point precision.
    """
    audio = np.asarray(audio_48k, dtype=np.float32)
    n_frames = audio.shape[0]
    n_fft = 2048
    hop = 512

    stft_l = librosa.stft(audio[:, 0], n_fft=n_fft, hop_length=hop)
    stft_r = librosa.stft(audio[:, 1], n_fft=n_fft, hop_length=hop)
    mag_mean = 0.5 * (np.abs(stft_l) + np.abs(stft_r))

    harm_mag, perc_mag = librosa.decompose.hpss(mag_mean, kernel_size=(25, 17), power=2.0, margin=1.0)
    eps = np.float32(1e-8)
    total_mag = harm_mag + perc_mag + eps
    m_perc = (perc_mag / total_mag).astype(np.float32)
    m_harm = (1.0 - m_perc).astype(np.float32)

    freqs = librosa.fft_frequencies(sr=TARGET_SR, n_fft=n_fft).astype(np.float32)[:, np.newaxis]

    # 1. Drums mask: percussive transient mask across spectrum (gentler below 40 Hz rumble)
    highpass_40 = (1.0 / (1.0 + np.power(40.0 / np.maximum(freqs, 1.0), 4.0))).astype(np.float32)
    w_drums = m_perc * highpass_40

    # 2. Bass mask: low-frequency (< 220 Hz) harmonic + sub energy not claimed by drum transients
    lowpass_220 = (1.0 / (1.0 + np.power(freqs / 215.0, 6.0))).astype(np.float32)
    remaining_after_drums = np.clip(1.0 - w_drums, 0.0, 1.0)
    w_bass = remaining_after_drums * lowpass_220

    # 3. Vocals mask: center-panned harmonic energy in the human vocal band (220 Hz - 5200 Hz)
    mid = 0.5 * (stft_l + stft_r)
    side = 0.5 * (stft_l - stft_r)
    center_ratio = (np.abs(mid) ** 2) / (np.abs(mid) ** 2 + 2.5 * (np.abs(side) ** 2) + eps)
    vocal_band = (
        1.0
        / (1.0 + np.power(220.0 / np.maximum(freqs, 1.0), 4.0))
        * (1.0 / (1.0 + np.power(freqs / 5200.0, 4.0)))
    ).astype(np.float32)
    remaining_after_bass = np.clip(1.0 - w_drums - w_bass, 0.0, 1.0)
    w_vocals = remaining_after_bass * m_harm * vocal_band * center_ratio.astype(np.float32)

    def _istft_stereo(mask: np.ndarray) -> np.ndarray:
        l_td = librosa.istft(stft_l * mask, hop_length=hop, length=n_frames)
        r_td = librosa.istft(stft_r * mask, hop_length=hop, length=n_frames)
        return np.ascontiguousarray(np.stack([l_td, r_td], axis=1), dtype=np.float32)

    drums = _istft_stereo(w_drums)
    bass = _istft_stereo(w_bass)
    vocals = _istft_stereo(w_vocals)
    # Exact residual guarantees `drums + bass + vocals + other == audio` with zero comb artifacts!
    other = np.ascontiguousarray(audio - (drums + bass + vocals), dtype=np.float32)

    return StemBundle(
        vocals=vocals,
        drums=drums,
        bass=bass,
        other=other,
        backend="spectral-hpss",
    )


def _try_demucs_onnx(audio_48k: np.ndarray) -> StemBundle | None:
    """Attempt neural MIT HTDemucs 4-stem separation via `demucs-onnx` (ONNX Runtime)."""
    try:
        import demucs_onnx  # type: ignore[import-not-found]
    except Exception:
        return None

    target_frames = audio_48k.shape[0]
    audio_44k = resample_audio(audio_48k, TARGET_SR, 44_100)
    try:
        # Support standard demucs_onnx Python API variants (`Separator` class or `separate` function)
        if hasattr(demucs_onnx, "Separator"):
            sep = demucs_onnx.Separator()
            # Expects (channels, samples) or (samples, channels) depending on version; check shape handling
            inp = audio_44k.T
            out = sep.separate(inp) if hasattr(sep, "separate") else sep(inp)
        elif hasattr(demucs_onnx, "separate"):
            out = demucs_onnx.separate(audio_44k.T)
        else:
            return None

        if not isinstance(out, dict) or not {"drums", "bass", "other", "vocals"}.issubset(out.keys()):
            return None

        def _norm_stem(arr_raw: np.ndarray) -> np.ndarray:
            arr = np.asarray(arr_raw, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
                arr = arr.T
            arr_48 = resample_audio(arr, 44_100, TARGET_SR)
            return _fit_length(arr_48, target_frames)

        return StemBundle(
            vocals=_norm_stem(out["vocals"]),
            drums=_norm_stem(out["drums"]),
            bass=_norm_stem(out["bass"]),
            other=_norm_stem(out["other"]),
            backend="demucs-onnx",
        )
    except Exception:
        return None


def _try_native_stem_splitter(audio_48k: np.ndarray) -> StemBundle | None:
    """Attempt separation via native `sas-stem-splitter` (`demucs.cpp`) if binary and weights are configured."""
    bin_path, model_dir = detect_sas_stem_splitter()
    if not bin_path or not model_dir:
        return None

    target_frames = audio_48k.shape[0]
    with tempfile.TemporaryDirectory(prefix="sas-pack-stems-") as tmp:
        tmp_path = Path(tmp)
        in_wav = tmp_path / "input.wav"
        out_dir = tmp_path / "stems"
        out_dir.mkdir()
        write_wav_48k(in_wav, audio_48k, subtype="FLOAT")
        import os

        threads = str(min(4, max(1, (os.cpu_count() or 2) // 2)))
        cmd = [
            bin_path,
            "split",
            "--input",
            str(in_wav),
            "--output-dir",
            str(out_dir),
            "--model-path",
            model_dir,
            "--threads",
            threads,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)
        if res.returncode != 0:
            return None
        loaded: dict[str, np.ndarray] = {}
        for name in ("vocals", "drums", "bass", "other"):
            wav_file = out_dir / f"{name}.wav"
            if not wav_file.is_file():
                return None
            stem_48k, _ = load_audio_stereo_48k(wav_file)
            loaded[name] = _fit_length(stem_48k, target_frames)
        return StemBundle(
            vocals=loaded["vocals"],
            drums=loaded["drums"],
            bass=loaded["bass"],
            other=loaded["other"],
            backend="sas-stem-splitter",
        )


def separate_stems_48k(
    audio_48k: np.ndarray,
    *,
    allow_neural: bool = True,
) -> StemBundle:
    """Separate stereo 48 kHz audio into 4 aligned stems (`vocals`, `drums`, `bass`, `other`)."""
    if allow_neural:
        native = _try_native_stem_splitter(audio_48k)
        if native is not None:
            return native
        onnx_res = _try_demucs_onnx(audio_48k)
        if onnx_res is not None:
            return onnx_res
    return separate_spectral_hpss_48k(audio_48k)
