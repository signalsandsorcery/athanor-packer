"""Zero-system-dependency multi-format audio loader and 48 kHz resampler.

Uses `soundfile` (which bundles `libsndfile >= 1.2` + `libmpg123` inside its prebuilt PyPI wheel for WAV, FLAC, MP3,
OGG/Vorbis, and AIFF) and falls back to `av` (PyAV prebuilt wheel bundling LGPL FFmpeg for M4A, AAC, Opus, and WebM).
Never invokes `audioread` or an OS-installed `ffmpeg` binary.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import io
from pathlib import Path
from typing import BinaryIO

import numpy as np
from scipy import signal
import soundfile as sf

TARGET_SR = 48_000
CHANNELS = 2


@dataclass(frozen=True)
class AudioSourceInfo:
    """Metadata about the decoded input recording prior to 48 kHz stereo normalization."""

    source_name: str
    sha256: str
    original_sample_rate: int
    original_channels: int
    original_frames: int
    frames_48k: int
    duration_seconds: float
    decoder: str


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample 2D `(frames, channels)` float32 audio with high stopband attenuation."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive (got {orig_sr} -> {target_sr})")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if orig_sr == target_sr or arr.shape[0] == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)

    try:
        import soxr

        out = soxr.resample(arr, orig_sr, target_sr, quality="VHQ")
        return np.ascontiguousarray(out, dtype=np.float32)
    except Exception:
        from math import gcd

        g = gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        out = signal.resample_poly(arr, up, down, axis=0, window=("kaiser", 10.0))
        return np.ascontiguousarray(out, dtype=np.float32)


def normalize_channels_to_stereo(audio: np.ndarray) -> np.ndarray:
    """Convert `(frames, ch)` float32 audio to `(frames, 2)` stereo without clipping energy."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    ch = arr.shape[1]
    if ch == 2:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if ch == 1:
        return np.ascontiguousarray(np.repeat(arr, 2, axis=1), dtype=np.float32)
    if ch < 1:
        raise ValueError("Decoded audio contains 0 channels")

    # Downmix multi-channel (e.g. 5.1) politely to stereo
    left = arr[:, 0].copy()
    right = arr[:, 1].copy()
    if ch >= 3:
        center = arr[:, 2] * np.float32(0.70710678)
        left += center
        right += center
    if ch >= 5:
        left += arr[:, 4] * np.float32(0.70710678)
    if ch >= 6:
        right += arr[:, 5] * np.float32(0.70710678)
    peak = float(max(np.max(np.abs(left)), np.max(np.abs(right)), 1.0))
    if peak > 1.0:
        left /= np.float32(peak)
        right /= np.float32(peak)
    return np.ascontiguousarray(np.stack([left, right], axis=1), dtype=np.float32)


def _decode_with_pyav(raw_bytes: bytes, ext_hint: str | None = None) -> tuple[np.ndarray, int, int]:
    """Decode compressed container bytes (e.g. M4A/AAC/Opus/WebM/MP3) via bundled PyAV wheel."""
    import av

    bio = io.BytesIO(raw_bytes)
    open_kwargs = {}
    if ext_hint:
        clean_ext = ext_hint.lstrip(".").lower()
        if clean_ext in {"m4a", "mp4"}:
            open_kwargs["format"] = "mov,mp4,m4a,3gp,3g2,mj2"
    with av.open(bio, mode="r", **open_kwargs) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("Container has no audio stream")
        stream = audio_streams[0]
        orig_sr = int(stream.rate or TARGET_SR)
        orig_ch = int(stream.channels or 2)
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=orig_sr)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                # planar float32 shape (2, samples) -> (samples, 2)
                arr = out_frame.to_ndarray()
                chunks.append(arr.T.astype(np.float32, copy=False))
        for out_frame in resampler.resample(None):
            arr = out_frame.to_ndarray()
            chunks.append(arr.T.astype(np.float32, copy=False))
    if not chunks:
        raise ValueError("Decoded audio stream is empty")
    joined = np.concatenate(chunks, axis=0)
    return joined, orig_sr, orig_ch


def load_audio_stereo_48k(
    source: str | Path | bytes | BinaryIO,
    *,
    filename_hint: str | None = None,
) -> tuple[np.ndarray, AudioSourceInfo]:
    """Decode an audio file or byte buffer into `(frames, 2)` float32 stereo at 48,000 Hz."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        raw_bytes = path.read_bytes()
        name = path.name
        suffix = path.suffix
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(source)
        name = filename_hint or "memory.audio"
        suffix = Path(name).suffix
    else:
        raw_bytes = source.read()
        name = filename_hint or getattr(source, "name", "stream.audio")
        suffix = Path(str(name)).suffix

    if not raw_bytes:
        raise ValueError(f"Audio input {name!r} is empty (0 bytes)")

    digest = sha256(raw_bytes).hexdigest()
    decoder_used = "soundfile"
    try:
        data, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        orig_ch = int(data.shape[1])
        orig_frames = int(data.shape[0])
    except Exception as sf_err:
        try:
            data, orig_sr, orig_ch = _decode_with_pyav(raw_bytes, ext_hint=suffix)
            orig_frames = int(data.shape[0])
            decoder_used = "pyav"
        except Exception as av_err:
            raise ValueError(
                f"Failed to decode audio {name!r} via bundled libsndfile ({sf_err}) and PyAV ({av_err})"
            ) from av_err

    if orig_frames == 0:
        raise ValueError(f"Audio input {name!r} contains 0 frames")

    # Sanitize NaN/Inf from malformed float WAVs
    if not np.all(np.isfinite(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)

    stereo = normalize_channels_to_stereo(data)
    stereo_48k = resample_audio(stereo, int(orig_sr), TARGET_SR)
    frames_48k = int(stereo_48k.shape[0])
    if frames_48k < 480:
        raise ValueError(f"Audio input {name!r} is too short ({frames_48k} frames at 48 kHz; need >= 480)")

    info = AudioSourceInfo(
        source_name=str(name),
        sha256=digest,
        original_sample_rate=int(orig_sr),
        original_channels=orig_ch,
        original_frames=orig_frames,
        frames_48k=frames_48k,
        duration_seconds=round(frames_48k / float(TARGET_SR), 6),
        decoder=decoder_used,
    )
    return stereo_48k, info


def float32_to_pcm16_interleaved(audio_48k: np.ndarray) -> np.ndarray:
    """Convert `(frames, 2)` float32 audio in `[-1.0, 1.0]` to 1D interleaved `int16` PCM (`frames * 2`)."""
    arr = np.asarray(audio_48k, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != CHANNELS:
        raise ValueError(f"Expected (frames, 2) stereo array, got shape {arr.shape}")
    scaled = np.rint(arr * 32767.0)
    clamped = np.clip(scaled, -32768.0, 32767.0).astype(np.int16)
    return np.ascontiguousarray(clamped.reshape(-1), dtype=np.int16)


def pcm16_interleaved_to_float32(pcm: np.ndarray) -> np.ndarray:
    """Convert 1D interleaved `int16` stereo samples back to `(frames, 2)` float32."""
    arr = np.asarray(pcm, dtype=np.int16)
    if arr.size % CHANNELS != 0:
        raise ValueError("Interleaved stereo PCM16 length must be even")
    return (arr.reshape(-1, CHANNELS).astype(np.float32)) / np.float32(32768.0)


def write_wav_48k(path: str | Path, audio: np.ndarray, *, subtype: str = "PCM_16") -> None:
    """Write `(frames, 2)` float32 or 1D interleaved `int16` stereo audio to a 48 kHz WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio)
    if arr.ndim == 1 and arr.dtype == np.int16:
        arr = arr.reshape(-1, CHANNELS)
    sf.write(str(out_path), arr, TARGET_SR, subtype=subtype)
