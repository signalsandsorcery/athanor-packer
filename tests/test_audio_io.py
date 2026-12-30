"""Verify zero-system-dependency decoding across WAV, FLAC, MP3, and OGG + exact 4-stem reconstruction."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

from athanor_packer.audio_io import TARGET_SR, load_audio_stereo_48k, resample_audio
from athanor_packer.stems import separate_spectral_hpss_48k


@pytest.mark.parametrize(
    ("ext", "fmt", "subtype", "sr", "mono"),
    [
        ("wav", "WAV", "PCM_16", 44_100, True),
        ("flac", "FLAC", "PCM_16", 44_100, False),
        ("ogg", "OGG", "VORBIS", 48_000, False),
        ("mp3", "MP3", None, 44_100, False),
    ],
)
def test_decode_formats_without_system_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_song_48k: np.ndarray,
    ext: str,
    fmt: str,
    subtype: str | None,
    sr: int,
    mono: bool,
) -> None:
    # Take an 8-second slice and encode at `sr`
    clip_48k = synthetic_song_48k[: 8 * TARGET_SR]
    clip_sr = resample_audio(clip_48k, TARGET_SR, sr)
    if mono:
        clip_sr = clip_sr[:, :1]

    file_path = tmp_path / f"fixture.{ext}"
    write_kw = {"format": fmt}
    if subtype is not None:
        write_kw["subtype"] = subtype
    sf.write(str(file_path), clip_sr, sr, **write_kw)

    # Strip PATH completely so any hidden `ffmpeg` or `ffprobe` subprocess call would immediately fail
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent))

    decoded_48k, info = load_audio_stereo_48k(file_path)
    assert decoded_48k.ndim == 2
    assert decoded_48k.shape[1] == 2
    assert abs(decoded_48k.shape[0] - clip_48k.shape[0]) <= int(0.08 * TARGET_SR)
    assert info.original_sample_rate == sr
    assert info.original_channels == (1 if mono else 2)
    assert info.decoder in {"soundfile", "pyav"}


def test_spectral_hpss_4stem_exact_additive_reconstruction(synthetic_song_48k: np.ndarray) -> None:
    clip = synthetic_song_48k[8 * TARGET_SR : 16 * TARGET_SR]
    stems = separate_spectral_hpss_48k(clip)
    reconstructed = stems.vocals + stems.drums + stems.bass + stems.other
    max_err = float(np.max(np.abs(reconstructed - clip)))
    assert max_err < 1e-5
    # Verify non-trivial energy separated into all 4 functional stems on full-band Verse
    for arr in (stems.vocals, stems.drums, stems.bass, stems.other):
        assert float(np.sqrt(np.mean(arr ** 2))) > 0.005
