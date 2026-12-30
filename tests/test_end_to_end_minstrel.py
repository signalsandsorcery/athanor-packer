"""End-to-end Minstrel & Gateway conformance test:
Uploads a synthetic `.mp3` song through `athanor-pack` CLI and verifies that the generated `.sasplay` passes:
1. `athanor-pack verify`, `athanor-pack inspect`, and `athanor-pack cut`
2. Optional sibling gateway `publish_check.py --full` when checked out alongside this repository
3. Optional sibling Rust `minstrel-native --offline` (`runepact-reader` + `minstrel-engine` + `wayfinder`) with bit-identical PCM SHA-256
4. Local `<minstrel-player>` web server assets and HTML view.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf

from athanor_packer.audio_io import TARGET_SR, resample_audio
from athanor_packer.cli import main as cli_main
from athanor_packer.sasplay_v3 import verify_sasplay_v3

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PUBLISH_CHECK_PY = Path(
    os.environ.get(
        "SAS_GATEWAY_PUBLISH_CHECK",
        str(WORKSPACE_ROOT / "worktrees/mac-a-platform-p0-gate/sas-gateway/vendor/sasplay/publish_check.py"),
    )
)
MINSTREL_CARGO_TOML = Path(
    os.environ.get(
        "MINSTREL_CARGO_TOML",
        str(WORKSPACE_ROOT / "low-level-components/minstrel-audio-player/Cargo.toml"),
    )
)


def test_end_to_end_mp3_to_minstrel_and_gateway_conformance(
    tmp_path: Path,
    synthetic_song_48k: np.ndarray,
) -> None:
    # 1. Encode synthetic 4-section song as a standard 44.1 kHz MP3 (just like a typical user upload!)
    song_44k = resample_audio(synthetic_song_48k, TARGET_SR, 44_100)
    mp3_path = tmp_path / "Neon Clockwork Demo.mp3"
    sasplay_path = tmp_path / "neon-clockwork.sasplay"
    mir_path = tmp_path / "neon-clockwork.mir.json"
    cut_wav = tmp_path / "reel-15s.wav"
    sf.write(str(mp3_path), song_44k, 44_100, format="MP3")

    # 2. Run `sas-pack song` CLI end-to-end
    rc = cli_main(
        [
            "song",
            str(mp3_path),
            "-o",
            str(sasplay_path),
            "--mir-out",
            str(mir_path),
            "--no-neural-stems",
        ]
    )
    assert rc == 0
    assert sasplay_path.is_file()
    assert mir_path.is_file()

    # Verify CLI inspect, verify, capabilities, and cut subcommands
    assert cli_main(["capabilities"]) == 0
    assert cli_main(["inspect", str(sasplay_path)]) == 0
    assert cli_main(["verify", str(sasplay_path)]) == 0
    assert cli_main(["cut", str(sasplay_path), "--seconds", "15.0", "-o", str(cut_wav)]) == 0
    cut_audio, cut_sr = sf.read(str(cut_wav), always_2d=True)
    assert cut_sr == TARGET_SR and cut_audio.shape == (15 * TARGET_SR, 2)

    py_ver = verify_sasplay_v3(sasplay_path, decode_all=True)
    assert py_ver.ok

    # 3. Verify against live `signalsandsorceryapi.com` gateway `publish_check.py --full`!
    if PUBLISH_CHECK_PY.is_file():
        gw_proc = subprocess.run(
            [sys.executable, "-I", str(PUBLISH_CHECK_PY), str(sasplay_path), "--full"],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert gw_proc.returncode == 0, f"publish_check.py failed: {gw_proc.stdout} {gw_proc.stderr}"
        gw_json = json.loads(gw_proc.stdout.strip())
        assert gw_json["ok"] is True
        assert gw_json["formatVersion"] == 3

    # 4. Verify against sibling Rust `minstrel-native --offline` when present!
    cargo_bin = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
    if MINSTREL_CARGO_TOML.is_file() and Path(cargo_bin).is_file():
        rs_proc = subprocess.run(
            [
                str(cargo_bin),
                "run",
                "--quiet",
                "--manifest-path",
                str(MINSTREL_CARGO_TOML),
                "-p",
                "minstrel-native",
                "--",
                "--offline",
                str(sasplay_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        assert rs_proc.returncode == 0, f"minstrel-native refused archive: {rs_proc.stdout} {rs_proc.stderr}"
        rs_json = json.loads(rs_proc.stdout.strip())
        assert rs_json["status"] == "offline_rendered"
        assert rs_json["frames"] == py_ver.hands_off_frames
        # Bit-for-bit PCM SHA-256 match between Python route renderer and Rust minstrel-engine!
        assert rs_json["pcm_sha256"] == py_ver.hands_off_pcm_sha256


def test_minstrel_local_web_player_endpoints(tmp_path: Path, synthetic_song_48k: np.ndarray) -> None:
    from athanor_packer.audio_io import write_wav_48k
    from athanor_packer.pipeline import pack_song_file
    from athanor_packer.player_server import _PLAYER_JS_PATH, _build_player_html
    from athanor_packer.sasplay_v3 import inspect_sasplay_v3

    in_wav = tmp_path / "short.wav"
    out_sasplay = tmp_path / "short.sasplay"
    write_wav_48k(in_wav, synthetic_song_48k[: 12 * TARGET_SR])
    pack_song_file(in_wav, out_sasplay, transition_mode="fast")

    summary = inspect_sasplay_v3(out_sasplay)
    html = _build_player_html(summary)
    assert "<minstrel-player" in html
    assert _PLAYER_JS_PATH.is_file()
    assert _PLAYER_JS_PATH.stat().st_size > 10_000
