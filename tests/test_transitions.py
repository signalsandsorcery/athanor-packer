"""Verify bit-exact linear continuity joins, stem-aware DJ vocal-clash prevention, and AI conditioning webhooks."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading

import numpy as np
import soundfile as sf

from athanor_packer.audio_io import TARGET_SR, write_wav_48k
from athanor_packer.mir import SceneMir, LoudnessMetrics, TonalCenter
from athanor_packer.pipeline import pack_song_file
from athanor_packer.sasplay_v3 import read_stored_zip_ordered, render_route_pcm16
from athanor_packer.stems import StemBundle
from athanor_packer.transitions import FADE_FRAMES, synthesize_stem_dj_join


def test_linear_hands_off_playback_preserves_original_song_continuity(
    tmp_path: Path,
    synthetic_song_48k: np.ndarray,
) -> None:
    in_wav = tmp_path / "master.wav"
    out_sasplay = tmp_path / "master.sasplay"
    write_wav_48k(in_wav, synthetic_song_48k)

    res = pack_song_file(in_wav, out_sasplay, transition_mode="stem-dj", allow_neural_stems=False)
    assert res.verification is not None and res.verification.ok

    _order, members = read_stored_zip_ordered(out_sasplay.read_bytes())
    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    rendered_pcm = render_route_pcm16(manifest, members, include_stay=False)
    final_sil = int(manifest["edits"]["finalSilenceFrames"])
    rendered_body = rendered_pcm[: rendered_pcm.size - final_sil * 2].reshape(-1, 2).astype(np.float64) / 32767.0

    # Compare interior frames (excluding 10 ms Silence entrance/exit fades) against original recording!
    cmp_len = min(rendered_body.shape[0], synthetic_song_48k.shape[0]) - 2 * FADE_FRAMES
    a = rendered_body[FADE_FRAMES : FADE_FRAMES + cmp_len, 0]
    b = synthetic_song_48k[FADE_FRAMES : FADE_FRAMES + cmp_len, 0].astype(np.float64)
    corr = float(np.corrcoef(a, b)[0, 1])
    assert corr > 0.9995, f"Expected near-bit-exact linear playback correlation, got {corr}"


def test_stem_dj_prevents_simultaneous_dual_vocal_clash() -> None:
    # Construct two 2-second sections where BOTH have loud active vocals at different frequencies
    frames = 2 * TARGET_SR
    t = np.arange(frames, dtype=np.float32) / float(TARGET_SR)
    vox_a = np.stack([0.45 * np.sin(2.0 * np.pi * 520.0 * t)] * 2, axis=1).astype(np.float32)
    vox_b = np.stack([0.45 * np.sin(2.0 * np.pi * 740.0 * t)] * 2, axis=1).astype(np.float32)
    pad = np.stack([0.10 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=1).astype(np.float32)
    zeros = np.zeros((frames, 2), dtype=np.float32)

    st_a = StemBundle(vocals=vox_a, drums=zeros, bass=zeros, other=pad, backend="test")
    st_b = StemBundle(vocals=vox_b, drums=zeros, bass=zeros, other=pad, backend="test")
    dummy_mir = SceneMir(
        scene_id="a",
        display_name="A",
        role="verse",
        start_frame=0,
        end_frame=frames,
        duration_seconds=2.0,
        bpm=120,
        length_ticks=1920,
        tonal_center=TonalCenter(0, "C", "minor", "C minor", 0.9, 0.0),
        loudness=LoudnessMetrics(-14.0, -14.0, 2.0, -3.0, -3.0),
        energy=0.6,
        valence=0.5,
        density=0.5,
        tension=0.5,
        warmth=0.5,
        pickup_frames=0,
        tail_frames=0,
        vocal_activity_ratio=1.0,
        sub_bass_occupancy=0.0,
        vocal_windows_ticks=[[0, 1920]],
        drum_transient_ticks={"kick": [], "snare": [], "hat": []},
        chords=[],
        tags=["verse", "vocal"],
    )

    overlap = TARGET_SR  # 1 second overlap
    join_audio, kind = synthesize_stem_dj_join(
        scene_a_audio=vox_a + pad,
        scene_b_audio=vox_b + pad,
        stems_a=st_a,
        stems_b=st_b,
        mir_a=dummy_mir,
        mir_b=dummy_mir,
        overlap_frames=overlap,
    )
    assert kind == "stem-dj-blend"
    assert join_audio.shape == (overlap, 2)
    # At exact midpoint (48%-51%), outgoing vocal has faded out before incoming vocal fades in!
    mid_window = join_audio[int(0.47 * overlap) : int(0.51 * overlap), 0]
    mid_rms = float(np.sqrt(np.mean(mid_window ** 2)))
    # If both 0.45-amp vocals clashed in an equal-power fade, midpoint RMS would be ~0.32; vocal guard keeps it low (~pad + soft echo)
    assert mid_rms < 0.22


def test_self_hosted_stable_audio_3_conditioning_webhook_and_provenance(
    tmp_path: Path,
    synthetic_song_48k: np.ndarray,
) -> None:
    """Verify `stable-audio-3` / `webhook` conditioning requests, bar splicing, and `provenance.json` packaging."""
    received_requests: list[dict] = []

    class _MockStableAudioWorker(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req_json = json.loads(self.rfile.read(length).decode("utf-8"))
            received_requests.append(req_json)
            target_f = int(req_json["targetFrames"])
            t = np.arange(target_f, dtype=np.float32) / float(TARGET_SR)
            synth_bridge = np.stack(
                [0.12 * np.sin(2.0 * np.pi * 330.0 * t), 0.12 * np.sin(2.0 * np.pi * 392.0 * t)],
                axis=1,
            )
            buf = io.BytesIO()
            sf.write(buf, synth_bridge, TARGET_SR, format="WAV", subtype="PCM_16")
            wav_bytes = buf.getvalue()
            from hashlib import sha256

            resp = {
                "contract": "runepact.transition-conditioning",
                "requestVersion": 1,
                "sampleRateHz": TARGET_SR,
                "frames": target_f,
                "trimFromFrames": 480,
                "trimToFrames": 480,
                "joinKind": "authored",
                "codec": "wav",
                "sha256": sha256(wav_bytes).hexdigest(),
                "uriOrBase64": "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode("ascii"),
                "provenance": {
                    "model": "stable-audio-3-small-music",
                    "prompt": "Instrumental 2-bar bridge",
                    "generatedAt": "2026-12-29T19:35:00Z",
                },
            }
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockStableAudioWorker)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        in_wav = tmp_path / "song.wav"
        out_sasplay = tmp_path / "ai_song.sasplay"
        write_wav_48k(in_wav, synthetic_song_48k)

        res = pack_song_file(
            in_wav,
            out_sasplay,
            transition_mode="stable-audio-3",
            transition_url=f"http://127.0.0.1:{port}/inpaint",
            max_ai_edges=2,
            allow_neural_stems=False,
        )
        assert res.verification is not None and res.verification.ok
        assert len(received_requests) == 2
        assert received_requests[0]["contract"] == "runepact.transition-conditioning"
        assert received_requests[0]["forbiddenRoles"] == ["vocals"]

        entry_order, members = read_stored_zip_ordered(out_sasplay.read_bytes())
        assert entry_order[-1] == "provenance.json"
        prov = json.loads(members["provenance.json"].decode("utf-8"))
        assert prov["version"] == 1
        assert len(prov["assets"]) == 2
    finally:
        httpd.shutdown()
        httpd.server_close()
