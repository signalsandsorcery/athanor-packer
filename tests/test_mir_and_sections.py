"""Verify beat/downbeat tracking, section splitting constraints, MIR extraction, and --dump-plan / --from-plan."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from athanor_packer.audio_io import TARGET_SR, write_wav_48k
from athanor_packer.mir import extract_song_mir, measure_bs1770_loudness
from athanor_packer.pipeline import pack_song_file
from athanor_packer.rhythm_and_sections import (
    MAX_SAFE_SCENE_FRAMES,
    MOST_SCENES,
    TICK_SCALE,
    extract_rhythm_grid,
    split_sections,
)
from athanor_packer.stems import separate_spectral_hpss_48k


def test_bs1770_loudness_calibration_sine() -> None:
    # Full-scale 1 kHz stereo sine (amplitude 1.0 in both L and R) has theoretical ~ -0.69 + 3.01 - 3.01 LUFS
    # At amplitude 0.25 (-12.04 dBFS peak), 4 seconds stereo 1 kHz sine:
    t = np.arange(4 * TARGET_SR, dtype=np.float64) / float(TARGET_SR)
    sine = (0.25 * np.sin(2.0 * math.pi * 1000.0 * t)).astype(np.float32)
    stereo = np.stack([sine, sine], axis=1)
    metrics = measure_bs1770_loudness(stereo)
    assert -14.0 <= metrics.integrated_lufs <= -10.5
    assert -12.3 <= metrics.true_peak_dbtp <= -11.8


def test_beat_grid_sections_and_mir_on_four_section_song(synthetic_song_48k: np.ndarray) -> None:
    stems = separate_spectral_hpss_48k(synthetic_song_48k)
    grid = extract_rhythm_grid(synthetic_song_48k, stems=stems)

    # Synthetic fixture is 120.0 BPM in 4/4
    assert 117.5 <= grid.bpm <= 122.5
    assert grid.beats_per_bar in {3, 4}
    assert np.all(np.diff(grid.beat_frames) > 0)

    sections = split_sections(synthetic_song_48k, grid, stems=stems, min_scenes=3, max_scenes=8)
    assert 3 <= len(sections) <= 8

    # Verify contiguous tick-exact quantization
    for idx, sec in enumerate(sections):
        if idx > 0:
            assert sec.start_frame == sections[idx - 1].end_frame
        assert sec.frames <= MAX_SAFE_SCENE_FRAMES
        whole = (sec.frames * sec.bpm) // TICK_SCALE
        over = (sec.frames * sec.bpm) % TICK_SCALE
        assert (over < sec.bpm and whole == sec.length_ticks) or (
            TICK_SCALE - over < sec.bpm and (whole + 1) == sec.length_ticks
        )

    mir = extract_song_mir(synthetic_song_48k, grid, sections, stems=stems)
    # C minor shares key signature with Eb major
    assert mir.tonal_center.label in {"C minor", "Eb major", "G minor", "Ab major"}
    energies = [s.energy for s in mir.scenes]
    # Peak section (Chorus) must have higher energy than opening Intro
    assert max(energies) > energies[0] + 0.15
    assert all(len(s.chords) >= 1 for s in mir.scenes)
    assert all(len(s.tags) >= 2 for s in mir.scenes)


def test_long_track_subdivision_and_15_scene_cap() -> None:
    # Construct a 135-second stereo track (> 120s single-scene limit) -> must auto-subdivide below 115s per scene
    frames_135s = 135 * TARGET_SR
    t = np.arange(frames_135s, dtype=np.float32) / float(TARGET_SR)
    tone = (0.15 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    long_audio = np.stack([tone, tone], axis=1)

    grid = extract_rhythm_grid(long_audio, bpm_override=120.0, meter_override="4/4")
    sections = split_sections(long_audio, grid, stems=None, min_scenes=3, max_scenes=MOST_SCENES)
    assert 3 <= len(sections) <= MOST_SCENES
    assert all(sec.frames <= MAX_SAFE_SCENE_FRAMES for sec in sections)


def test_dump_plan_and_from_plan_override(tmp_path: Path, synthetic_song_48k: np.ndarray) -> None:
    import json

    in_wav = tmp_path / "song.wav"
    plan_json = tmp_path / "plan.json"
    out_sasplay = tmp_path / "edited.sasplay"
    write_wav_48k(in_wav, synthetic_song_48k)

    # Step 1: dump plan only
    res1 = pack_song_file(in_wav, None, transition_mode="fast", dump_plan_path=plan_json)
    assert res1.output_path is None
    assert plan_json.is_file()

    # Step 2: edit section names & nudge boundary timestamp in plan.json
    plan_data = json.loads(plan_json.read_text(encoding="utf-8"))
    plan_data["songId"] = "custom-edited-id"
    plan_data["sections"][0]["displayName"] = "Custom Prelude"
    plan_data["sections"][0]["id"] = "custom-prelude"
    plan_json.write_text(json.dumps(plan_data, indent=2), encoding="utf-8")

    # Step 3: build .sasplay from edited plan
    res2 = pack_song_file(in_wav, out_sasplay, transition_mode="fast", from_plan_path=plan_json)
    assert out_sasplay.is_file()
    assert res2.song_id == "custom-edited-id"
    assert res2.sections[0].scene_id == "custom-prelude"
    assert res2.sections[0].display_name == "Custom Prelude"
    assert res2.verification is not None and res2.verification.ok
