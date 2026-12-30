"""Human-editable JSON Section & MIR Plan (`--dump-plan` / `--from-plan`).

Allows users (or the future `signalsandsorceryapi.com` review UI) to inspect and tweak section names, tags, or cut
timestamps (`startSec` / `endSec` or `startFrame` / `endFrame`) without re-running stem separation from scratch, while
automatically re-enforcing `.sasplay` v3's 960-PPQ tick quantization, 1..=15 scene count, and <=115 s scene length.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from .audio_io import TARGET_SR, AudioSourceInfo
from .mir import SongMirReport
from .rhythm_and_sections import (
    MAX_SAFE_SCENE_FRAMES,
    MOST_SCENES,
    RhythmGrid,
    SectionSpan,
    valid_tick_frames_near,
)

PLAN_VERSION = 1


def export_song_plan_dict(
    song_id: str,
    source_info: AudioSourceInfo,
    grid: RhythmGrid,
    sections: list[SectionSpan],
    mir: SongMirReport,
) -> dict[str, Any]:
    """Serialize detected sections and MIR summary into an editable JSON document."""
    rows = []
    for sec, smir in zip(sections, mir.scenes):
        rows.append(
            {
                "id": sec.scene_id,
                "displayName": sec.display_name,
                "role": sec.role,
                "startFrame": sec.start_frame,
                "endFrame": sec.end_frame,
                "startSec": round(sec.start_frame / float(TARGET_SR), 4),
                "endSec": round(sec.end_frame / float(TARGET_SR), 4),
                "bpm": sec.bpm,
                "lengthTicks": sec.length_ticks,
                "energy": smir.energy,
                "valence": smir.valence,
                "tags": smir.tags,
            }
        )
    return {
        "planVersion": PLAN_VERSION,
        "songId": song_id,
        "source": {
            "name": source_info.source_name,
            "sha256": source_info.sha256,
            "sampleRateHz": TARGET_SR,
            "frames48k": source_info.frames_48k,
            "durationSeconds": source_info.duration_seconds,
        },
        "rhythm": {
            "bpm": grid.bpm,
            "bpmInt": grid.bpm_int,
            "meter": grid.meter,
            "beatsPerBar": grid.beats_per_bar,
        },
        "tonalCenter": mir.tonal_center.label,
        "integratedLufs": mir.loudness.integrated_lufs,
        "sections": rows,
    }


def write_plan_json(path: str | Path, plan_dict: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan_dict, indent=2) + "\n", encoding="utf-8")


def load_sections_from_plan(
    plan_path: str | Path,
    grid: RhythmGrid,
    total_frames: int,
) -> tuple[str | None, list[SectionSpan]]:
    """Parse an edited `plan.json` and reconcile its section cuts to contiguous 960-PPQ tick boundaries."""
    raw = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("planVersion") != PLAN_VERSION:
        raise ValueError(f"Unsupported planVersion in {plan_path} (expected {PLAN_VERSION})")

    sec_rows = raw.get("sections")
    if not isinstance(sec_rows, list) or not (1 <= len(sec_rows) <= MOST_SCENES):
        raise ValueError(f"Plan sections must be a list of 1 to {MOST_SCENES} items")

    song_id = raw.get("songId") if isinstance(raw.get("songId"), str) else None
    used_ids: set[str] = set()
    sections: list[SectionSpan] = []
    cursor = 0

    for idx, row in enumerate(sec_rows):
        if not isinstance(row, dict):
            raise ValueError(f"Plan section #{idx} must be an object")
        raw_id = str(row.get("id") or f"scene-{idx + 1}").lower()
        clean_id = re.sub(r"[^a-z0-9-]+", "-", raw_id).strip("-")[:24] or f"scene-{idx + 1}"
        if clean_id == "silence" or clean_id in used_ids:
            clean_id = f"scene-{idx + 1}"
        used_ids.add(clean_id)

        dname = str(row.get("displayName") or clean_id.replace("-", " ").title())
        role = str(row.get("role") or "section")
        bpm = int(max(1, min(999, int(row.get("bpm") or grid.bpm_int))))

        # Allow editing either `endFrame` or `endSec`!
        orig_start_f = int(row.get("startFrame", -1))
        orig_end_f = int(row.get("endFrame", -1))
        has_sec = "endSec" in row and "startSec" in row
        if has_sec and (orig_end_f <= orig_start_f or abs(float(row["endSec"]) * TARGET_SR - orig_end_f) > 240):
            target_end = int(round(float(row["endSec"]) * TARGET_SR))
        elif orig_end_f > cursor:
            target_end = orig_end_f
        else:
            target_end = total_frames if idx == len(sec_rows) - 1 else (cursor + (total_frames - cursor) // (len(sec_rows) - idx))

        if idx == len(sec_rows) - 1:
            target_end = max(cursor + 480, total_frames)

        desired_len = max(480, min(MAX_SAFE_SCENE_FRAMES, target_end - cursor))
        q_len, q_ticks = valid_tick_frames_near(desired_len, bpm)
        sf_i, ef_i = cursor, cursor + q_len
        cursor = ef_i

        b_loc = [int(b - sf_i) for b in grid.beat_frames if sf_i <= int(b) < ef_i]
        db_loc = [int(d - sf_i) for d in grid.downbeat_frames if sf_i <= int(d) < ef_i]

        sections.append(
            SectionSpan(
                index=idx,
                scene_id=clean_id,
                display_name=dname,
                role=role,
                cluster_id=idx,
                start_frame=sf_i,
                end_frame=ef_i,
                bpm=bpm,
                length_ticks=q_ticks,
                beat_frames_local=b_loc,
                downbeat_frames_local=db_loc,
            )
        )

    return song_id, sections
