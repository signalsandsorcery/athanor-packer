"""End-to-end Song-to-`.sasplay` orchestration pipeline (`athanor_packer.pipeline`)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any

from .audio_io import AudioSourceInfo, load_audio_stereo_48k
from .mir import SongMirReport, extract_song_mir
from .plan import export_song_plan_dict, load_sections_from_plan, write_plan_json
from .rhythm_and_sections import RhythmGrid, SectionSpan, extract_rhythm_grid, split_sections
from .sasplay_v3 import VerificationReport, assemble_sasplay_v3_bytes, verify_sasplay_v3
from .stems import StemBundle, separate_stems_48k
from .transitions import StaySelection, SynthesizedJoin, synthesize_all_transitions_and_stay


@dataclass
class PackPipelineResult:
    """Complete output of an automated song-to-`.sasplay` run."""

    song_id: str
    output_path: Path | None
    source_info: AudioSourceInfo
    rhythm: RhythmGrid
    sections: list[SectionSpan]
    mir: SongMirReport
    stay: StaySelection | None
    verification: VerificationReport | None
    plan_dict: dict[str, Any]
    elapsed_seconds: float

    def summary_dict(self) -> dict[str, Any]:
        return {
            "songId": self.song_id,
            "outputPath": str(self.output_path) if self.output_path else None,
            "elapsedSeconds": round(self.elapsed_seconds, 3),
            "decoder": self.source_info.decoder,
            "stemBackend": self.mir.stem_backend,
            "bpm": self.rhythm.bpm,
            "meter": self.rhythm.meter,
            "tonalCenter": self.mir.tonal_center.label,
            "integratedLufs": self.mir.loudness.integrated_lufs,
            "truePeakDbtp": self.mir.loudness.true_peak_dbtp,
            "scenesCount": len(self.sections),
            "scenes": [
                {
                    "id": s.scene_id,
                    "displayName": s.display_name,
                    "role": s.role,
                    "seconds": round(s.duration_seconds, 3),
                    "energy": m.energy,
                    "tags": m.tags,
                }
                for s, m in zip(self.sections, self.mir.scenes)
            ],
            "verification": (
                {
                    "ok": self.verification.ok,
                    "bytes": self.verification.bytes_size,
                    "joinsCount": self.verification.joins_count,
                    "handsOffSeconds": self.verification.hands_off_seconds,
                    "handsOffPcmSha256": self.verification.hands_off_pcm_sha256,
                }
                if self.verification
                else None
            ),
        }


def derive_song_id(raw_name: str) -> str:
    """Derive a Runepact-compliant `1..=24` lowercase ASCII `[a-z0-9-]` song identifier."""
    stem = Path(raw_name).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    if not slug or slug == "silence":
        slug = "uploaded-song"
    return slug[:24].rstrip("-") or "uploaded-song"


def pack_song_file(
    input_audio: str | Path,
    output_sasplay: str | Path | None = None,
    *,
    song_id: str | None = None,
    transition_mode: str = "stem-dj",
    transition_url: str | None = None,
    min_scenes: int = 3,
    max_scenes: int = 12,
    bpm_override: float | None = None,
    meter_override: str | None = None,
    allow_neural_stems: bool = True,
    max_ai_edges: int = 10,
    dump_plan_path: str | Path | None = None,
    from_plan_path: str | Path | None = None,
    mir_out_path: str | Path | None = None,
    seed: int = 42,
) -> PackPipelineResult:
    """Execute the full decode -> stems -> beat/sections -> MIR -> transitions -> `.sasplay` v3 pipeline."""
    t0 = time.perf_counter()
    audio_48k, src_info = load_audio_stereo_48k(input_audio)
    resolved_id = derive_song_id(song_id or src_info.source_name)

    use_stems = transition_mode != "fast"
    stems: StemBundle | None = (
        separate_stems_48k(audio_48k, allow_neural=allow_neural_stems) if use_stems else None
    )

    grid = extract_rhythm_grid(
        audio_48k,
        stems=stems,
        bpm_override=bpm_override,
        meter_override=meter_override,
    )

    if from_plan_path is not None:
        plan_song_id, sections = load_sections_from_plan(from_plan_path, grid, audio_48k.shape[0])
        if song_id is None and plan_song_id:
            resolved_id = derive_song_id(plan_song_id)
    else:
        sections = split_sections(
            audio_48k,
            grid,
            stems=stems,
            min_scenes=min_scenes,
            max_scenes=max_scenes,
        )

    mir = extract_song_mir(audio_48k, grid, sections, stems=stems)
    plan_dict = export_song_plan_dict(resolved_id, src_info, grid, sections, mir)

    if dump_plan_path is not None:
        write_plan_json(dump_plan_path, plan_dict)

    if mir_out_path is not None:
        mp = Path(mir_out_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(mir.to_dict(), indent=2) + "\n", encoding="utf-8")

    out_path: Path | None = None
    stay_sel: StaySelection | None = None
    ver_report: VerificationReport | None = None

    if output_sasplay is not None:
        order = list(range(len(sections)))
        scene_pcms, joins, stay_sel = synthesize_all_transitions_and_stay(
            audio_48k=audio_48k,
            sections=sections,
            mir=mir,
            stems=stems,
            order=order,
            mode=transition_mode,
            transition_url=transition_url,
            max_ai_edges=max_ai_edges,
            seed=seed,
        )
        archive_bytes = assemble_sasplay_v3_bytes(
            song_id=resolved_id,
            sections=sections,
            mir=mir,
            grid=grid,
            scene_pcms=scene_pcms,
            joins=joins,
            stay=stay_sel,
            order=order,
        )
        ver_report = verify_sasplay_v3(archive_bytes, decode_all=True)
        out_path = Path(output_sasplay)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(archive_bytes)

    elapsed = time.perf_counter() - t0
    return PackPipelineResult(
        song_id=resolved_id,
        output_path=out_path,
        source_info=src_info,
        rhythm=grid,
        sections=sections,
        mir=mir,
        stay=stay_sel,
        verification=ver_report,
        plan_dict=plan_dict,
        elapsed_seconds=elapsed,
    )
