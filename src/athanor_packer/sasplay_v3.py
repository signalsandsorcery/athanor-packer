"""Runepact `.sasplay` v3 FLAC encoder, stored-ZIP assembler, route renderer, and conformance verifier.

Produces archives 100% compliant with:
- Rust `runepact-reader` & `minstrel-engine` (`proposalVersion: 3`, `large-archive-v1`, 4096-sample FLAC blocks,
  `STREAMINFO`-only profile, chunked SHA-256 tables, `provenance.json`, `SceneMeta`, `extensionsUsed`).
- Gateway `publish_check.py` & `stream_reference.py` (hands-off play-order stored ZIP layout, symmetric bridge/fade
  trims, `Stay` inside trim bounds, zero unreferenced archive members).
- Browser `<minstrel-player>` Web Component (`tags`, `displayName`, `bpm`, `artistStay`, `treatments`).
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from hashlib import md5, sha256
import io
import json
import math
from pathlib import Path
from struct import pack as spack, unpack as sunpack
from typing import Any
import wave
import zlib

import numpy as np

from .mir import SceneMir, SongMirReport
from .rhythm_and_sections import PPQ, RhythmGrid, SectionSpan
from .transitions import FADE_FRAMES, StaySelection, SynthesizedJoin

RATE = 48_000
CHANNELS = 2
BITS = 16
BLOCK = 4096
CHUNK_BYTES = 1 << 20
CHUNK_BLOCKS = 128
PLAIN_SCENE = 1_536_000
PLAIN_ROUTE = 5_000_000
PLAIN_PLACES = 8


def _crc_table(poly: int, width: int) -> list[int]:
    top, mask, table = 1 << (width - 1), (1 << width) - 1, []
    for byte in range(256):
        crc = byte << (width - 8)
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & mask if crc & top else (crc << 1) & mask
        table.append(crc)
    return table


_CRC8 = _crc_table(0x07, 8)
_CRC16 = _crc_table(0x8005, 16)


def _crc8(data: bytes | bytearray) -> int:
    crc = 0
    for b in data:
        crc = _CRC8[crc ^ b]
    return crc


def _crc16(data: bytes | bytearray) -> int:
    crc = 0
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC16[(crc >> 8) ^ b]
    return crc


def _utf8_number(number: int) -> bytes:
    if number < 0x80:
        return bytes([number])
    count = next(n for n in range(2, 8) if number < (1 << (5 * n + 1)))
    tail = [0x80 | ((number >> (6 * i)) & 0x3F) for i in reversed(range(count - 1))]
    lead = ((0xFF << (8 - count)) & 0xFF) | (number >> (6 * (count - 1)))
    return bytes([lead, *tail])


class _FastBitWriter:
    """Byte-buffered bit writer optimized for Rice-coded 4096-sample FLAC subframes."""

    __slots__ = ("_buf", "_acc", "_bits")

    def __init__(self) -> None:
        self._buf = bytearray()
        self._acc = 0
        self._bits = 0

    def write_uint(self, value: int, width: int) -> None:
        if width <= 0:
            return
        self._acc = (self._acc << width) | (value & ((1 << width) - 1))
        self._bits += width
        while self._bits >= 8:
            self._bits -= 8
            self._buf.append((self._acc >> self._bits) & 0xFF)
        self._acc &= (1 << self._bits) - 1

    def write_sint(self, value: int, width: int) -> None:
        self.write_uint(value & ((1 << width) - 1), width)

    def write_unary(self, zeros: int) -> None:
        while zeros >= 16:
            self.write_uint(0, 16)
            zeros -= 16
        self.write_uint(1, zeros + 1)

    def write_rice_partition_order0(self, folded_arr: np.ndarray, k: int) -> None:
        """Fast loop over pre-folded NumPy unsigned Rice residuals."""
        acc = self._acc
        bits = self._bits
        buf = self._buf
        mask = (1 << k) - 1
        if k > 0:
            qs = (folded_arr >> k).tolist()
            rs = (folded_arr & mask).tolist()
            for q, r in zip(qs, rs):
                while q >= 16:
                    acc = (acc << 16)
                    bits += 16
                    while bits >= 8:
                        bits -= 8
                        buf.append((acc >> bits) & 0xFF)
                    acc &= (1 << bits) - 1
                    q -= 16
                width = q + 1 + k
                val = (1 << k) | r
                acc = (acc << width) | val
                bits += width
                while bits >= 8:
                    bits -= 8
                    buf.append((acc >> bits) & 0xFF)
                acc &= (1 << bits) - 1
        else:
            for q in folded_arr.tolist():
                while q >= 16:
                    acc = (acc << 16)
                    bits += 16
                    while bits >= 8:
                        bits -= 8
                        buf.append((acc >> bits) & 0xFF)
                    acc &= (1 << bits) - 1
                    q -= 16
                acc = (acc << (q + 1)) | 1
                bits += q + 1
                while bits >= 8:
                    bits -= 8
                    buf.append((acc >> bits) & 0xFF)
                acc &= (1 << bits) - 1
        self._acc = acc
        self._bits = bits

    def to_bytes(self) -> bytes:
        if self._bits:
            self.write_uint(0, 8 - self._bits)
        return bytes(self._buf)


def _encode_subframe_np(bw: _FastBitWriter, ch_samples: np.ndarray, bps: int) -> None:
    """Encode one 1D `int64` channel block (`<= 4096` samples) into an RFC 9639 FLAC subframe."""
    first = int(ch_samples[0])
    if bool(np.all(ch_samples == first)):
        # CONSTANT subframe
        bw.write_uint(0, 1)
        bw.write_uint(0, 6)
        bw.write_uint(0, 1)
        bw.write_sint(first, bps)
        return

    # Check wasted low bits via bitwise OR
    or_mask = int(np.bitwise_or.reduce(np.abs(ch_samples)))
    wasted = 0
    if or_mask > 0:
        while wasted < 14 and (or_mask & (1 << wasted)) == 0:
            wasted += 1

    eff_bps = bps - wasted
    shifted = (ch_samples >> wasted) if wasted > 0 else ch_samples
    n = shifted.size

    if n >= 4:
        # Compare FIXED order 1 vs FIXED order 2 predictor in vectorized NumPy
        res1 = shifted[1:] - shifted[:-1]
        res2 = shifted[2:] - 2 * shifted[1:-1] + shifted[:-2]
        m1 = float(np.mean(np.abs(res1)))
        m2 = float(np.mean(np.abs(res2)))
        if m2 < m1 * 0.88 and n >= 8:
            order = 2
            res = res2
            mean_abs = m2
        else:
            order = 1
            res = res1
            mean_abs = m1

        k = 0
        while k < 14 and (1 << k) < mean_abs:
            k += 1
        folded = np.where(res >= 0, res << 1, (-res << 1) - 1)
        max_q = int(np.max(folded >> k)) if folded.size > 0 else 0
        if max_q < 256:
            bw.write_uint(0, 1)
            bw.write_uint(0x08 | order, 6)
            if wasted:
                bw.write_uint(1, 1)
                bw.write_unary(wasted - 1)
            else:
                bw.write_uint(0, 1)
            for warm_idx in range(order):
                bw.write_sint(int(shifted[warm_idx]), eff_bps)
            bw.write_uint(0, 2)  # Rice method 0
            bw.write_uint(0, 4)  # partition order 0
            bw.write_uint(k, 4)
            bw.write_rice_partition_order0(folded, k)
            return

    # Fallback: VERBATIM subframe
    bw.write_uint(0, 1)
    bw.write_uint(1, 6)
    if wasted:
        bw.write_uint(1, 1)
        bw.write_unary(wasted - 1)
    else:
        bw.write_uint(0, 1)
    mask = (1 << eff_bps) - 1
    for s in shifted.tolist():
        bw.write_uint(int(s) & mask, eff_bps)


def encode_flac_48k_stereo16(pcm16_interleaved: np.ndarray) -> tuple[bytes, list[tuple[int, int, int]]]:
    """Encode interleaved 48 kHz stereo `int16` PCM into `STREAMINFO`-only 4096-block FLAC bytes + block index."""
    arr = np.ascontiguousarray(pcm16_interleaved, dtype="<i2")
    if arr.size == 0 or arr.size % 2 != 0:
        raise ValueError("FLAC encoder requires non-empty stereo int16 pairs")
    total_frames = arr.size // 2
    pcm_md5 = md5(arr.tobytes()).digest()

    stereo = arr.reshape(-1, 2).astype(np.int64)
    out = bytearray(b"fLaC")
    out.extend(bytes([0x80, 0x00, 0x00, 34]))  # last=1, STREAMINFO, 34 bytes
    streaminfo_pos = len(out)
    out.extend(b"\x00" * 34)

    blocks: list[tuple[int, int, int]] = []
    min_frame_bytes = 1 << 30
    max_frame_bytes = 0
    min_block = BLOCK
    max_block = 0

    frame_number = 0
    for sample_offset in range(0, total_frames, BLOCK):
        n = min(BLOCK, total_frames - sample_offset)
        min_block = min(min_block, n)
        max_block = max(max_block, n)

        blk = stereo[sample_offset : sample_offset + n]
        left = blk[:, 0]
        right = blk[:, 1]
        side = left - right

        use_left_side = False
        if n >= 4:
            ind_rough = int(np.sum(np.abs(right[1:] - right[:-1])))
            ls_rough = int(np.sum(np.abs(side[1:] - side[:-1])))
            use_left_side = ls_rough < ind_rough

        header = bytearray(b"\xFF\xF8")
        bs_code = 0x0C if n == 4096 else 0x07
        header.append((bs_code << 4) | 0x0A)  # 48 kHz
        ch_code = 0x08 if use_left_side else 0x01
        header.append((ch_code << 4) | (0x04 << 1))  # 16-bit
        header.extend(_utf8_number(frame_number))
        if bs_code == 0x07:
            header.extend(spack(">H", n - 1))
        header.append(_crc8(header))

        bw = _FastBitWriter()
        if use_left_side:
            _encode_subframe_np(bw, left, 16)
            _encode_subframe_np(bw, side, 17)
        else:
            _encode_subframe_np(bw, left, 16)
            _encode_subframe_np(bw, right, 16)

        raw_frame = bytes(header) + bw.to_bytes()
        full_frame = raw_frame + spack(">H", _crc16(raw_frame))
        offset = len(out)
        out.extend(full_frame)
        blocks.append((offset, len(full_frame), sample_offset))
        min_frame_bytes = min(min_frame_bytes, len(full_frame))
        max_frame_bytes = max(max_frame_bytes, len(full_frame))
        frame_number += 1

    if total_frames <= BLOCK:
        min_block = max_block = total_frames
    si = bytearray()
    si.extend(spack(">HH", BLOCK if total_frames >= BLOCK else min_block, BLOCK if total_frames > BLOCK else max_block))
    si.extend(min_frame_bytes.to_bytes(3, "big"))
    si.extend(max_frame_bytes.to_bytes(3, "big"))
    packed_64 = (
        (RATE << 44)
        | ((CHANNELS - 1) << 41)
        | ((BITS - 1) << 36)
        | (total_frames & ((1 << 36) - 1))
    )
    si.extend(spack(">Q", packed_64))
    si.extend(pcm_md5)
    out[streaminfo_pos : streaminfo_pos + 34] = si
    return bytes(out), blocks


def build_chunks_table(flac_bytes: bytes, blocks: list[tuple[int, int, int]]) -> list[list[object]]:
    """Build `large-archive-v1` `[[sha256, firstSample, byteLen], ...]` chunk descriptors."""
    rows: list[list[object]] = []
    from_byte = 0
    first_idx = 0
    for idx, (offset, length, _sample) in enumerate(blocks):
        end_byte = offset + length
        is_last = idx + 1 == len(blocks)
        if not is_last:
            next_end = blocks[idx + 1][0] + blocks[idx + 1][1]
            full = (next_end - from_byte > CHUNK_BYTES) or (idx + 1 - first_idx == CHUNK_BLOCKS)
        else:
            full = True
        if full:
            start_sample = blocks[first_idx][2]
            digest = sha256(flac_bytes[from_byte:end_byte]).hexdigest()
            rows.append([digest, start_sample, end_byte - from_byte])
            from_byte = end_byte
            first_idx = idx + 1
    return rows


def build_stored_zip(entries: list[tuple[str, bytes]]) -> bytes:
    """Write a strict unflagged, uncompressed (`ZIP_STORED`, no ZIP64, no extra bytes) `.sasplay` archive."""
    body = bytearray()
    central = bytearray()
    for name, payload in entries:
        name_bytes = name.encode("ascii")
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        size = len(payload)
        local_offset = len(body)
        # Local file header (30 bytes)
        body.extend(
            spack(
                "<4sHHHHHIIIHH",
                b"PK\x03\x04",
                20,
                0,
                0,
                0,
                0,
                crc,
                size,
                size,
                len(name_bytes),
                0,
            )
        )
        body.extend(name_bytes)
        body.extend(payload)
        # Central directory header (46 bytes)
        central.extend(
            spack(
                "<4sHHHHHHIIIHHHHHII",
                b"PK\x01\x02",
                20,
                20,
                0,
                0,
                0,
                0,
                crc,
                size,
                size,
                len(name_bytes),
                0,
                0,
                0,
                0,
                0,
                local_offset,
            )
        )
        central.extend(name_bytes)

    cd_offset = len(body)
    cd_size = len(central)
    body.extend(central)
    body.extend(
        spack(
            "<4sHHHHIIH",
            b"PK\x05\x06",
            0,
            0,
            len(entries),
            len(entries),
            cd_size,
            cd_offset,
            0,
        )
    )
    if len(body) >= (1 << 32):
        raise ValueError("Archive exceeds 4 GiB stored-ZIP bound")
    return bytes(body)


def _schema_join_kind(internal_kind: str) -> str:
    if internal_kind in {"stem-dj-riser", "fast-filter-riser", "fast-filter-drop"}:
        return "filter-sweep"
    if internal_kind in {"stem-dj-blend", "fast-fade"}:
        return "equal-power"
    return "authored"


def assemble_sasplay_v3_bytes(
    *,
    song_id: str,
    sections: list[SectionSpan],
    mir: SongMirReport,
    grid: RhythmGrid,
    scene_pcms: list[np.ndarray],
    joins: list[SynthesizedJoin],
    stay: StaySelection,
    order: list[int],
    final_silence_frames: int = 12_000,
) -> bytes:
    """Encode all FLAC members and assemble a complete `.sasplay` v3 archive."""
    n = len(sections)
    join_by_pair = {(j.from_idx, j.to_idx): j for j in joins}

    # Measure hands-off route + stay frames to determine plain vs large-archive-v1
    route_frames = final_silence_frames + (stay.end_frame - stay.start_frame)
    prev: int | None = None
    prev_trim = 0
    for after in [*order, None]:
        j = join_by_pair[(prev, after)]
        route_frames += j.frames
        if prev is not None:
            route_frames += (scene_pcms[prev].size // CHANNELS) - prev_trim - j.trim_frames
        prev = after
        prev_trim = j.trim_frames

    has_ai_provenance = any(j.provenance is not None for j in joins)
    large = (
        n != 3
        or len(order) > PLAIN_PLACES
        or route_frames > PLAIN_ROUTE
        or has_ai_provenance
        or any((pcm.size // CHANNELS) > PLAIN_SCENE for pcm in scene_pcms)
    )

    assets: dict[str, dict[str, Any]] = {}
    encoded_members: dict[str, bytes] = {}
    provenance_assets: dict[str, dict[str, Any]] = {}

    # 1. Encode scene clips
    for idx, sec in enumerate(sections):
        aid = f"clip-{sec.scene_id}"
        flac_bytes, blocks = encode_flac_48k_stereo16(scene_pcms[idx])
        pin: dict[str, Any] = {
            "codec": "flac",
            "frames": int(scene_pcms[idx].size // CHANNELS),
            "path": f"audio/{aid}.flac",
            "sha256": sha256(flac_bytes).hexdigest(),
        }
        if large:
            pin["chunks"] = build_chunks_table(flac_bytes, blocks)
        assets[aid] = pin
        encoded_members[aid] = flac_bytes

    # 2. Encode directed transition joins
    placed_ids: dict[tuple[int | None, int | None], str] = {}
    for j in joins:
        from_name = sections[j.from_idx].scene_id if j.from_idx is not None else "silence"
        to_name = sections[j.to_idx].scene_id if j.to_idx is not None else "silence"
        aid = f"{from_name}-to-{to_name}"
        placed_ids[(j.from_idx, j.to_idx)] = aid
        flac_bytes, blocks = encode_flac_48k_stereo16(j.pcm16_interleaved)
        digest = sha256(flac_bytes).hexdigest()
        pin = {
            "codec": "flac",
            "frames": j.frames,
            "path": f"audio/{aid}.flac",
            "sha256": digest,
        }
        if large:
            pin["chunks"] = build_chunks_table(flac_bytes, blocks)
        assets[aid] = pin
        encoded_members[aid] = flac_bytes
        if j.provenance is not None and large:
            provenance_assets[aid] = {
                "model": str(j.provenance["model"])[:64],
                "prompt": str(j.provenance["prompt"])[:4096],
                "generatedAt": str(j.provenance["generatedAt"]),
                "sourceOptionSha256": str(j.provenance["sourceOptionSha256"]),
                "approvedBridgeSha256": digest,
            }

    def _endpoint(idx: int | None) -> dict[str, str]:
        if idx is None:
            return {"kind": "silence"}
        return {"kind": "scene", "songId": song_id, "sceneId": sections[idx].scene_id}

    features = [
        "artist-stay-v1",
        "edited-transitions-v1",
        "one-sided-fades-v1",
        "flac-members-v1",
    ]
    if any((j.from_idx is None or j.to_idx is None) and j.trim_frames != j.frames for j in joins):
        features.append("generated-entrances-v1")
    if large:
        features.append("large-archive-v1")

    scenes_manifest: dict[str, dict[str, Any]] = {}
    for idx, (sec, smir) in enumerate(zip(sections, mir.scenes)):
        row: dict[str, Any] = {
            "asset": f"clip-{sec.scene_id}",
            "bpm": sec.bpm,
            "displayName": sec.display_name,
            "lengthTicks": sec.length_ticks,
            "tags": smir.tags,
            "energy": smir.energy,
            "valence": smir.valence,
        }
        if sec.beat_frames_local:
            row["beatFrames"] = sec.beat_frames_local
        if smir.pickup_frames > 0:
            row["pickupFrames"] = smir.pickup_frames
        if smir.tail_frames > 0:
            row["tailFrames"] = smir.tail_frames
        row["vendor"] = {
            "com.signalsandsorcery.mir": {
                "role": smir.role,
                "startFrame": sec.start_frame,
                "endFrame": sec.end_frame,
                "tonalCenter": {
                    "rootPitchClass": smir.tonal_center.root_pitch_class,
                    "rootName": smir.tonal_center.root_name,
                    "mode": smir.tonal_center.mode,
                    "label": smir.tonal_center.label,
                    "confidence": smir.tonal_center.confidence,
                },
                "loudness": {
                    "integratedLufs": smir.loudness.integrated_lufs,
                    "shortTermMaxLufs": smir.loudness.short_term_max_lufs,
                    "lraLu": smir.loudness.lra_lu,
                    "truePeakDbtp": smir.loudness.true_peak_dbtp,
                },
                "expressionAxes": {
                    "energy": smir.energy,
                    "valence": smir.valence,
                    "density": smir.density,
                    "tension": smir.tension,
                    "warmth": smir.warmth,
                },
                "occupancy": {
                    "vocalActivityRatio": smir.vocal_activity_ratio,
                    "subBassOccupancy": smir.sub_bass_occupancy,
                    "vocalWindowsTicks": smir.vocal_windows_ticks,
                    "drumTransientTicks": smir.drum_transient_ticks,
                },
                "chordTimeline": [
                    {
                        "startTick": c.start_tick,
                        "endTick": c.end_tick,
                        "rootPitchClass": c.root_pitch_class,
                        "symbol": c.symbol,
                        "confidence": c.confidence,
                    }
                    for c in smir.chords
                ],
            }
        }
        scenes_manifest[sec.scene_id] = row

    arrangement = [
        {"instance": f"visit-{place + 1}", "scene": sections[s_idx].scene_id}
        for place, s_idx in enumerate(order)
    ]

    directed: list[dict[str, Any]] = []
    treatments: list[dict[str, Any]] = []
    for j in joins:
        aid = placed_ids[(j.from_idx, j.to_idx)]
        akind = "entrance" if j.from_idx is None else ("exit" if j.to_idx is None else "crossfade")
        dt: dict[str, Any] = {
            "from": _endpoint(j.from_idx),
            "to": _endpoint(j.to_idx),
            "asset": aid,
            "authoredKind": akind,
            "joinKind": _schema_join_kind(j.join_kind),
            "overlapFrames": j.trim_frames,
            "vendor": {"com.signalsandsorcery.pack": {"strategy": j.join_kind, "frames": j.frames}},
        }
        directed.append(dt)

        src_end = (scene_pcms[j.from_idx].size // CHANNELS) if j.from_idx is not None else None
        treatments.append(
            {
                "kind": "fade",
                "from": _endpoint(j.from_idx),
                "to": _endpoint(j.to_idx),
                "overlapAsset": aid,
                "sourceAsset": f"clip-{sections[j.from_idx].scene_id}" if j.from_idx is not None else None,
                "destinationAsset": f"clip-{sections[j.to_idx].scene_id}" if j.to_idx is not None else None,
                "sourceTrim": [src_end - j.trim_frames, src_end] if src_end is not None else [0, 0],
                "destinationTrim": [0, j.trim_frames if j.to_idx is not None else 0],
            }
        )

    stay_sec = sections[stay.scene_idx]
    stay_asset = f"clip-{stay_sec.scene_id}"
    stay_occ = f"visit-{stay.occurrence_place + 1}"
    region = [stay.start_frame, stay.end_frame]

    stay_obj = {
        "songId": song_id,
        "occurrenceId": stay_occ,
        "assetId": stay_asset,
        "assetSha256": assets[stay_asset]["sha256"],
        "localFrames": region,
        "label": f"Stay on {stay_sec.display_name}",
        "maxAdditionalPasses": 1,
    }
    repeat_obj = {
        "songId": song_id,
        "sceneId": stay_sec.scene_id,
        "occurrenceId": stay_occ,
        "assetId": stay_asset,
        "assetSha256": assets[stay_asset]["sha256"],
        "localFrames": region,
        "preparedSeams": region,
    }

    manifest: dict[str, Any] = {
        "proposalVersion": 3,
        "sampleRateHz": RATE,
        "ticksPerQuarter": PPQ,
        "extensionsUsed": ["runepact.mir.v1"],
        "requiredFeatures": features,
        "song": {
            "id": song_id,
            "scenes": scenes_manifest,
            "arrangement": arrangement,
        },
        "assets": assets,
        "directedTransitions": directed,
        "edits": {
            "version": 1,
            "savedGeneration": 1,
            "treatments": treatments,
            "repeatRegions": [repeat_obj],
            "artistStay": stay_obj,
            "finalSilenceFrames": final_silence_frames,
        },
        "vendor": {
            "com.signalsandsorcery.pack": {
                "tool": "athanor-packer",
                "version": "0.1.0",
                "bpm": mir.bpm,
                "milliBpm": mir.milli_bpm,
                "meter": grid.meter,
                "beatsPerBar": grid.beats_per_bar,
                "tonalCenter": mir.tonal_center.label,
                "integratedLufs": mir.loudness.integrated_lufs,
                "truePeakDbtp": mir.loudness.true_peak_dbtp,
                "stemBackend": mir.stem_backend,
            }
        },
    }

    prov_bytes: bytes | None = None
    if large and provenance_assets:
        prov_doc = {"version": 1, "assets": provenance_assets}
        prov_bytes = json.dumps(prov_doc, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        manifest["provenance"] = {
            "path": "provenance.json",
            "sha256": sha256(prov_bytes).hexdigest(),
            "bytes": len(prov_bytes),
        }

    # Order members strictly in hands-off play order first, then remaining sorted by archive path, then provenance.json
    play_order_ids: list[str] = []
    seen: set[str] = set()
    prev = None
    for after in [*order, None]:
        jid = placed_ids[(prev, after)]
        if jid not in seen:
            seen.add(jid)
            play_order_ids.append(jid)
        if after is not None:
            cid = f"clip-{sections[after].scene_id}"
            if cid not in seen:
                seen.add(cid)
                play_order_ids.append(cid)
        prev = after

    remaining_ids = sorted(
        (aid for aid in encoded_members if aid not in seen),
        key=lambda aid: str(assets[aid]["path"]),
    )

    entries: list[tuple[str, bytes]] = [
        ("manifest.json", json.dumps(manifest, separators=(",", ":"), ensure_ascii=True).encode("utf-8")),
        *[(f"audio/{aid}.flac", encoded_members[aid]) for aid in [*play_order_ids, *remaining_ids]],
    ]
    if prov_bytes is not None:
        entries.append(("provenance.json", prov_bytes))

    return build_stored_zip(entries)


# ---------------------------------------------------------------------------
# Standalone Archive Inspector, Route Renderer & Self-Verifier
# ---------------------------------------------------------------------------


def read_stored_zip_ordered(archive_bytes: bytes) -> tuple[list[str], dict[str, bytes]]:
    """Parse stored ZIP central & local headers, returning `(entry_order, members_by_path)`."""
    if len(archive_bytes) < 22 or archive_bytes[-22:-18] != b"PK\x05\x06":
        raise ValueError("ARCHIVE_MALFORMED: missing clean stored-ZIP end record")
    _sig, _d1, _d2, c_here, c_tot, cd_size, cd_off, comment_len = sunpack("<4sHHHHIIH", archive_bytes[-22:])
    if comment_len != 0 or c_here != c_tot:
        raise ValueError("ARCHIVE_MALFORMED: invalid EOCD record")

    order: list[str] = []
    members: dict[str, bytes] = {}
    at = 0
    while at < cd_off:
        if at + 30 > cd_off or archive_bytes[at : at + 4] != b"PK\x03\x04":
            raise ValueError("ARCHIVE_MALFORMED: invalid local ZIP header")
        (_lsig, _ver, flags, method, _mt, _md, crc, csize, usize, nlen, elen) = sunpack(
            "<4sHHHHHIIIHH", archive_bytes[at : at + 30]
        )
        if flags != 0 or method != 0 or elen != 0 or csize != usize:
            raise ValueError("ARCHIVE_MALFORMED: non-stored or flagged ZIP member")
        name = archive_bytes[at + 30 : at + 30 + nlen].decode("utf-8")
        data_start = at + 30 + nlen
        data_end = data_start + csize
        payload = archive_bytes[data_start:data_end]
        if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
            raise ValueError(f"ARCHIVE_MALFORMED: CRC-32 mismatch on {name}")
        if name in members:
            raise ValueError(f"ARCHIVE_MALFORMED: duplicate ZIP member {name}")
        order.append(name)
        members[name] = payload
        at = data_end

    if len(order) != c_tot:
        raise ValueError("ARCHIVE_MALFORMED: local/central entry count mismatch")
    return order, members


def decode_flac_member_48k(flac_bytes: bytes) -> np.ndarray:
    """Decode a `.sasplay` v3 FLAC member into interleaved `int16` stereo samples via bundled `soundfile`."""
    import soundfile as sf

    if not flac_bytes.startswith(b"fLaC"):
        raise ValueError("FLAC_MEMBER_INVALID: missing fLaC header")
    # Verify single STREAMINFO block profile
    hdr = flac_bytes[4]
    is_last = bool(hdr & 0x80)
    btype = hdr & 0x7F
    blen = int.from_bytes(flac_bytes[5:8], "big")
    if not is_last or btype != 0 or blen != 34:
        raise ValueError("FLAC_MEMBER_INVALID: expected STREAMINFO-only FLAC profile")

    pcm_2d, sr = sf.read(io.BytesIO(flac_bytes), dtype="int16", always_2d=True)
    if sr != RATE or pcm_2d.shape[1] != CHANNELS:
        raise ValueError(f"FLAC_MEMBER_INVALID: expected 48 kHz stereo, got {sr} Hz {pcm_2d.shape[1]} ch")
    return np.ascontiguousarray(pcm_2d.reshape(-1), dtype=np.int16)


@dataclass
class VerificationReport:
    ok: bool
    song_id: str
    bytes_size: int
    scenes_count: int
    joins_count: int
    hands_off_frames: int
    hands_off_seconds: float
    stay_route_frames: int
    hands_off_pcm_sha256: str


def verify_sasplay_v3(source: str | Path | bytes, *, decode_all: bool = True) -> VerificationReport:
    """Perform full structural, SHA-256 chunk, play-order, FLAC decode, and linear/Stay route verification."""
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    entry_order, members = read_stored_zip_ordered(raw)
    if not entry_order or entry_order[0] != "manifest.json":
        raise ValueError("ARCHIVE_NOT_IN_PLAY_ORDER: manifest.json must be stored first")

    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    if manifest.get("proposalVersion") != 3 or manifest.get("sampleRateHz") != RATE:
        raise ValueError("UNSUPPORTED_FORMAT_VERSION: expected proposalVersion 3 at 48000 Hz")

    large = "large-archive-v1" in manifest.get("requiredFeatures", [])
    assets = manifest["assets"]
    referenced_paths = {"manifest.json"}
    decoded_pcm: dict[str, np.ndarray] = {}

    for aid, pin in assets.items():
        mpath = pin["path"]
        if mpath not in members:
            raise ValueError(f"ARCHIVE_MALFORMED: missing member {mpath} for {aid}")
        referenced_paths.add(mpath)
        mbytes = members[mpath]
        if sha256(mbytes).hexdigest() != pin["sha256"]:
            raise ValueError(f"MEMBER_HASH_MISMATCH: {aid}")
        if large:
            chunks = pin.get("chunks")
            if not isinstance(chunks, list) or not chunks:
                raise ValueError(f"CHUNK_TABLE_INVALID: missing chunks on {aid}")
            off = 0
            for c_idx, (c_sha, _first_s, c_len) in enumerate(chunks):
                if sha256(mbytes[off : off + int(c_len)]).hexdigest() != c_sha:
                    raise ValueError(f"CHUNK_HASH_MISMATCH: {aid} chunk {c_idx}")
                off += int(c_len)
            if off != len(mbytes):
                raise ValueError(f"CHUNK_TABLE_INVALID: chunk lengths do not sum to member size on {aid}")
        if decode_all:
            pcm = decode_flac_member_48k(mbytes)
            if pcm.size // CHANNELS != int(pin["frames"]):
                raise ValueError(f"FLAC_DECODE_MISMATCH: {aid} decoded {pcm.size // 2} != {pin['frames']} frames")
            decoded_pcm[aid] = pcm

    if "provenance" in manifest:
        pref = manifest["provenance"]
        referenced_paths.add(pref["path"])
        pbytes = members[pref["path"]]
        if len(pbytes) != pref["bytes"] or sha256(pbytes).hexdigest() != pref["sha256"]:
            raise ValueError("PROVENANCE_INVALID: provenance.json hash/size mismatch")

    extra = set(members.keys()) - referenced_paths
    if extra:
        raise ValueError(f"ARCHIVE_MALFORMED: unreferenced stored members {sorted(extra)}")

    hands_pcm = render_route_pcm16(manifest, members, decoded_pcm, include_stay=False)
    stay_pcm = render_route_pcm16(manifest, members, decoded_pcm, include_stay=True)
    le_hands = np.ascontiguousarray(hands_pcm, dtype="<i2")

    return VerificationReport(
        ok=True,
        song_id=str(manifest["song"]["id"]),
        bytes_size=len(raw),
        scenes_count=len(manifest["song"]["scenes"]),
        joins_count=len(manifest["directedTransitions"]),
        hands_off_frames=int(hands_pcm.size // 2),
        hands_off_seconds=round((hands_pcm.size // 2) / float(RATE), 4),
        stay_route_frames=int(stay_pcm.size // 2),
        hands_off_pcm_sha256=sha256(le_hands.tobytes()).hexdigest(),
    )


def render_route_pcm16(
    manifest: dict[str, Any],
    members: dict[str, bytes],
    decoded_cache: dict[str, np.ndarray] | None = None,
    *,
    include_stay: bool = False,
) -> np.ndarray:
    """Render the exact PCM16 stereo stream heard on hands-off playback (or with `Stay` triggered once)."""
    cache = decoded_cache if decoded_cache is not None else {}
    assets = manifest["assets"]

    def _get_pcm(aid: str) -> np.ndarray:
        if aid not in cache:
            cache[aid] = decode_flac_member_48k(members[assets[aid]["path"]])
        return cache[aid]

    def _key(ep: dict[str, Any]) -> str | None:
        return ep["sceneId"] if ep["kind"] == "scene" else None

    treatments = {(_key(r["from"]), _key(r["to"])): r for r in manifest["edits"]["treatments"]}
    arrangement = manifest["song"]["arrangement"]
    scene_order = [None, *(r["scene"] for r in arrangement), None]
    pairs = list(zip(scene_order, scene_order[1:]))
    stay_spec = manifest["edits"]["artistStay"]

    pieces: list[np.ndarray] = []
    for row, incoming, outgoing in zip(arrangement, pairs, pairs[1:]):
        j_in = treatments[incoming]
        pieces.append(_get_pcm(j_in["overlapAsset"]))

        first = int(j_in["destinationTrim"][1])
        end = int(treatments[outgoing]["sourceTrim"][0])
        s_asset = manifest["song"]["scenes"][row["scene"]]["asset"]
        s_pcm = _get_pcm(s_asset)

        if include_stay and row["instance"] == stay_spec["occurrenceId"]:
            rf, re = int(stay_spec["localFrames"][0]), int(stay_spec["localFrames"][1])
            if not (first <= rf < re <= end):
                raise ValueError("Stay repeat window sits outside audible scene trims")
            pieces.append(s_pcm[first * 2 : re * 2])
            pieces.append(s_pcm[rf * 2 : re * 2])
            first = re

        pieces.append(s_pcm[first * 2 : end * 2])

    j_exit = treatments[pairs[-1]]
    pieces.append(_get_pcm(j_exit["overlapAsset"]))
    final_sil = int(manifest["edits"]["finalSilenceFrames"])
    if final_sil > 0:
        pieces.append(np.zeros(final_sil * 2, dtype=np.int16))

    return np.concatenate(pieces).astype(np.int16)


def inspect_sasplay_v3(source: str | Path | bytes) -> dict[str, Any]:
    """Return structured JSON summary of a `.sasplay` v3 archive including extracted MIR telemetry."""
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    _order, members = read_stored_zip_ordered(raw)
    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    pack_meta = (manifest.get("vendor") or {}).get("com.signalsandsorcery.pack") or {}

    scenes_out = []
    for sid, s in manifest["song"]["scenes"].items():
        pin = manifest["assets"][s["asset"]]
        mir_ext = (s.get("vendor") or {}).get("com.signalsandsorcery.mir") or {}
        scenes_out.append(
            {
                "id": sid,
                "displayName": s.get("displayName", sid),
                "bpm": s.get("bpm"),
                "frames": pin["frames"],
                "seconds": round(pin["frames"] / float(RATE), 3),
                "lengthTicks": s.get("lengthTicks"),
                "energy": s.get("energy"),
                "valence": s.get("valence"),
                "tags": s.get("tags", []),
                "tonalCenter": (mir_ext.get("tonalCenter") or {}).get("label"),
                "lufs": (mir_ext.get("loudness") or {}).get("integratedLufs"),
                "chords": [c["symbol"] for c in (mir_ext.get("chordTimeline") or [])[:8]],
            }
        )

    strategy_counts: dict[str, int] = {}
    for dt in manifest.get("directedTransitions", []):
        st = ((dt.get("vendor") or {}).get("com.signalsandsorcery.pack") or {}).get("strategy") or dt.get("joinKind", "authored")
        strategy_counts[st] = strategy_counts.get(st, 0) + 1

    return {
        "songId": manifest["song"]["id"],
        "proposalVersion": manifest["proposalVersion"],
        "sizeBytes": len(raw),
        "sizeMiB": round(len(raw) / float(1 << 20), 3),
        "requiredFeatures": manifest["requiredFeatures"],
        "extensionsUsed": manifest.get("extensionsUsed", []),
        "globalMir": pack_meta,
        "scenesCount": len(scenes_out),
        "scenes": scenes_out,
        "arrangement": [r["scene"] for r in manifest["song"]["arrangement"]],
        "stay": manifest["edits"].get("artistStay"),
        "transitionsCount": len(manifest.get("directedTransitions", [])),
        "transitionStrategies": strategy_counts,
    }


def cut_sasplay_to_wav(source: str | Path | bytes, target_seconds: float, out_wav: str | Path) -> Path:
    """Render an exact-duration stereo 48 kHz WAV preview from a `.sasplay` v3 archive."""
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    _order, members = read_stored_zip_ordered(raw)
    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    target_frames = max(1, int(round(float(target_seconds) * RATE)))

    base = render_route_pcm16(manifest, members, include_stay=False)
    # Strip trailing silence when looping to fill longer durations
    sil = int(manifest["edits"]["finalSilenceFrames"])
    musical_body = base[: max(2, base.size - sil * 2)] if base.size > sil * 2 else base

    chunks: list[np.ndarray] = []
    collected = 0
    while collected < target_frames * 2:
        take = min(musical_body.size, target_frames * 2 - collected)
        chunks.append(musical_body[:take].copy())
        collected += take

    pcm = np.concatenate(chunks)
    # Smooth 50 ms cosine fade-out if truncated
    fade_f = min(2400, target_frames // 4)
    if fade_f > 1 and target_frames * 2 < base.size:
        t = np.linspace(0.0, 0.5 * math.pi, fade_f)
        gains = np.cos(t)
        start = target_frames - fade_f
        pcm[start * 2 :: 2] = np.rint(pcm[start * 2 :: 2] * gains).astype(np.int16)
        pcm[start * 2 + 1 :: 2] = np.rint(pcm[start * 2 + 1 :: 2] * gains).astype(np.int16)

    out_p = Path(out_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    le = np.ascontiguousarray(pcm, dtype="<i2")
    with wave.open(str(out_p), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(le.tobytes())
    return out_p
