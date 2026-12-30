"""Command-line interface for `athanor-packer` (`song`, `play`, `inspect`, `verify`, `cut`, `capabilities`)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence

from .models import detect_capabilities
from .pipeline import pack_song_file
from .player_server import serve_sasplay_in_minstrel
from .sasplay_v3 import cut_sasplay_to_wav, inspect_sasplay_v3, verify_sasplay_v3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="athanor-pack",
        description="Athanor — Split an uploaded song into sections, extract MIR, generate transitions, and build a Minstrel .sasplay archive.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. `sas-pack song`
    p_song = sub.add_parser("song", help="Analyze a stereo song, split sections, synthesize transitions, and write .sasplay")
    p_song.add_argument("input", type=Path, help="Input audio file (.mp3, .wav, .flac, .ogg, .aiff, .m4a)")
    p_song.add_argument("-o", "--output", type=Path, help="Output .sasplay file path (defaults to <input>.sasplay unless --dump-plan only)")
    p_song.add_argument("--id", dest="song_id", help="Explicit Runepact song id (1-24 lowercase letters, digits, hyphens)")
    p_song.add_argument(
        "--transitions",
        choices=("stem-dj", "fast", "stable-audio-3", "ace-step", "webhook"),
        default="stem-dj",
        help="Transition synthesis strategy for non-adjacent jumps (default: stem-dj)",
    )
    p_song.add_argument("--fast", action="store_true", help="Shortcut for --transitions fast (zero-weight stereo DSP)")
    p_song.add_argument("--transition-url", help="Self-hosted HTTP conditioning endpoint for webhook / Stable Audio 3 / ACE-Step")
    p_song.add_argument("--max-ai-edges", type=int, default=10, help="Cap hero jump edges sent to generative AI models (default: 10)")
    p_song.add_argument("--min-scenes", type=int, default=3, help="Minimum sections to split into on full-length tracks (default: 3)")
    p_song.add_argument("--max-scenes", type=int, default=12, help="Maximum sections to split into, 1..15 (default: 12)")
    p_song.add_argument("--bpm", type=float, help="Optional manual BPM override")
    p_song.add_argument("--meter", help="Optional meter override (e.g. 4/4 or 3/4)")
    p_song.add_argument("--no-neural-stems", action="store_true", help="Force zero-weight offline spectral-HPSS stems instead of neural ONNX")
    p_song.add_argument("--mir-out", type=Path, help="Write full extracted MIR report JSON to this path")
    p_song.add_argument("--dump-plan", type=Path, help="Write editable section/MIR plan JSON to this path")
    p_song.add_argument("--from-plan", type=Path, help="Use edited section cuts & names from an existing plan JSON")
    p_song.add_argument("--seed", type=int, default=42, help="Determinism seed for transition generation")
    p_song.add_argument("--open", action="store_true", help="Open local Minstrel Web player immediately after building")

    # 2. `sas-pack play`
    p_play = sub.add_parser("play", help="Play a .sasplay archive in Minstrel with live MIR & Transition Inspector")
    p_play.add_argument("archive", type=Path, help="Path to .sasplay file")
    p_play.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_play.add_argument("--port", type=int, default=0, help="Bind port (default: 0 ephemeral)")
    p_play.add_argument("--no-browser", action="store_true", help="Do not launch browser tab automatically")

    # 3. `sas-pack inspect`
    p_insp = sub.add_parser("inspect", help="Print sections, MIR metadata, and transition breakdown of a .sasplay")
    p_insp.add_argument("archive", type=Path, help="Path to .sasplay file")

    # 4. `sas-pack verify`
    p_ver = sub.add_parser("verify", help="Verify stored-ZIP layout, SHA-256 chunk hashes, FLAC decode, and routes")
    p_ver.add_argument("archive", type=Path, help="Path to .sasplay file")

    # 5. `sas-pack cut`
    p_cut = sub.add_parser("cut", help="Render an exact-duration stereo 48 kHz WAV cut from a .sasplay")
    p_cut.add_argument("archive", type=Path, help="Path to .sasplay file")
    p_cut.add_argument("--seconds", type=float, required=True, help="Target duration in seconds")
    p_cut.add_argument("-o", "--output", type=Path, required=True, help="Output .wav path")

    # 6. `sas-pack capabilities`
    sub.add_parser("capabilities", help="Report detected ONNX providers, decoders, and optional AI backends")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "capabilities":
            caps = detect_capabilities()
            print(json.dumps(asdict(caps), indent=2))
            return 0

        if args.command == "inspect":
            print(json.dumps(inspect_sasplay_v3(args.archive), indent=2))
            return 0

        if args.command == "verify":
            rep = verify_sasplay_v3(args.archive, decode_all=True)
            print(json.dumps(asdict(rep), indent=2))
            return 0

        if args.command == "cut":
            out = cut_sasplay_to_wav(args.archive, args.seconds, args.output)
            print(json.dumps({"ok": True, "output": str(out), "seconds": args.seconds}, indent=2))
            return 0

        if args.command == "play":
            serve_sasplay_in_minstrel(
                args.archive,
                host=args.host,
                port=args.port,
                open_browser=not args.no_browser,
            )
            return 0

        if args.command == "song":
            t_mode = "fast" if args.fast else args.transitions
            out_sasplay = args.output
            if out_sasplay is None and args.dump_plan is None:
                out_sasplay = args.input.with_suffix(".sasplay")

            result = pack_song_file(
                args.input,
                out_sasplay,
                song_id=args.song_id,
                transition_mode=t_mode,
                transition_url=args.transition_url,
                min_scenes=args.min_scenes,
                max_scenes=args.max_scenes,
                bpm_override=args.bpm,
                meter_override=args.meter,
                allow_neural_stems=not args.no_neural_stems,
                max_ai_edges=args.max_ai_edges,
                dump_plan_path=args.dump_plan,
                from_plan_path=args.from_plan,
                mir_out_path=args.mir_out,
                seed=args.seed,
            )
            print(json.dumps(result.summary_dict(), indent=2))
            if args.open and result.output_path is not None:
                serve_sasplay_in_minstrel(result.output_path, open_browser=True)
            return 0

    except Exception as exc:
        print(json.dumps({"ok": False, "error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 2

    return 0
