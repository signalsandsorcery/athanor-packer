# Athanor (`athanor-packer`) — Automated Song-to-`.sasplay` Packer

<p align="center">
  <img src="docs/images/athanor.png" alt="A reel-to-reel tape machine surrounding a glass furnace, with a waveform that splits into three paths and rejoins" width="540">
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-6AF2C5.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B%20Prebuilt%20Wheels-0C1016.svg)](pyproject.toml)
[![Format: Runepact v3](https://img.shields.io/badge/Runepact-.sasplay%20v3-E0A958.svg)](https://github.com/signalsandsorcery/runepact-contract)

Athanor is part of the [Signals & Sorcery](https://signalsandsorcery.com/) ecosystem for creating, sharing and playing interactive music.

**Athanor (`athanor-packer`)** takes any finished stereo song (`.mp3`, `.wav`, `.flac`, `.ogg`, `.aiff`, `.m4a`), splits its structural sections on bar downbeats, extracts comprehensive MIR metadata, synthesizes musical transitions across the directed scene graph, and outputs a verified **[Runepact v3 (`.sasplay`)](https://github.com/signalsandsorcery/runepact-contract)** archive playable in **[Minstrel](https://github.com/signalsandsorcery/minstrel-audio-player)** — with **zero system dependencies** (no `brew install ffmpeg` or `apt install libsndfile1`).

> **Workflow Positioning:** Authoring directly in **Signals & Sorcery Lab** is the recommended primary workflow for interactive music because Lab operates on discrete instrument tracks, exact MIDI/tempo lattices, and artist-designed transitions. **Athanor** is the supported automated path for transmuting an existing finished stereo recording into an interactive `.sasplay` song—both as a standalone CLI and as the backend worker architecture for hosted uploads on `signalsandsorceryapi.com`.
>
> **Repository Note:** `athanor-packer` lives in its own standalone MIT repository while automated sectioning, MIR extraction, and transition synthesis mature. Once hardened, it may remain a dedicated tool or merge directly into [`signalsandsorcery/runepact-contract`](https://github.com/signalsandsorcery/runepact-contract).

---

## How the Transmutation Works

```text
┌───────────────────────────────────────────────────────────────────────────┐
│  Input Stereo Recording (.mp3 / .wav / .flac / .ogg / .aiff / .m4a)       │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │  1. Zero-SysDep Decode & 48 kHz Sinc Resample
                                      │     (bundled libsndfile 1.2+ & PyAV wheels)
                                      ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  4-Stem Separation & Rhythm Lattice                                       │
│  • Stems: vocals | drums | bass | other (HTDemucs ONNX / native / HPSS)   │
│  • Grid:  BPM, meter (4/4, 3/4), beatFrames & bar downbeat alignment      │
└──────────────────┬────────────────────────────────────┬───────────────────┘
                   │                                    │
                   ▼                                    ▼
┌────────────────────────────────────┐ ┌────────────────────────────────────┐
│  Bar-Locked Section Splitter       │ │  Permissive MIR Extractor          │
│  • Multi-scale Foote novelty &     │ │  • Krumhansl key & Viterbi chords  │
│    structural recurrence clusters  │ │  • ITU-R BS.1770-4 LUFS & 4x dBTP  │
│  • 960-PPQ contiguous tick cuts    │ │  • Energy, Valence, Tension, Warmth│
│  • Auto-labeled Intro/Verse/Chorus │ │  • Vocal windows & drum transients │
└──────────────────┬─────────────────┘ └────────────────┬───────────────────┘
                   └──────────────────┬─────────────────┘
                                      ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  Transition Synthesis & Stay Seam Selector                                │
│  • Linear Edges (i -> i+1): 960-frame Bit-Exact Continuity (0 lost frames)│
│  • Interactive Jumps (i -> j): Stem-Aware DJ Choreography (vocal-clash    │
│    guard, beat-1 bass swap, WSOLA tempo lock, filter risers, FDN reverb)  │
│    or pluggable self-hosted AI inpainting (Stable Audio 3 / ACE-Step 1.5) │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  Verified Runepact v3 (.sasplay) Archive -> Minstrel Playback             │
│  • 4096-block STREAMINFO FLAC + SHA-256 chunks + Play-Ordered Stored ZIP  │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## Install (Zero System Dependencies)

Every base dependency resolves to a prebuilt binary wheel on macOS (Apple Silicon & Intel), Windows (x64), and Linux (x64 & arm64):

```bash
git clone https://github.com/signalsandsorcery/athanor-packer.git
cd athanor-packer
uv venv --python 3.12 .venv
uv pip install -e ".[dev]"

# Optional neural ONNX HTDemucs 4-stem package (pure ONNX Runtime + CoreML/CPU, zero PyTorch):
uv pip install -e ".[onnx-stems]"
```

---

## Quickstart & CLI Usage

```bash
# 1. One-shot: split song, extract MIR, generate stem-aware DJ transitions, and write .sasplay:
athanor-pack song my_track.mp3 -o my_track.sasplay --mir-out my_track.mir.json

# 2. Convert and immediately open the local Minstrel Web Player + MIR Graph Inspector:
athanor-pack song my_track.mp3 -o my_track.sasplay --open

# 3. Fast zero-weight stereo DSP mode (~3-5s):
athanor-pack song my_track.mp3 -o my_track.sasplay --fast

# 4. Two-step workflow: dump editable section/MIR plan JSON, adjust cuts or names, then pack:
athanor-pack song my_track.mp3 --dump-plan plan.json
athanor-pack song my_track.mp3 --from-plan plan.json -o my_track.sasplay

# 5. Play, inspect, verify, or render an exact-length WAV cut from any .sasplay archive:
athanor-pack play my_track.sasplay
athanor-pack inspect my_track.sasplay
athanor-pack verify my_track.sasplay
athanor-pack cut my_track.sasplay --seconds 30.0 -o preview_30s.wav
```

*(The `sas-pack` CLI alias is also installed alongside `athanor-pack`.)*

---

## Self-Hosted Generative AI Models, Licenses & Cloud Hosting Costs

See **[docs/HOSTING-AND-MODELS.md](docs/HOSTING-AND-MODELS.md)** for:
- Complete commercial open-source license audit (and why `essentia` AGPL-3.0, `madmom` CC-BY-NC-SA, and `MusicGen` CC-BY-NC weights are excluded).
- Self-hosting **Stability AI `Stable Audio 3` (`Small Music` 433M / `Medium`)** ($0 API fees; free commercial self-hosting under $1M/yr annual revenue under the Stability AI Community License) and **Apache-2.0 `ACE-Step 1.5`** (`repaint` audio inpainting with zero revenue cap).
- Serverless GPU/CPU worker blueprint and per-song unit economics for `signalsandsorceryapi.com` (`~$0.0018/song` default `stem-dj`, `~$0.004–$0.0085/song` self-hosted generative AI).

---

## License

MIT. See [LICENSE](LICENSE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [PROVENANCE.md](PROVENANCE.md).
