# Agent & Contributor Guide (`athanor-packer`)

**Athanor (`athanor-packer`)** turns a finished stereo audio file (`.mp3`, `.wav`, `.flac`, `.ogg`, `.aiff`, `.m4a`) into a verified interactive **Runepact v3 (`.sasplay`)** archive playable in **[Minstrel](https://github.com/signalsandsorcery/minstrel-audio-player)**.

## Core Invariants

1. **Zero System Dependencies:** Never shell out to an OS-installed `ffmpeg`, `ffprobe`, or `sox` binary, and never introduce packages requiring C/C++/Cython compilation at install time (such as `madmom` or `natten`). All base dependencies in `pyproject.toml` must resolve to prebuilt cross-platform binary wheels on macOS, Windows, and Linux.
2. **Commercial-Safe Permissive Licensing Only:** All code in this repository is **MIT**. Never add AGPL (`essentia`), GPL, or non-commercial (`CC-BY-NC` / `CC-BY-NC-SA`) dependencies or default model weights. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/HOSTING-AND-MODELS.md](docs/HOSTING-AND-MODELS.md).
3. **Bit-Exact Linear Continuity:** Natural adjacent section boundaries (`Scene i -> Scene i+1`) must use 960-frame (`trim = 480`) continuity seams so passive hands-off playback reproduces the artist's original recording without dropping bars or frames.
4. **Strict Runepact v3 Archive Compliance:** Every `.sasplay` output must pass `athanor_packer.sasplay_v3.verify_sasplay_v3(..., decode_all=True)` (`proposalVersion: 3`, `48,000 Hz`, `960 PPQ` tick-aligned scene lengths, `1..=15` scenes, `<= 115 s` per scene, `STREAMINFO`-only 4096-block 16-bit stereo FLAC members, chunked SHA-256 tables under `large-archive-v1`, and hands-off play-ordered stored-ZIP layout).

## Development & Verification

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/athanor-pack capabilities
```
