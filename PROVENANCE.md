# Provenance

**Athanor (`athanor-packer`)** is an independently authored, clean-room MIT-licensed Python package and CLI created by **Signals & Sorcery** (`https://github.com/signalsandsorcery/athanor-packer`).

- All DSP routines (phase-coherent stereo WSOLA time-stretching, RBJ Audio-EQ-Cookbook filter sweeps, dotted-eighth dub delay throws, 8-line Hadamard Feedback Delay Network reverb, ITU-R BS.1770-4 K-weighted loudness & 4x Kaiser true-peak metering, spectral HPSS + Mid/Side stem decomposition, and RFC 9639 4096-block FLAC encoding) are implemented from published public specifications and standard mathematical literature.
- The embedded `<minstrel-player>` Web Component (`src/athanor_packer/assets/minstrel-player.js`) is first-party Signals & Sorcery code licensed under MIT / Apache-2.0.
- All runtime wheel dependencies and optional model weights are documented with their permissive licenses in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
