# Third-Party Notices & Open-Source Model Licenses

`athanor-packer` is licensed under the **MIT License**. Every runtime wheel dependency and default analysis/separation model is selected to allow commercial SaaS deployment on `signalsandsorceryapi.com` and zero-system-dependency local CLI installation across macOS, Windows, and Linux.

## 1. Base Runtime Dependencies (Prebuilt Binary Wheels — Zero System Dependencies)

| Package | License | Role in `athanor-packer` |
|---|---|---|
| `numpy`, `scipy`, `scikit-learn` | BSD-3-Clause | DSP resampling, spectral features, Laplacian recurrence segmentation, WSOLA time-stretching, BS.1770-4 loudness filters |
| `librosa` | ISC | Beat/onset tracking, CQT chromagrams, MFCC timbre, harmonic-percussive separation (HPSS), checkerboard novelty |
| `soundfile` | BSD-3-Clause wrapper + LGPL-2.1 dynamically linked `libsndfile >= 1.2` wheel binary | System-FFmpeg-free decoding and encoding of `.wav`, `.flac`, `.mp3` (`libmpg123`), `.ogg` (Vorbis), and `.aiff` |
| `av` (PyAV) | BSD-3-Clause wrapper + LGPL-2.1 dynamically linked FFmpeg wheel binary | System-FFmpeg-free fallback decoding of `.m4a`, `.aac`, `.opus`, and `.webm` uploads |
| `onnxruntime` | MIT | Cross-platform neural inference with Apple Silicon CoreML, CUDA, and CPU execution providers (zero PyTorch dependency) |

*(Note on LGPL-2.1 wheel binaries: `soundfile` and `av` are consumed exclusively as unmodified upstream PyPI wheels dynamically loaded at runtime; `athanor-packer` neither statically links nor modifies LGPL code.)*

## 2. Analysis & Source-Separation Model Weights (Permissive Commercial-Safe)

| Model | Code License | Weights License | Role |
|---|---|---|---|
| **Meta `HTDemucs`** (`facebookresearch/demucs`, ONNX / ggml) | MIT | **MIT** | 4-stem separation (`vocals`, `drums`, `bass`, `other`) for stem-aware DJ transitions and vocal occupancy detection |
| **CPJKU `beat_this`** (`CPJKU/beat_this`, ISMIR 2024, ONNX) | MIT | **MIT** (`small0`, `final0`) | Rotary-transformer beat & downbeat tracking without `madmom` DBN |
| **`BTC-ISMIR19`** (`jayg996/BTC-ISMIR19`, ONNX) | MIT | **MIT** | Bi-directional transformer chord recognition |
| **`LAION-CLAP`** (`laion/clap-htsat-unfused`, ONNX) | MIT / Apache-2.0 | **CC0-1.0 / MIT** | Zero-shot semantic section/mood/energy tagging |

## 3. Optional Self-Hosted Generative AI Transition Models (`--transitions`)

`athanor-packer` never bundles restricted generative weights. Operators and local users can plug in self-hosted models via the Runepact `transition-conditioning.schema.json` provider interface:

- **Stability AI `Stable Audio 3` (`Small Music` ~433M / `Medium` ~1.4B–2.3B):**
  - Framework (`stable-audio-tools`): **MIT**.
  - Model Weights: **Stability AI Community License** — **$0 / free for research and commercial self-hosting by individuals and organizations under $1,000,000 USD in annual gross revenue** (with attribution/registration per Stability AI terms); Enterprise License required above $1M annual revenue.
- **`ACE-Step 1.5` (`ACE-Music/ACE-Step-1.5`, `2B Turbo` / `4B XL`):**
  - Code & Model Weights: **Apache-2.0** — **$0 / free unrestricted commercial self-hosting** with no revenue cap.

## 4. Explicitly Excluded Libraries (Do Not Introduce)

- `essentia` (`MTG/essentia`): Excluded due to **AGPL-3.0** network copyleft.
- `madmom` (`CPJKU/madmom`) & vanilla `allin1`: Excluded due to **CC-BY-NC-SA 4.0** non-commercial model weights and Cython/NATTEN compiler requirements.
- `audiocraft` / `MusicGen` & `VampNet` default checkpoints: Excluded from commercial hosting due to **CC-BY-NC 4.0** non-commercial model weights.
