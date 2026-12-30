# Hosting, Open-Source Models, Licensing & Cost Guide (`signalsandsorceryapi.com`)

> **Repository Lifecycle Note:** `athanor-packer` currently lives in its own standalone MIT repository while automated sectioning, MIR extraction, and transition synthesis are hardened. Once stabilized, it can remain an independent service/CLI repository or merge cleanly into [`signalsandsorcery/runepact-contract`](https://github.com/signalsandsorcery/runepact-contract).

---

## 1. Role in the Signals & Sorcery Ecosystem

Authoring scenes and directed transitions directly in **Signals & Sorcery Lab** remains the **recommended primary workflow** for musicians because Lab has native multi-track stem access, exact `960 PPQ` MIDI/tempo grids, and creative control over every join.

**Athanor (`athanor-packer`)** provides a **supported automated on-ramp**: any user can upload a single finished song (`.mp3`, `.wav`, `.flac`, `.ogg`, `.m4a`), automatically split its structural sections, extract rich MIR metadata, synthesize musical transitions, and play or share the resulting `.sasplay` v3 archive in **[Minstrel](https://github.com/signalsandsorcery/minstrel-audio-player)**.

---

## 2. Transition Generation Options & Free Self-Hosted AI Backends

When splitting an existing finished recording into contiguous scenes $S_0, S_1, \dots, S_{N-1}$:

- **Natural Linear Edges ($S_i \to S_{i+1}$):** Always use a **Bit-Exact Continuity Join** (`sourceTrim = 480`, `destinationTrim = 480`, `join = 960` frames of original recording across the cut). Passive linear listening in Minstrel reproduces **100% of the artist's original master sample-for-sample** with zero dropped frames or crossfade dips.
- **Interactive Non-Adjacent Jumps ($S_i \to S_j, j \neq i+1$):** Controlled by `--transitions`:

### Option A (Default): `stem-dj` — Stem-Aware DJ Choreography (MIT, $0 API Fee, Zero Generative Hallucinations)
Separates the song **once** ($O(1)$ in section count $N$) into `vocals`, `drums`, `bass`, and `other` stems (via MIT `HTDemucs` ONNX on CoreML/CUDA/CPU, native `sas-stem-splitter`, or zero-weight spectral HPSS/mid-side separation when offline), then synthesizes every non-adjacent transition in `< 1.5 s` of deterministic DSP:
1. **Vocal Clash Guard:** Fades and dub-echo-throws outgoing `vocals` before incoming `vocals` enter so two vocal lines never sing simultaneously.
2. **Beat-1 Sub-Bass Swap:** High-passes incoming `bass` during overlap and swaps sub-bass cleanly on the downbeat.
3. **WSOLA Tempo Lock:** Phase-coherent stereo time-stretching aligns transition bars when live recordings drift in BPM.
4. **MIR Energy-Driven Treatments ($\Delta E = E_B - E_A$):**
   - $\Delta E > +0.18$ (Verse → Chorus / Drop): **High-Pass Resonant Filter Riser** resolving into Scene B's beat-1 downbeat.
   - $\Delta E < -0.18$ (Chorus → Verse / Breakdown): **Tempo-Synced Dotted-Eighth Dub Delay + 8-Line Hadamard FDN Reverb Wash** decaying smoothly over Scene B.
   - $|\Delta E| \le 0.18$: **Bar-Locked Stem-Choreographed Equal-Power DJ Blend**.

### Option B: `fast` — Pure Stereo Beat-Aligned DSP (MIT, Zero Weights, ~3s CPU)
Skips stem separation and applies downbeat-locked equal-power joins and RBJ biquad filter sweeps. Ideal for instant previews or ultra-low-memory containers (`~$0.0006/song`).

### Option C (Free Self-Hosted AI Under $1M Revenue): `stable-audio-3` — Stability AI Stable Audio 3 Inpainting
**Stable Audio 3** (Stability AI) uses a Semantic-Acoustic Autoencoder (**SAME**) with native **audio inpainting and continuation** via `stable-audio-tools`:
- **Open-Weight Checkpoints:**
  - **`Stable Audio 3 Small Music` (~433M params):** Lightweight enough to run on modest GPUs (NVIDIA L4 / T4), Apple Silicon MPS, or multi-core CPUs (`~1.8 GB` disk).
  - **`Stable Audio 3 Medium` (~1.4B–2.3B params):** Studio-grade stereo musical inpainting on a single 16–24 GB GPU (NVIDIA L4 / A10G).
- **License & Commercial Cost:**
  - **$0 per-call API cost** when self-hosted.
  - Released under the **Stability AI Community License**: **free for commercial use (including SaaS hosting on `signalsandsorceryapi.com`) while organizational gross annual revenue is under $1,000,000 USD** (requires Stability AI Community License registration and attribution). Above $1M/yr revenue, either upgrade to a Stability Enterprise License or switch `--transitions` to Apache-2.0 `ace-step`.
- **How Athanor Drives It:**
  - To avoid $O(N^2)$ GPU cost on 10-scene songs (90 edges), Athanor selects the **top $K$ (`--max-ai-edges 10`) hero jump edges** (structural loop-backs such as `Chorus 2 → Verse 1`, `Outro → Intro`, and major energy drops) for 2-bar AI inpainting, while using `stem-dj` on the remaining edges.
  - Athanor builds a vocal-stripped context window (`[last 2 bars of A] + [masked 2-bar bridge] + [first 2 bars of B]`) conditioned on extracted MIR (`BPM, meter, tonalCenter, chord progression`), splices **only** the inpainted bridge bars with 10 ms equal-power edges, writes cryptographic `provenance.json`, and enforces ITU-R BS.1770-4 loudness parity.

### Option D (Free Self-Hosted AI, Unrestricted Apache-2.0): `ace-step` — ACE-Step 1.5 Repaint
**`ACE-Step 1.5`** (`ACE-Music/ACE-Step-1.5`, `2B Turbo` 8-step diffusion) provides native region-conditioned **`repaint`** (audio inpainting) under the **Apache-2.0 License** (both code and model weights — **$0 API fees and zero revenue cap forever**). Uses the exact same Runepact `runepact.transition-conditioning` v1 adapter as `stable-audio-3`.

### Option E: `webhook` — Any Remote / Containerized Transition Microservice
Posts standard [`transition-conditioning.schema.json`](https://github.com/signalsandsorcery/runepact-contract/blob/main/v3/transition-conditioning.schema.json) `transitionRequest` JSON payloads to `--transition-url https://...` (for example, a self-hosted Modal/RunPod Stable Audio 3 worker or cloud transition API) and splices the returned `transitionResponse` audio.

---

## 3. Cloud Unit Economics on `signalsandsorceryapi.com`

Benchmark: **3.5-minute uploaded song → 8 sections (72 total directed joins) → ~24 MiB `.sasplay` v3 archive**.

| Mode | Worker Hardware | Active Time / Song | Compute Cost / Song | 1,000 Songs / Month | Third-Party API Fee | License Terms |
|---|---|---|---|---|---|---|
| **`fast` (Tier 0)** | Scale-to-zero 4-vCPU (Modal / Fly Machine) | ~8 s | **~$0.0006** | **~$0.60** | **$0** | 100% MIT / BSD / ISC |
| **`stem-dj` (Tier 1 — Default)** | Scale-to-zero **NVIDIA L4** (Modal / RunPod) *or* 8-vCPU | ~7 s (L4) / ~35 s (CPU) | **~$0.0018** (L4) / **~$0.004** (CPU) | **~$1.80 – $4.00** | **$0** | 100% MIT (`HTDemucs` + ONNX) |
| **`stable-audio-3` (`Small 433M`, 10 hero edges)** | Scale-to-zero **NVIDIA L4** ($0.00022/s) | ~18 s | **~$0.0040** | **~$4.00** | **$0** | Stability Community License (Free `< $1M/yr` rev) |
| **`stable-audio-3` (`Medium`, 10 hero edges)** | Scale-to-zero **NVIDIA L4** ($0.00022/s) | ~34 s | **~$0.0075** | **~$7.50** | **$0** | Stability Community License (Free `< $1M/yr` rev) |
| **`ace-step` (`1.5 2B Turbo`, 10 hero edges)** | Scale-to-zero **NVIDIA L4 / A10G** | ~30 s | **~$0.0085** | **~$8.50** | **$0** | **Apache-2.0** (No revenue limit) |
| **Proprietary Cloud Music API (10 hero edges)** | Managed external HTTP API | ~25 s | **~$1.0000** ($0.10 × 10) | **~$1,000.00** | ~$0.10 / edge | Paid commercial API terms |

**Storage & Bandwidth (Object Storage + CDN):**
- 1,000 songs × 24 MiB ≈ 24 GB stored @ ~$0.02/GB-month = **~$0.48/month**.

---

## 4. Production Deployment Architecture for `signalsandsorceryapi.com`

Because the live API gateway runs on compact **`2 GB RAM / 2 vCPU`** instances optimized for concurrent HTTP range streaming, **audio separation and neural inference run in an isolated scale-to-zero worker**:

1. **Presigned Upload Staging:** Authenticated user confirms rights attestation and receives a presigned S3/Tigris `PUT` URL (`quarantine/raw/{job_id}`).
2. **Scale-to-Zero Serverless Worker (`Modal` or `RunPod Serverless` L4):**
   - Image pre-bakes `athanor-packer` + ONNX models (and optionally `Stable Audio 3 Small/Medium` or `ACE-Step 1.5` weights).
   - `min_containers = 0`, `scaledown_window = 60s` → **$0.00 idle cost** when no uploads are in flight.
   - Worker runs `athanor_packer.pipeline.pack_song_file(...)`, writes the `.sasplay` archive to staging storage, and notifies the gateway.
3. **Gateway Verification & Publish:** Gateway validates structure, chunk SHA-256 hashes, and bounded-memory FLAC decode before promoting the song to `/s/{song_id}` for instant playback in Minstrel.

### Minimal Serverless Worker Example (`Modal` L4 GPU)

```python
import modal

app = modal.App("athanor-autopack-worker")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("athanor-packer[onnx-stems]")  # Add "stable-audio-tools" / "torch" for Stable Audio 3
)

@app.function(image=image, gpu="L4", timeout=300, scaledown_window=60)
def autopack_song_job(input_url: str, output_put_url: str, transitions: str = "stem-dj") -> dict:
    import tempfile, urllib.request
    from pathlib import Path
    from athanor_packer.pipeline import pack_song_file

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "upload.audio"
        out = Path(tmp) / "output.sasplay"
        urllib.request.urlretrieve(input_url, src)
        result = pack_song_file(src, out, transition_mode=transitions)
        req = urllib.request.Request(
            output_put_url,
            data=out.read_bytes(),
            headers={"Content-Type": "application/vnd.sasplay"},
            method="PUT",
        )
        urllib.request.urlopen(req, timeout=120)
        return result.summary_dict()
```
