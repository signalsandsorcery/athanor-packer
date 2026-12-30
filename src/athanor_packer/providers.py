"""Pluggable Generative AI Transition Providers (`runepact.transition-conditioning` v1).

Implements zero-API-fee self-hosted open-weight audio inpainting adapters matching
`runepact-contract/v3/transition-conditioning.schema.json`:
- `StableAudio3Provider`: Stability AI `Stable Audio 3` (`Small Music` ~433M / `Medium` ~1.4B-2.3B open weights via
  `stable-audio-tools`; $0 API cost, free commercial self-hosting < $1M/yr revenue under Stability Community License).
- `AceStepProvider`: `ACE-Step 1.5` (`2B Turbo` 8-step `repaint`; Apache-2.0 code & weights, zero revenue cap).
- `WebhookTransitionProvider`: Posts standard `runepact.transition-conditioning` JSON requests to any self-hosted
  Modal/RunPod GPU worker or `sas-gateway` endpoint.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
from typing import Any, Protocol
import urllib.request

import numpy as np
import soundfile as sf

from .audio_io import TARGET_SR, load_audio_stereo_48k
from .mir import SceneMir


@dataclass
class GeneratedBridgeResult:
    """Bar-aligned stereo 48 kHz float32 bridge audio returned by a generative provider."""

    audio_48k: np.ndarray  # shape (frames, 2), float32
    trim_frames: int
    model_name: str
    prompt: str
    generated_at: str
    source_option_sha256: str


class TransitionProvider(Protocol):
    """Interface for pluggable AI bridge synthesis backends."""

    def generate_bridge(
        self,
        *,
        tail_audio_48k: np.ndarray,
        head_audio_48k: np.ndarray,
        from_mir: SceneMir,
        to_mir: SceneMir,
        target_bars: int,
        target_bridge_frames: int,
        seed: int,
    ) -> GeneratedBridgeResult: ...


def build_conditioning_prompt(from_mir: SceneMir, to_mir: SceneMir, target_bars: int) -> str:
    """Build concise instrumental bridge conditioning prose from extracted MIR descriptors."""
    delta_e = to_mir.energy - from_mir.energy
    if delta_e > 0.18:
        style = "rising drum fill and filter build-up"
    elif delta_e < -0.18:
        style = "atmospheric breakdown and spacious reverb decay"
    else:
        style = "seamless rhythmic groove turnaround"

    from_chord = from_mir.chords[-1].symbol if from_mir.chords else from_mir.tonal_center.root_name
    to_chord = to_mir.chords[0].symbol if to_mir.chords else to_mir.tonal_center.root_name
    return (
        f"Instrumental {target_bars}-bar musical transition ({style}) at {from_mir.bpm} BPM, "
        f"key {from_mir.tonal_center.label} resolving from {from_chord} into {to_chord}, "
        f"no vocals, locked to beat grid."
    )


def build_transition_conditioning_request(
    *,
    tail_audio_48k: np.ndarray,
    head_audio_48k: np.ndarray,
    from_mir: SceneMir,
    to_mir: SceneMir,
    target_bars: int,
    target_bridge_frames: int,
    seed: int,
    vendor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-compliant `runepact.transition-conditioning` v1 request payload."""

    def _encode_wav_b64(arr: np.ndarray) -> tuple[str, str]:
        buf = io.BytesIO()
        sf.write(buf, arr, TARGET_SR, format="WAV", subtype="PCM_16")
        raw = buf.getvalue()
        return sha256(raw).hexdigest(), "data:audio/wav;base64," + base64.b64encode(raw).decode("ascii")

    tail_sha, tail_b64 = _encode_wav_b64(tail_audio_48k)
    head_sha, head_b64 = _encode_wav_b64(head_audio_48k)
    delta_e = to_mir.energy - from_mir.energy
    intent = "riser" if delta_e > 0.18 else ("breakdown" if delta_e < -0.18 else "drum-fill")

    req: dict[str, Any] = {
        "contract": "runepact.transition-conditioning",
        "requestVersion": 1,
        "sampleRateHz": TARGET_SR,
        "tail": {
            "sceneId": from_mir.scene_id,
            "frames": int(tail_audio_48k.shape[0]),
            "bpm": from_mir.bpm,
            "tonalCenter": from_mir.tonal_center.label,
            "chords": [c.symbol for c in from_mir.chords[-4:]],
            "energy": from_mir.energy,
            "codec": "wav",
            "sha256": tail_sha,
            "uriOrBase64": tail_b64,
        },
        "head": {
            "sceneId": to_mir.scene_id,
            "frames": int(head_audio_48k.shape[0]),
            "bpm": to_mir.bpm,
            "tonalCenter": to_mir.tonal_center.label,
            "chords": [c.symbol for c in to_mir.chords[:4]],
            "energy": to_mir.energy,
            "codec": "wav",
            "sha256": head_sha,
            "uriOrBase64": head_b64,
        },
        "targetBars": float(target_bars),
        "targetFrames": int(min(490_000, max(480, target_bridge_frames))),
        "styleTags": [intent, "instrumental"],
        "forbiddenRoles": ["vocals"],
        "determinismSeed": int(seed),
    }
    if vendor:
        req["vendor"] = vendor
    return req


class WebhookTransitionProvider:
    """Calls any remote or local HTTP server speaking `runepact.transition-conditioning` v1."""

    def __init__(self, endpoint_url: str, api_key: str | None = None, timeout_sec: float = 120.0) -> None:
        self.endpoint_url = endpoint_url
        self.api_key = api_key or os.environ.get("SAS_TRANSITION_API_KEY")
        self.timeout_sec = timeout_sec

    def generate_bridge(
        self,
        *,
        tail_audio_48k: np.ndarray,
        head_audio_48k: np.ndarray,
        from_mir: SceneMir,
        to_mir: SceneMir,
        target_bars: int,
        target_bridge_frames: int,
        seed: int,
    ) -> GeneratedBridgeResult:
        prompt = build_conditioning_prompt(from_mir, to_mir, target_bars)
        payload = build_transition_conditioning_request(
            tail_audio_48k=tail_audio_48k,
            head_audio_48k=head_audio_48k,
            from_mir=from_mir,
            to_mir=to_mir,
            target_bars=target_bars,
            target_bridge_frames=target_bridge_frames,
            seed=seed,
            vendor={"com.signalsandsorcery.prompt": {"text": prompt}},
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        if body.get("contract") != "runepact.transition-conditioning":
            raise ValueError(f"Invalid transition response contract: {body.get('contract')!r}")
        uri_or_b64 = str(body["uriOrBase64"])
        if uri_or_b64.startswith("data:"):
            _, b64_part = uri_or_b64.split(",", 1)
            raw_audio = base64.b64decode(b64_part)
        else:
            raw_audio = base64.b64decode(uri_or_b64)

        bridge_48k, info = load_audio_stereo_48k(raw_audio, filename_hint=f"bridge.{body.get('codec', 'wav')}")
        prov = body.get("provenance") or {}
        return GeneratedBridgeResult(
            audio_48k=bridge_48k,
            trim_frames=int(body.get("trimFromFrames", 480)),
            model_name=str(prov.get("model") or "webhook-generator")[:64],
            prompt=str(prov.get("prompt") or prompt)[:4096],
            generated_at=str(prov.get("generatedAt") or datetime.now(timezone.utc).isoformat()),
            source_option_sha256=info.sha256,
        )


class StableAudio3Provider:
    """Self-hosted Stability AI `Stable Audio 3` (`Small Music` 433M / `Medium`) SAME inpainting provider.

    Uses `stable_audio_tools` locally on CUDA / Apple Silicon MPS / CPU, or delegates to `SAS_STABLE_AUDIO_URL` if a
    self-hosted container endpoint is configured. Free commercial self-hosting under $1M/yr annual revenue under the
    Stability AI Community License.
    """

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or os.environ.get(
            "SAS_STABLE_AUDIO_MODEL", "stabilityai/stable-audio-3-small-music"
        )
        self._loaded: tuple[Any, Any, str] | None = None

    def _ensure_model(self) -> tuple[Any, Any, str]:
        if self._loaded is not None:
            return self._loaded
        try:
            import torch  # type: ignore[import-not-found]
            from stable_audio_tools import get_pretrained_model  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Self-hosted Stable Audio 3 requires `stable-audio-tools` and `torch` "
                "(or set --transition-url to a self-hosted Stable Audio 3 worker). "
                "See docs/HOSTING-AND-MODELS.md for setup."
            ) from exc

        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        model, model_config = get_pretrained_model(self.model_id)
        model = model.to(device).eval()
        self._loaded = (model, model_config, device)
        return self._loaded

    def generate_bridge(
        self,
        *,
        tail_audio_48k: np.ndarray,
        head_audio_48k: np.ndarray,
        from_mir: SceneMir,
        to_mir: SceneMir,
        target_bars: int,
        target_bridge_frames: int,
        seed: int,
    ) -> GeneratedBridgeResult:
        remote_url = os.environ.get("SAS_STABLE_AUDIO_URL")
        if remote_url:
            return WebhookTransitionProvider(remote_url).generate_bridge(
                tail_audio_48k=tail_audio_48k,
                head_audio_48k=head_audio_48k,
                from_mir=from_mir,
                to_mir=to_mir,
                target_bars=target_bars,
                target_bridge_frames=target_bridge_frames,
                seed=seed,
            )

        import torch  # type: ignore[import-not-found]
        from stable_audio_tools.inference.generation import generate_diffusion_cond  # type: ignore[import-not-found]

        from .audio_io import resample_audio

        model, model_config, device = self._ensure_model()
        sr_model = int(model_config.get("sample_rate", 44_100))
        prompt = build_conditioning_prompt(from_mir, to_mir, target_bars)

        # Assemble [tail_context | zeroed inpaint gap | head_context] at model sample rate
        gap_48k = np.zeros((target_bridge_frames, 2), dtype=np.float32)
        context_48k = np.concatenate([tail_audio_48k, gap_48k, head_audio_48k], axis=0)
        context_m = resample_audio(context_48k, TARGET_SR, sr_model)

        t_frames = int(round(tail_audio_48k.shape[0] * sr_model / float(TARGET_SR)))
        g_frames = int(round(target_bridge_frames * sr_model / float(TARGET_SR)))
        total_sec = context_m.shape[0] / float(sr_model)

        init_tensor = torch.from_numpy(context_m.T).unsqueeze(0).to(device)
        mask = torch.ones((1, 1, context_m.shape[0]), device=device)
        mask[:, :, t_frames : t_frames + g_frames] = 0.0  # inpaint masked middle gap

        conditioning = [{"prompt": prompt, "seconds_start": 0, "seconds_total": total_sec}]
        out = generate_diffusion_cond(
            model,
            steps=24,
            cfg_scale=6.0,
            conditioning=conditioning,
            sample_size=context_m.shape[0],
            sample_rate=sr_model,
            seed=seed,
            device=device,
            init_audio=(sr_model, init_tensor),
            inpaint_mask=mask,
        )
        out_np = out.squeeze(0).detach().cpu().numpy().T.astype(np.float32)
        # Splice strictly the inpainted gap bars
        bridge_m = out_np[t_frames : t_frames + g_frames]
        bridge_48k = resample_audio(bridge_m, sr_model, TARGET_SR)[:target_bridge_frames]
        raw_digest = sha256(bridge_48k.tobytes()).hexdigest()
        return GeneratedBridgeResult(
            audio_48k=bridge_48k,
            trim_frames=480,
            model_name=self.model_id.split("/")[-1][:64],
            prompt=prompt,
            generated_at=datetime.now(timezone.utc).isoformat(),
            source_option_sha256=raw_digest,
        )


class AceStepProvider:
    """Self-hosted Apache-2.0 `ACE-Step 1.5` (`2B Turbo`) region-conditioned `repaint` provider."""

    def __init__(self, checkpoint_dir: str | None = None) -> None:
        self.checkpoint_dir = checkpoint_dir or os.environ.get("SAS_ACE_STEP_CHECKPOINT")

    def generate_bridge(
        self,
        *,
        tail_audio_48k: np.ndarray,
        head_audio_48k: np.ndarray,
        from_mir: SceneMir,
        to_mir: SceneMir,
        target_bars: int,
        target_bridge_frames: int,
        seed: int,
    ) -> GeneratedBridgeResult:
        remote_url = os.environ.get("SAS_ACE_STEP_URL")
        if remote_url:
            return WebhookTransitionProvider(remote_url).generate_bridge(
                tail_audio_48k=tail_audio_48k,
                head_audio_48k=head_audio_48k,
                from_mir=from_mir,
                to_mir=to_mir,
                target_bars=target_bars,
                target_bridge_frames=target_bridge_frames,
                seed=seed,
            )

        try:
            from acestep.pipeline_ace_step import ACEStepPipeline  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Self-hosted ACE-Step 1.5 requires `ace-step` (`pip install git+https://github.com/ace-step/ACE-Step`) "
                "or setting SAS_ACE_STEP_URL / --transition-url to a self-hosted worker."
            ) from exc

        import tempfile

        prompt = build_conditioning_prompt(from_mir, to_mir, target_bars)
        gap_48k = np.zeros((target_bridge_frames, 2), dtype=np.float32)
        context_48k = np.concatenate([tail_audio_48k, gap_48k, head_audio_48k], axis=0)
        t_sec = tail_audio_48k.shape[0] / float(TARGET_SR)
        g_sec = target_bridge_frames / float(TARGET_SR)

        pipe = ACEStepPipeline(checkpoint_dir=self.checkpoint_dir)
        with tempfile.TemporaryDirectory(prefix="sas-acestep-") as tmp:
            src_wav = f"{tmp}/context.wav"
            out_wav = f"{tmp}/repainted.wav"
            sf.write(src_wav, context_48k, TARGET_SR, subtype="PCM_16")
            pipe(
                task="repaint",
                src_audio_path=src_wav,
                repaint_start=t_sec,
                repaint_end=t_sec + g_sec,
                prompt=prompt,
                lyrics="[inst]",
                infer_step=8,
                manual_seeds=[seed],
                save_path=out_wav,
            )
            full_out, _ = load_audio_stereo_48k(out_wav)
        t_f = tail_audio_48k.shape[0]
        bridge_48k = full_out[t_f : t_f + target_bridge_frames]
        return GeneratedBridgeResult(
            audio_48k=bridge_48k,
            trim_frames=480,
            model_name="ace-step-1.5-turbo",
            prompt=prompt,
            generated_at=datetime.now(timezone.utc).isoformat(),
            source_option_sha256=sha256(bridge_48k.tobytes()).hexdigest(),
        )
