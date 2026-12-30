"""ONNX Runtime hardware provider management and model cache utilities."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import shutil

PROVIDER_PRIORITY = (
    "CUDAExecutionProvider",
    "CoreMLExecutionProvider",
    "DirectMLExecutionProvider",
    "CPUExecutionProvider",
)


@dataclass(frozen=True)
class RuntimeCapabilities:
    """Detected local inference providers and optional open-source backends."""

    model_cache_dir: str
    onnx_providers: tuple[str, ...]
    preferred_onnx_providers: tuple[str, ...]
    has_demucs_onnx: bool
    sas_stem_splitter_bin: str | None
    sas_stem_splitter_models: str | None
    has_stable_audio_tools: bool
    has_ace_step: bool


def default_model_cache_dir() -> Path:
    """Return content-addressed cache directory for ONNX models."""
    override = os.environ.get("ATHANOR_MODEL_DIR") or os.environ.get("SAS_PACK_MODEL_DIR")
    if override:
        return Path(override).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return (base / "signalsandsorcery" / "models").resolve()


def preferred_onnx_providers() -> list[str]:
    """Select ordered ONNX Runtime execution providers supported on this host."""
    try:
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]

    chosen = [p for p in PROVIDER_PRIORITY if p in avail]
    if "CPUExecutionProvider" not in chosen:
        chosen.append("CPUExecutionProvider")
    return chosen


def detect_sas_stem_splitter() -> tuple[str | None, str | None]:
    """Locate native `sas-stem-splitter` (`demucs.cpp`) binary and ggml weights if present."""
    import platform

    bin_env = os.environ.get("SAS_STEM_SPLITTER_BIN")
    model_env = os.environ.get("SAS_STEM_SPLITTER_MODEL_PATH")
    arch = "arm64" if platform.machine().lower() in {"arm64", "aarch64"} else "x86_64"

    bin_path: str | None = None
    if bin_env and Path(bin_env).is_file():
        bin_path = str(Path(bin_env).resolve())
    else:
        found = shutil.which("sas-stem-splitter")
        if found:
            bin_path = found
        else:
            local_cand = Path.home() / "sas-platform" / "sas-stem-splitter" / "dist" / f"sas-stem-splitter-{arch}" / "sas-stem-splitter"
            if local_cand.is_file():
                bin_path = str(local_cand.resolve())

    model_path: str | None = None
    cand_dirs = [Path(model_env)] if model_env else [
        Path.home() / "sas-platform" / "sas-stem-splitter" / "models" / "htdemucs",
        Path.home() / "sas-platform" / "sas-stem-splitter" / "models" / "htdemucs_ft",
    ]
    for d in cand_dirs:
        if d.is_dir() and (list(d.glob("*.bin")) or list(d.glob("*.ggml"))):
            model_path = str(d.resolve())
            break

    return bin_path, model_path


def detect_capabilities() -> RuntimeCapabilities:
    """Inspect installed wheels, ONNX providers, and optional self-hosted AI backends."""
    try:
        import onnxruntime as ort

        avail = tuple(ort.get_available_providers())
    except Exception:
        avail = ()

    pref = tuple(preferred_onnx_providers())
    bin_path, model_path = detect_sas_stem_splitter()
    return RuntimeCapabilities(
        model_cache_dir=str(default_model_cache_dir()),
        onnx_providers=avail,
        preferred_onnx_providers=pref,
        has_demucs_onnx=importlib.util.find_spec("demucs_onnx") is not None,
        sas_stem_splitter_bin=bin_path,
        sas_stem_splitter_models=model_path,
        has_stable_audio_tools=importlib.util.find_spec("stable_audio_tools") is not None,
        has_ace_step=importlib.util.find_spec("acestep") is not None,
    )
