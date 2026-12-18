"""Environment probes used by backend selection and capability reports.

Nothing here imports torch or torch_npu at module import time.  CUDA probing
imports torch lazily only when the package exists; NPU probing is invoked only
for explicitly requested experimental NPU configurations.
"""

from __future__ import annotations

import importlib.util
from importlib import metadata

_PACKAGES: tuple[str, ...] = (
    "torch",
    "torch_npu",
    "vllm",
    "vllm_ascend",
    "transformers",
    "triton",
    "xgrammar",
)


def module_available(name: str) -> bool:
    """Return whether ``name`` is importable, without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def package_version(name: str) -> str | None:
    """Installed distribution version, or ``None`` when not installed."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def package_versions() -> dict[str, str | None]:
    return {name: package_version(name) for name in _PACKAGES}


def torch_cuda_available() -> bool:
    """CUDA availability.  Never raises; missing/broken torch means ``False``."""
    if not module_available("torch"):
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - broken driver / import error
        return False


def cuda_device_count() -> int:
    """CUDA device count; 0 when torch/CUDA is unavailable."""
    if not module_available("torch"):
        return 0
    try:
        import torch

        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:  # pragma: no cover - broken driver / import error
        return 0


def npu_available() -> tuple[bool, str]:
    """Return ``(available, reason)`` for an explicit NPU request.

    A missing ``torch_npu`` is reported without importing torch.  Import errors
    and unavailable devices are surfaced instead of being treated as CPU.
    """
    if not module_available("torch_npu"):
        return False, "torch_npu is not installed (install a CANN-matched torch_npu build)"
    if not module_available("torch"):
        return False, "torch is required before torch_npu"
    try:
        import torch
        import torch_npu  # noqa: F401  (registers the npu device)

        npu = getattr(torch, "npu", None)
        if npu is None:
            return False, "torch has no npu namespace after importing torch_npu"
        if not bool(npu.is_available()):
            return False, "torch_npu imported but no Ascend device is available"
        return True, "npu available"
    except Exception as exc:  # pragma: no cover - depends on CANN runtime
        return False, f"torch_npu probe failed: {type(exc).__name__}: {exc}"


def structured_output_available() -> bool:
    return module_available("xgrammar")


__all__ = [
    "cuda_device_count",
    "module_available",
    "npu_available",
    "package_version",
    "package_versions",
    "structured_output_available",
    "torch_cuda_available",
]