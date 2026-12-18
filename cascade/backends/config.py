"""Backend configuration: parsing only, no torch import.

Phase A deliberately keeps device selection separate from execution.  The
module must stay importable on Windows without torch, and must never import
``torch_npu`` unless an explicitly experimental NPU backend is requested.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

BackendKind = Literal["auto", "native", "vllm-ascend"]
DeviceKind = Literal["cpu", "cuda", "npu"]

_BACKENDS: tuple[str, ...] = ("auto", "native", "vllm-ascend")
_DEVICES: tuple[str, ...] = ("cpu", "cuda", "npu")
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


class BackendConfigError(ValueError):
    """Invalid backend/device configuration."""


@dataclass(frozen=True, slots=True)
class DeviceSpec:
    """A parsed device such as ``cuda:0`` or ``npu:1``."""

    kind: DeviceKind
    index: int | None = None

    @property
    def torch_device(self) -> str:
        return self.kind if self.index is None else f"{self.kind}:{self.index}"

    def __str__(self) -> str:
        return self.torch_device


def parse_device(raw: str | None) -> DeviceSpec | None:
    """Parse ``cpu`` / ``cuda[:N]`` / ``npu[:N]`` / ``auto``.

    ``None`` and ``auto`` both mean "not specified"; the selector decides.
    """
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text or text == "auto":
        return None
    base, sep, suffix = text.partition(":")
    if base not in _DEVICES:
        raise BackendConfigError(
            f"unsupported device {raw!r}; expected cpu, cuda[:N], npu[:N] or auto"
        )
    if not sep:
        return DeviceSpec(base)  # type: ignore[arg-type]
    if not (suffix.isascii() and suffix.isdigit()):
        raise BackendConfigError(f"invalid device index in {raw!r}; expected a non-negative integer")
    return DeviceSpec(base, int(suffix))  # type: ignore[arg-type]


def _parse_bool(raw: str, *, name: str) -> bool:
    text = raw.strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise BackendConfigError(f"invalid boolean for {name}: {raw!r}")


@dataclass(frozen=True, slots=True)
class BackendConfig:
    """Requested backend.  ``auto`` never selects NPU or vLLM-Ascend."""

    kind: BackendKind = "auto"
    device: str | None = None
    allow_experimental_npu: bool = False

    def __post_init__(self) -> None:
        if self.kind not in _BACKENDS:
            raise BackendConfigError(f"unsupported backend {self.kind!r}; expected {_BACKENDS}")
        parse_device(self.device)  # validate early (returns spec discarded)

    @property
    def device_spec(self) -> DeviceSpec | None:
        return parse_device(self.device)

    @classmethod
    def from_env(cls) -> BackendConfig:
        """Read defaults from ``CASCADE_*``; empty values mean unset."""
        return cls.from_env_overrides()

    @classmethod
    def from_env_overrides(
        cls,
        *,
        kind: str | None = None,
        device: str | None = None,
        allow_experimental_npu: bool | None = None,
    ) -> BackendConfig:
        """Resolve config with per-key CLI overrides.

        Only keys not supplied by the caller read the environment, so an
        invalid env value cannot block an explicit CLI override.
        """
        if kind is None:
            kind = os.environ.get("CASCADE_BACKEND", "auto").strip().lower() or "auto"
        if device is None:
            device = os.environ.get("CASCADE_DEVICE") or None
        if allow_experimental_npu is None:
            raw = os.environ.get("CASCADE_ALLOW_EXPERIMENTAL_NPU") or "0"
            allow_experimental_npu = _parse_bool(
                raw, name="CASCADE_ALLOW_EXPERIMENTAL_NPU"
            )
        return cls(
            kind=kind,  # type: ignore[arg-type]
            device=device,
            allow_experimental_npu=allow_experimental_npu,
        )


__all__ = [
    "BackendConfig",
    "BackendConfigError",
    "BackendKind",
    "DeviceKind",
    "DeviceSpec",
    "parse_device",
]