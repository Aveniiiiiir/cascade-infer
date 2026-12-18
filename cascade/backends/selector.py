"""Backend selection and capability reporting.

Phase A only resolves *which* backend would run and whether prerequisites are
present.  It does not execute NPU work and never falls back silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cascade.backends import probe
from cascade.backends.config import (
    BackendConfig,
    BackendConfigError,
    BackendKind,
    DeviceSpec,
)


class BackendUnavailableError(RuntimeError):
    """Requested backend cannot run; ``code`` is a stable machine-readable tag."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class BackendSelection:
    backend: str  # resolved: "native" or "vllm-ascend"
    device: DeviceSpec
    experimental: bool
    reason: str
    #: Phase A has no NPU execution and no vLLM-Ascend serving adapter; the
    #: resolver still reports prerequisites so preflight is useful, but callers
    #: must refuse to serve until the corresponding phase lands.
    execution_implemented: bool = True


def _auto_device() -> DeviceSpec:
    return DeviceSpec("cuda") if probe.torch_cuda_available() else DeviceSpec("cpu")


def _resolve_native(config: BackendConfig) -> BackendSelection:
    spec = config.device_spec
    if spec is None:
        spec = _auto_device()
        return BackendSelection("native", spec, False, f"auto selected {spec}")
    if spec.kind == "npu":
        if not config.allow_experimental_npu:
            raise BackendUnavailableError(
                "npu_requires_experimental_opt_in",
                "NPU 是实验路径：需显式设置 allow_experimental_npu=true "
                "（CLI: --allow-experimental-npu；env: CASCADE_ALLOW_EXPERIMENTAL_NPU=1）",
            )
        ok, reason = probe.npu_available()
        if not ok:
            raise BackendUnavailableError("npu_unavailable", f"NPU 不可用：{reason}")
        return BackendSelection(
            "native",
            spec,
            True,
            reason + "; native NPU execution 尚未实现（阶段 C）",
            execution_implemented=False,
        )
    if spec.kind == "cuda":
        if not probe.torch_cuda_available():
            raise BackendUnavailableError(
                "cuda_unavailable", "显式请求 cuda，但 torch.cuda.is_available() 为 False"
            )
        if spec.index is not None:
            count = probe.cuda_device_count()
            if spec.index >= count:
                raise BackendUnavailableError(
                    "cuda_index_unavailable",
                    f"cuda:{spec.index} 不存在：当前可见 {count} 张 CUDA 设备",
                )
    return BackendSelection("native", spec, False, f"explicit {spec}")


def _resolve_vllm_ascend(config: BackendConfig) -> BackendSelection:
    spec = config.device_spec or DeviceSpec("npu")
    if spec.kind != "npu":
        raise BackendUnavailableError(
            "vllm_ascend_requires_npu",
            f"vllm-ascend 后端只接受 npu 设备，收到 {spec}",
        )
    missing = [name for name in ("vllm", "vllm_ascend") if not probe.module_available(name)]
    if missing:
        raise BackendUnavailableError(
            "vllm_ascend_dependencies_missing",
            "vllm-ascend 依赖缺失：" + ", ".join(missing) + "（需使用官方 Ascend 镜像）",
        )
    ok, reason = probe.npu_available()
    if not ok:
        raise BackendUnavailableError("npu_unavailable", f"NPU 不可用：{reason}")
    return BackendSelection(
        "vllm-ascend",
        spec,
        True,
        reason + "; vLLM-Ascend serving adapter 尚未实现（阶段 B）",
        execution_implemented=False,
    )


def resolve_backend(config: BackendConfig) -> BackendSelection:
    """Resolve config to a concrete backend, or raise with an actionable code."""
    if config.kind == "auto":
        # ``auto`` is intentionally conservative: never *select* NPU/vLLM on
        # its own, but an explicit ``device=npu`` still goes through native and
        # keeps the explicit experimental opt-in.
        return _resolve_native(
            BackendConfig(
                kind="native",
                device=config.device,
                allow_experimental_npu=config.allow_experimental_npu,
            )
        )
    if config.kind == "native":
        return _resolve_native(config)
    return _resolve_vllm_ascend(config)


@dataclass(frozen=True, slots=True)
class CapabilityReport:
    """Serialisable preflight result.

    ``model_support`` remains ``unverified`` until a real checkpoint loads and
    produces checked output; preflight must never claim support.
    """

    requested_backend: BackendKind
    requested_device: str | None
    backend: str | None
    device: str | None
    available: bool
    reasons: tuple[str, ...]
    versions: dict[str, str | None]
    features: dict[str, bool]
    model_support: str = "unverified"

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_backend": self.requested_backend,
            "requested_device": self.requested_device,
            "backend": self.backend,
            "device": self.device,
            "available": self.available,
            "reasons": list(self.reasons),
            "versions": dict(self.versions),
            "features": dict(self.features),
            "model_support": self.model_support,
        }


def _features(device: str | None) -> dict[str, bool]:
    from cascade.common.env import envs

    is_cuda = device is not None and device.startswith("cuda")
    triton = probe.module_available("triton") and not bool(envs.DISABLE_TRITON) and is_cuda
    return {
        # CUDA graph capture requires the Triton reference path to be steady;
        # report prerequisites instead of only echoing the env switch.
        "cuda_graph": bool(envs.CUDAGRAPH) and triton,
        "triton": triton,
        "fp8_kv": str(envs.KV_DTYPE) == "fp8",
        "ngram": bool(envs.NGRAM_DRAFT),
        "structured_output": probe.structured_output_available(),
    }


def collect_capabilities(config: BackendConfig) -> CapabilityReport:
    """Never raise: an unavailable backend is reported as ``available=False``."""
    versions = probe.package_versions()
    try:
        selection = resolve_backend(config)
    except (BackendUnavailableError, BackendConfigError) as exc:
        code = getattr(exc, "code", "invalid_backend_config")
        return CapabilityReport(
            requested_backend=config.kind,
            requested_device=config.device,
            backend=None,
            device=config.device,
            available=False,
            reasons=(code, str(exc)),
            versions=versions,
            features=_features(config.device),
        )
    return CapabilityReport(
        requested_backend=config.kind,
        requested_device=config.device,
        backend=selection.backend,
        device=str(selection.device),
        available=selection.execution_implemented,
        reasons=(selection.reason,),
        versions=versions,
        features=_features(str(selection.device)),
    )


def ensure_servable(selection: BackendSelection) -> None:
    """Raise if the resolved backend cannot serve yet (phase A guard).

    Kept torch-free so the guard itself is covered by CPU tests instead of
    only being exercised by a real GPU/NPU load.
    """
    if not selection.execution_implemented:
        raise NotImplementedError(
            f"后端 {selection.backend}/{selection.device} 当前仅支持预检，尚不能服务："
            f"{selection.reason}"
        )


__all__ = [
    "BackendSelection",
    "BackendUnavailableError",
    "CapabilityReport",
    "collect_capabilities",
    "ensure_servable",
    "resolve_backend",
]