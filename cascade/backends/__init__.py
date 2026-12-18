"""Backend selection package (phase A: config, preflight, fail-fast).

Importing this package must not import torch or torch_npu.
"""

from cascade.backends.config import (
    BackendConfig,
    BackendConfigError,
    BackendKind,
    DeviceKind,
    DeviceSpec,
    parse_device,
)
from cascade.backends.selector import (
    BackendSelection,
    BackendUnavailableError,
    CapabilityReport,
    collect_capabilities,
    ensure_servable,
    resolve_backend,
)

__all__ = [
    "BackendConfig",
    "BackendConfigError",
    "BackendKind",
    "BackendSelection",
    "BackendUnavailableError",
    "CapabilityReport",
    "DeviceKind",
    "DeviceSpec",
    "collect_capabilities",
    "ensure_servable",
    "parse_device",
    "resolve_backend",
]