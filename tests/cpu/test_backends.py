"""Backend selection tests (no torch required)."""

from __future__ import annotations

import json

import pytest

from cascade.backends import (
    BackendConfig,
    BackendConfigError,
    BackendUnavailableError,
    collect_capabilities,
    ensure_servable,
    parse_device,
    probe,
    resolve_backend,
)


def test_parse_device_accepts_indexed_devices() -> None:
    assert parse_device("cpu") is not None
    assert parse_device("cuda:0").torch_device == "cuda:0"  # type: ignore[union-attr]
    assert parse_device("NPU:3").torch_device == "npu:3"  # type: ignore[union-attr]
    assert parse_device("auto") is None
    assert parse_device(None) is None


@pytest.mark.parametrize("raw", ["tpu", "cuda:-1", "cuda:x", "npu:1:2", "cuda:²", ""])
def test_parse_device_rejects_invalid(raw: str) -> None:
    if raw == "":
        assert parse_device(raw) is None  # empty means "unspecified"
        return
    with pytest.raises(BackendConfigError):
        parse_device(raw)


def test_auto_never_probes_or_selects_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "torch_cuda_available", lambda: False)
    monkeypatch.setattr(
        probe, "npu_available", lambda: pytest.fail("auto must not probe NPU")
    )
    selection = resolve_backend(BackendConfig())
    assert selection.backend == "native"
    assert selection.device.kind == "cpu"
    assert selection.experimental is False


def test_auto_uses_cuda_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "torch_cuda_available", lambda: True)
    selection = resolve_backend(BackendConfig())
    assert selection.device.kind == "cuda"


def test_explicit_cuda_unavailable_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "torch_cuda_available", lambda: False)
    with pytest.raises(BackendUnavailableError) as exc:
        resolve_backend(BackendConfig(kind="native", device="cuda:0"))
    assert exc.value.code == "cuda_unavailable"


def test_npu_requires_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "npu_available", lambda: (True, "ok"))
    with pytest.raises(BackendUnavailableError) as exc:
        resolve_backend(BackendConfig(kind="native", device="npu:0"))
    assert exc.value.code == "npu_requires_experimental_opt_in"


def test_npu_opt_in_without_runtime_reports_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        probe, "npu_available", lambda: (False, "torch_npu is not installed")
    )
    with pytest.raises(BackendUnavailableError) as exc:
        resolve_backend(
            BackendConfig(kind="native", device="npu:0", allow_experimental_npu=True)
        )
    assert exc.value.code == "npu_unavailable"
    assert "torch_npu" in str(exc.value)


def test_auto_with_explicit_npu_keeps_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "npu_available", lambda: (True, "npu available"))
    selection = resolve_backend(
        BackendConfig(device="npu:0", allow_experimental_npu=True)
    )
    assert selection.backend == "native"
    assert selection.device.torch_device == "npu:0"
    assert selection.execution_implemented is False


def test_auto_with_explicit_npu_without_opt_in_still_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(probe, "npu_available", lambda: (True, "npu available"))
    with pytest.raises(BackendUnavailableError) as exc:
        resolve_backend(BackendConfig(device="npu:0"))
    assert exc.value.code == "npu_requires_experimental_opt_in"


def test_explicit_cuda_index_out_of_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "torch_cuda_available", lambda: True)
    monkeypatch.setattr(probe, "cuda_device_count", lambda: 1)
    with pytest.raises(BackendUnavailableError) as exc:
        resolve_backend(BackendConfig(kind="native", device="cuda:7"))
    assert exc.value.code == "cuda_index_unavailable"


def test_npu_opt_in_when_available_is_experimental(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "npu_available", lambda: (True, "npu available"))
    selection = resolve_backend(
        BackendConfig(kind="native", device="npu:1", allow_experimental_npu=True)
    )
    assert selection.device.torch_device == "npu:1"
    assert selection.experimental is True
    assert selection.execution_implemented is False


def test_vllm_ascend_never_selected_by_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "torch_cuda_available", lambda: True)
    assert resolve_backend(BackendConfig()).backend == "native"


def test_vllm_ascend_reports_missing_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "module_available", lambda name: False)
    with pytest.raises(BackendUnavailableError) as exc:
        resolve_backend(BackendConfig(kind="vllm-ascend", device="npu:0"))
    assert exc.value.code == "vllm_ascend_dependencies_missing"


def test_vllm_ascend_rejects_cuda_device() -> None:
    with pytest.raises(BackendUnavailableError) as exc:
        resolve_backend(BackendConfig(kind="vllm-ascend", device="cuda:0"))
    assert exc.value.code == "vllm_ascend_requires_npu"


def test_vllm_ascend_selection_marks_adapter_unimplemented(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(probe, "module_available", lambda name: True)
    monkeypatch.setattr(probe, "npu_available", lambda: (True, "npu available"))
    selection = resolve_backend(BackendConfig(kind="vllm-ascend", device="npu:0"))
    assert selection.backend == "vllm-ascend"
    assert selection.execution_implemented is False
    report = collect_capabilities(BackendConfig(kind="vllm-ascend", device="npu:0"))
    assert report.available is False


def test_ensure_servable_rejects_unimplemented_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(probe, "npu_available", lambda: (True, "npu available"))
    selection = resolve_backend(
        BackendConfig(kind="native", device="npu:0", allow_experimental_npu=True)
    )
    with pytest.raises(NotImplementedError):
        ensure_servable(selection)


def test_ensure_servable_allows_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "torch_cuda_available", lambda: False)
    ensure_servable(resolve_backend(BackendConfig(kind="native", device="cpu")))


def test_capability_report_never_claims_model_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        probe, "npu_available", lambda: (False, "torch_npu is not installed")
    )
    report = collect_capabilities(
        BackendConfig(kind="native", device="npu:0", allow_experimental_npu=True)
    )
    payload = report.to_dict()
    assert payload["available"] is False
    assert payload["model_support"] == "unverified"
    assert "unavailable" not in payload["model_support"]
    json.dumps(payload)  # serialisable


def test_capability_report_npu_not_available_before_execution_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(probe, "npu_available", lambda: (True, "npu available"))
    report = collect_capabilities(
        BackendConfig(kind="native", device="npu:0", allow_experimental_npu=True)
    )
    assert report.available is False
    assert "阶段" in "".join(report.reasons)


def test_capability_report_for_cpu_is_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "torch_cuda_available", lambda: False)
    report = collect_capabilities(BackendConfig(kind="native", device="cpu"))
    assert report.available is True
    assert report.device == "cpu"
    assert report.features["cuda_graph"] is False


def test_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE_BACKEND", "Native")
    monkeypatch.setenv("CASCADE_DEVICE", "cpu")
    monkeypatch.setenv("CASCADE_ALLOW_EXPERIMENTAL_NPU", "1")
    cfg = BackendConfig.from_env()
    assert cfg.kind == "native"
    assert cfg.device == "cpu"
    assert cfg.allow_experimental_npu is True


def test_cli_overrides_bypass_invalid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE_BACKEND", "not-a-backend")
    monkeypatch.setenv("CASCADE_ALLOW_EXPERIMENTAL_NPU", "maybe")
    cfg = BackendConfig.from_env_overrides(
        kind="native", device="cpu", allow_experimental_npu=True
    )
    assert cfg.kind == "native"
    assert cfg.device == "cpu"
    assert cfg.allow_experimental_npu is True


def test_env_empty_bool_means_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE_ALLOW_EXPERIMENTAL_NPU", "")
    assert BackendConfig.from_env().allow_experimental_npu is False


def test_env_invalid_bool_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE_ALLOW_EXPERIMENTAL_NPU", "maybe")
    with pytest.raises(BackendConfigError):
        BackendConfig.from_env()


def test_capability_report_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "torch_cuda_available", lambda: False)
    report = collect_capabilities(BackendConfig(kind="native", device="cuda:0"))
    assert report.available is False
    assert "cuda_unavailable" in report.reasons


def test_features_do_not_claim_triton_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(probe, "torch_cuda_available", lambda: True)
    monkeypatch.setattr(probe, "module_available", lambda name: name != "triton")
    report = collect_capabilities(BackendConfig(kind="native", device="cuda"))
    assert report.features["triton"] is False
    assert report.features["cuda_graph"] is False


def test_package_versions_never_raises() -> None:
    versions = probe.package_versions()
    assert isinstance(versions, dict)
    assert "torch" in versions