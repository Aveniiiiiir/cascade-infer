"""Static deployment-config regression tests (no torch/GPU required).

Terminal review found two upgrade/override bugs that only appear on a real
host: supervisord expanded optional ENV variables that old env files lack,
and systemd's fixed Environment= lines shadowed EnvironmentFile values.
Keep the checks source-based so they run on the Windows development box.
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).parents[2]
_DEPLOY = _ROOT / "deploy"


def _read(rel: str) -> str:
    return (_DEPLOY / rel).read_text(encoding="utf-8")


def test_supervisord_does_not_require_optional_env_expansion() -> None:
    text = _read("supervisord.conf")
    for key in ("ENV_MAX_LEN", "ENV_CASCADE_MODEL", "ENV_CASCADE_API_KEY"):
        assert key not in text, f"supervisord.conf 不应强制展开 {key}（旧 env 升级会起不来）"
    assert "command=/bin/bash /etc/cascade-infer/run_server.sh" in text
    assert 'CASCADE_ROOT="/root/cascade-release-327b3b4"' in text


def test_systemd_does_not_override_env_file() -> None:
    text = _read("systemd/cascade-infer.service")
    assert "EnvironmentFile=/etc/cascade-infer/env" in text
    assert "Environment=CASCADE_KV_DTYPE" not in text
    assert "Environment=MAX_LEN" not in text
    assert "ExecStart=/bin/bash /etc/cascade-infer/run_server.sh" in text
    assert "--max-model-len 4096" not in text
    assert "Environment=CASCADE_ROOT=/opt/cascade-infer" in text


def test_run_server_is_the_single_env_entrypoint() -> None:
    text = _read("run_server.sh")
    assert ". /etc/cascade-infer/env" in text
    assert 'cd "${CASCADE_ROOT:-/root/cascade-release-327b3b4}"' in text
    assert '--model "$CASCADE_MODEL"' in text
    assert '--api-key "$CASCADE_API_KEY"' in text
    assert '--kv-cache-dtype "${CASCADE_KV_DTYPE:-bf16}"' in text
    assert '--max-model-len "${MAX_LEN:-4096}"' in text
    assert '--max-num-seqs "${MAX_SEQS:-16}"' in text
    assert '--backend "$CASCADE_BACKEND"' in text
    assert '--device "$CASCADE_DEVICE"' in text
    assert '--allow-experimental-npu' in text


def test_standalone_supervisor_uses_shared_entrypoint() -> None:
    text = _read("supervisor/cascade-infer.conf")
    assert "command=/bin/bash /etc/cascade-infer/run_server.sh" in text
    assert 'CASCADE_ROOT="/root/cascade-release-327b3b4"' in text
    assert "ENV_CASCADE_API_KEY" not in text


def test_run_server_has_executable_bit_on_posix() -> None:
    import os

    if os.name == "nt":
        return
    assert os.access(_DEPLOY / "run_server.sh", os.X_OK)