"""CLI: ``python -m cascade.backends [--json]`` prints a preflight report.

Exit code: 0 available, 2 unavailable/invalid.  Never loads a model or imports
torch_npu unless an experimental NPU backend was explicitly requested.
"""

from __future__ import annotations

import argparse
import json
import sys

from cascade.backends.config import BackendConfig, BackendConfigError
from cascade.backends.selector import collect_capabilities


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cascade backend capability preflight")
    parser.add_argument("--backend", choices=["auto", "native", "vllm-ascend"], default=None)
    parser.add_argument("--device", default=None, help="cpu / cuda[:N] / npu[:N] / auto")
    parser.add_argument(
        "--allow-experimental-npu",
        action="store_true",
        default=None,
        help="explicit opt-in for the experimental native NPU path",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    try:
        config = BackendConfig.from_env_overrides(
            kind=args.backend,
            device=args.device,
            allow_experimental_npu=args.allow_experimental_npu,
        )
    except BackendConfigError as exc:
        print(f"invalid backend config: {exc}", file=sys.stderr)
        return 2

    report = collect_capabilities(config)
    payload = report.to_dict()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"backend={payload['backend']} device={payload['device']} available={payload['available']}")
        for reason in payload["reasons"]:
            print(f"  - {reason}")
        print(f"model_support={payload['model_support']} (must be verified by a real run)")
    return 0 if report.available else 2


if __name__ == "__main__":
    raise SystemExit(main())