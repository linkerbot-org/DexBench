"""``vtla-policy-check <image> --contract <id>`` 命令行入口。"""

from __future__ import annotations

import argparse
import json
import math

from . import __version__
from .contracts import load
from .docker_runner import DockerCLI, DockerSandbox
from .limits import (
    DEFAULT_STEPS,
    INTERNET_REQUEST_TIMEOUT_S,
    REQUEST_TIMEOUT_S,
    STARTUP_TIMEOUT_S,
)
from .probe import ProtocolProbe
from .protocol import ProtocolFault, platform_fault


def _positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def build_parser():
    parser = argparse.ArgumentParser(
        prog="vtla-policy-check",
        description="Static OCI checks and evolabs.vtla.policy.v1 sandbox protocol replay.",
    )
    parser.add_argument("image", help="local OCI/Docker image name or digest; never pulled")
    parser.add_argument("--contract", required=True, help="embodiment contract id")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--gpus", help="Docker GPU expression, 'all', or 'none'; default follows image label")
    parser.add_argument(
        "--network",
        choices=("auto", "offline", "internet"),
        default="auto",
        help="Sandbox network mode ('auto' uses org.evolabs.vtla.network label, defaulting to offline --internal)",
    )
    parser.add_argument("--startup-timeout", type=_positive, default=STARTUP_TIMEOUT_S)
    parser.add_argument("--request-timeout", type=_positive, default=None)
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--version", action="version", version=__version__)
    return parser


def check_image(image, contract_id, *, steps=DEFAULT_STEPS, gpus=None, seed=202,
                startup_timeout=STARTUP_TIMEOUT_S, request_timeout=None,
                network="auto", docker=None):
    load(contract_id)  # 本地合同未知是工具/配置错误，不启动容器。
    if type(steps) is not int or not 1 <= steps <= 10000:
        raise ValueError("steps_must_be_between_1_and_10000")
    docker = docker or DockerCLI()
    static = docker.inspect_image(image, contract_id)
    if network == "auto":
        effective_network = "internet" if static.get("network_mode") == "internet" else "offline"
    else:
        effective_network = network
    eff_req_timeout = (
        request_timeout
        if request_timeout is not None
        else (INTERNET_REQUEST_TIMEOUT_S if effective_network == "internet" else REQUEST_TIMEOUT_S)
    )
    sandbox = DockerSandbox(image, contract_id, gpu_count=static["gpu_count"], gpus=gpus,
                            seed=seed, network_mode=effective_network, cli=docker)
    report = {"schema": "evolabs.vtla.policy-check.v1", "ok": False,
              "image": image, "contract": contract_id, "network_mode": effective_network,
              "static": static}
    try:
        endpoint = sandbox.start()
        probe = ProtocolProbe(endpoint, contract_id, steps=steps,
                              startup_timeout=startup_timeout, request_timeout=eff_req_timeout,
                              container_running=sandbox.container_running)
        report.update(probe.run(), ok=True)
    except ProtocolFault as fault:
        report.update(stage="protocol", fault=fault.as_dict(), container_logs=sandbox.logs())
        return report
    finally:
        cleanup_errors = sandbox.close()
        if cleanup_errors:
            report["cleanup_errors"] = cleanup_errors
            if report["ok"]:
                report.update(ok=False, stage="cleanup",
                              fault=platform_fault("sandbox_cleanup_failed", cleanup_errors).as_dict())
    return report


def main(argv=None):
    args = build_parser().parse_args(argv)
    report = {"schema": "evolabs.vtla.policy-check.v1", "ok": False,
              "image": args.image, "contract": args.contract}
    try:
        report = check_image(args.image, args.contract, steps=args.steps, gpus=args.gpus,
                             seed=args.seed, startup_timeout=args.startup_timeout,
                             request_timeout=args.request_timeout, network=args.network)
    except ProtocolFault as fault:
        report.update(stage=getattr(fault, "stage", None) or "static", fault=fault.as_dict())
    except (ValueError, OSError) as error:
        fault = platform_fault("checker_configuration_invalid", str(error))
        report.update(stage="configuration", fault=fault.as_dict())
    except Exception as error:  # noqa: BLE001 - CLI 必须回稳定归因而非裸栈
        fault = platform_fault("checker_internal_error", f"{type(error).__name__}: {error}")
        report.update(stage="internal", fault=fault.as_dict())
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
