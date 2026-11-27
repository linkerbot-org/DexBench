"""E2 本地沙箱正/反例入口；只操作命名容器和专用网络，不改全局 Docker 配置。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vtla_policy_check.contracts import load
from vtla_policy_check.docker_runner import DockerCLI
from vtla_policy_check.probe import ProtocolProbe
from vtla_policy_check.protocol import JOB, ProtocolFault

from .identity import (
    LOCAL_CONFIG_ID,
    REGISTRY,
    confirm_repo_digest,
    load_manifest,
    verify_local_config_id,
    verify_registry_reference,
)
from .negative import run_negative_probes
from .runner import SharedNetworkSandbox


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True,
                        help="registry 模式仅接受 repo@sha256；本地模式接受离线镜像引用")
    parser.add_argument("--digest-mode", choices=(REGISTRY, LOCAL_CONFIG_ID), default=REGISTRY,
                        help="默认 registry；local-config-id 只用于离线测试")
    parser.add_argument("--manifest", required=True, help="E5 submission-manifest.v1")
    parser.add_argument("--contract", default="ar508_o6_right.v1")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--output", required=True, help="不存在的新日志目录")
    parser.add_argument("--negative", action="store_true", help="增加联网/rootfs 反例及正向对照")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    report = {"schema": "evolabs.vtla.sandbox-check.v1", "ok": False,
              "image": args.image, "contract": args.contract, "digest_mode": args.digest_mode}
    sandbox = None
    stage = "identity"
    try:
        load(args.contract)
        docker = DockerCLI()
        manifest = load_manifest(args.manifest)
        if args.digest_mode == REGISTRY:
            identity = verify_registry_reference(manifest, args.contract, args.image)
            pulled = docker.run("pull", identity["image_reference"], timeout=600)
            if pulled.returncode:
                raise ProtocolFault("platform_fault", JOB, "sandbox_registry_pull_failed",
                                    pulled.stderr.strip()[-500:])
            static = docker.inspect_image(identity["image_reference"], args.contract)
            identity = confirm_repo_digest(identity, static["repo_digests"])
        else:
            static = docker.inspect_image(args.image, args.contract)
            identity = verify_local_config_id(manifest, args.contract, args.image,
                                              static["image_id"])
        report.update(static=static, identity=identity)
        sandbox = SharedNetworkSandbox(identity["image_reference"], args.contract, args.output,
                                       seed=args.seed, docker=docker)
        stage = "startup"
        endpoint = sandbox.start()
        stage = "protocol"
        probe = ProtocolProbe(endpoint, args.contract, steps=args.steps,
                              container_running=sandbox.container_running)
        report.update(probe.run())
        report["namespace"] = sandbox.namespace_evidence()
        report["sandbox"] = {
            "implementation": "local-docker-shared-netns-prototype",
            "upstream": "minimal-host-unix-socket-relay-standin",
            "seccomp": "docker-default", "gpu": False,
            "policy_limits": {"cpus": 2, "memory": "4g", "pids": 128},
            "relay_limits": {"cpus": 1, "memory": "512m", "pids": 64},
        }
        if args.negative:
            stage = "negative"
            report["negative"] = run_negative_probes(sandbox)
            if not report["negative"]["ok"]:
                raise ProtocolFault("platform_fault", JOB, "sandbox_negative_probe_failed")
        report["ok"] = True
        stage = "complete"
    except ProtocolFault as fault:
        report.update(stage=stage, fault=fault.as_dict())
    except (OSError, ValueError) as error:
        fault = ProtocolFault("platform_fault", JOB, "sandbox_configuration_invalid", str(error))
        report.update(stage=stage, fault=fault.as_dict())
    except Exception as error:  # noqa: BLE001 - CLI 统一稳定归因，原始内部错误留在分置日志
        fault = ProtocolFault("platform_fault", JOB, "sandbox_internal_error",
                              f"{type(error).__name__}: {error}")
        report.update(stage=stage, fault=fault.as_dict())
    finally:
        if sandbox is not None:
            cleanup_errors = sandbox.close()
            if cleanup_errors:
                report["cleanup_errors"] = cleanup_errors
                if report["ok"]:
                    report.update(ok=False, stage="cleanup",
                                  fault=ProtocolFault("platform_fault", JOB,
                                                      "sandbox_cleanup_failed",
                                                      cleanup_errors).as_dict())
            report_path = Path(args.output) / "internal" / "report.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                               allow_nan=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
