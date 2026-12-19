"""Docker CLI 沙箱：唯一 internal 网络、只读根fs、非特权 UID、显式清理。"""

from __future__ import annotations

import json
import subprocess
import uuid

from .limits import MAX_LOG_CHARS, SANDBOX_GID, SANDBOX_UID, TMPFS_BYTES
from .protocol import JOB, ProtocolFault, platform_fault, policy_fault
from .static_checks import validate_image_list


def _fault(category, reason, detail=None):
    if category == "policy_fault":
        return policy_fault(reason, detail, scope=JOB)
    return ProtocolFault("platform_fault", JOB, reason, detail)


class DockerCLI:
    def __init__(self, executable="docker"):
        self.executable = executable

    def run(self, *args, timeout=60):
        try:
            return subprocess.run([self.executable, *args], capture_output=True, text=True,
                                  timeout=timeout, check=False)
        except (OSError, subprocess.SubprocessError) as error:
            raise platform_fault("docker_unavailable", f"{type(error).__name__}: {error}") from None

    def inspect_image(self, image, contract_id):
        result = self.run("image", "inspect", image, "--format", "{{json .}}")
        if result.returncode:
            detail = result.stderr.strip()[-500:]
            if "Cannot connect" in detail or "permission denied" in detail.lower():
                raise platform_fault("docker_unavailable", detail)
            raise _fault("policy_fault", "image_not_local", detail)
        try:
            document = json.loads(result.stdout)
            # --format 输出单对象；兼容未带 format 的数组测试夹具。
            if isinstance(document, list):
                return validate_image_list(document, contract_id)
            return validate_image_list([document], contract_id)
        except ValueError as error:
            raise platform_fault("docker_inspect_output_invalid", str(error)) from None


class DockerSandbox:
    def __init__(self, image, contract_id, *, gpu_count, gpus=None, seed=202,
                 network_mode="offline", cli=None):
        self.image, self.contract_id = image, contract_id
        self.gpu_count, self.gpus, self.seed = gpu_count, gpus, seed
        self.network_mode = "internet" if network_mode == "internet" else "offline"
        self.docker = cli or DockerCLI()
        self.token = uuid.uuid4().hex[:12]
        self.container = f"vtla-check-{self.token}"
        self.network = f"vtla-check-net-{self.token}"
        self.endpoint = None

    def start(self):
        net_cmd = ["network", "create"]
        if self.network_mode != "internet":
            net_cmd.append("--internal")
        net_cmd += ["--driver", "bridge", self.network]
        result = self.docker.run(*net_cmd)
        if result.returncode:
            self.network = None
            raise platform_fault("docker_network_create_failed", result.stderr.strip()[-500:])
        gpu = self.gpus if self.gpus is not None else ("all" if self.gpu_count else "none")
        use_cpu = (self.gpu_count == 0) or (str(gpu).strip().lower() == "none")
        command = [
            "run", "-d", "--name", self.container, "--network", self.network,
            "--read-only", "--tmpfs", f"/tmp:rw,noexec,nosuid,size={TMPFS_BYTES}",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", f"{SANDBOX_UID}:{SANDBOX_GID}",
            "--env", "VTLA_PORT=8000", "--env", f"VTLA_EMBODIMENT={self.contract_id}",
            "--env", f"VTLA_SEED={self.seed}",
            "--env", f"VTLA_NETWORK_MODE={self.network_mode}",
            "--env", f"VTLA_DEVICE={'cpu' if use_cpu else 'cuda:0'}",
            "--env", "HOME=/tmp", "--env", "PYTHONDONTWRITEBYTECODE=1",
        ]
        if str(gpu).strip().lower() != "none":
            command += ["--gpus", gpu]
        command.append(self.image)
        result = self.docker.run(*command)
        if result.returncode:
            self.close()
            raise _fault("policy_fault", "policy_container_start_failed", result.stderr.strip()[-500:])
        result = self.docker.run("container", "inspect", self.container, "--format", "{{json .}}")
        try:
            document = json.loads(result.stdout)
            address = document["NetworkSettings"]["Networks"][self.network]["IPAddress"]
            if result.returncode or not address:
                raise ValueError("container address unavailable")
        except (ValueError, KeyError, TypeError) as error:
            self.close()
            raise platform_fault("docker_container_inspect_failed", str(error)) from None
        self.endpoint = f"ws://{address}:8000/"
        return self.endpoint

    def container_running(self):
        result = self.docker.run("container", "inspect", self.container, "--format",
                                 "{{.State.Running}}")
        return result.returncode == 0 and result.stdout.strip() == "true"

    def logs(self):
        if not self.container:
            return ""
        result = self.docker.run("logs", "--tail", "100", self.container)
        return (result.stdout + result.stderr)[-MAX_LOG_CHARS:]

    def close(self):
        errors = []
        if self.container:
            result = self.docker.run("container", "rm", "-f", self.container)
            if result.returncode:
                errors.append(result.stderr.strip()[-500:])
            self.container = None
        if self.network:
            result = self.docker.run("network", "rm", self.network)
            if result.returncode:
                errors.append(result.stderr.strip()[-500:])
            self.network = None
        return errors
