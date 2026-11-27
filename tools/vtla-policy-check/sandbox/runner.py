"""本地 Docker 资源编排；共享无路由 netns，宿主上游仅为 Unix socket 转发替身。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

from vtla_policy_check.docker_runner import DockerCLI
from vtla_policy_check.protocol import JOB, ProtocolFault

RELAY_SCRIPT = Path(__file__).with_name("frame_relay.py")


def _platform_fault(reason, detail=None):
    return ProtocolFault("platform_fault", JOB, reason, detail)


def security_args(*, memory, cpus, pids, tmpfs_bytes):
    return [
        "--read-only", "--tmpfs", f"/tmp:rw,noexec,nosuid,size={tmpfs_bytes}",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", str(pids), "--memory", memory, "--cpus", str(cpus),
    ]


def relay_command(name, image, channel, uid, gid):
    return [
        "run", "-d", "--name", name, "--network", "none",
        *security_args(memory="512m", cpus=1, pids=64, tmpfs_bytes=64 * 1024**2),
        "--user", f"{uid}:{gid}",
        "--mount", f"type=bind,src={channel},dst=/run/vtla",
        "--mount", f"type=bind,src={RELAY_SCRIPT},dst=/opt/vtla-sandbox/frame_relay.py,readonly",
        "--env", "HOME=/tmp", "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--entrypoint", "python", image,
        "/opt/vtla-sandbox/frame_relay.py", "container",
        "--socket", "/run/vtla/relay.sock", "--ready-file", "/run/vtla/relay-ready.json",
    ]


def policy_command(name, relay_name, image, contract_id, seed):
    return [
        "run", "-d", "--name", name, "--network", f"container:{relay_name}",
        *security_args(memory="4g", cpus=2, pids=128, tmpfs_bytes=8 * 1024**3),
        "--user", "65532:65532",
        "--env", "VTLA_PORT=8000", "--env", f"VTLA_EMBODIMENT={contract_id}",
        "--env", f"VTLA_SEED={seed}", "--env", "VTLA_DEVICE=cpu",
        "--env", "HOME=/tmp", "--env", "PYTHONDONTWRITEBYTECODE=1", image,
    ]


def other_container_command(name, network, image):
    return [
        "run", "-d", "--name", name, "--network", network,
        *security_args(memory="256m", cpus=1, pids=32, tmpfs_bytes=64 * 1024**2),
        "--user", "65532:65532", "--entrypoint", "python", image,
        "-m", "http.server", "18080", "--bind", "0.0.0.0",
    ]


class SharedNetworkSandbox:
    def __init__(self, image_digest, contract_id, output, *, seed=202, docker=None):
        if os.getuid() == 0:
            raise _platform_fault("sandbox_host_root_unsupported")
        self.image, self.contract_id, self.seed = image_digest, contract_id, seed
        self.docker = docker or DockerCLI()
        self.token = uuid.uuid4().hex[:12]
        self.relay = f"vtla-e2-relay-{self.token}"
        self.policy = f"vtla-e2-policy-{self.token}"
        self.other = f"vtla-e2-other-{self.token}"
        self.network = f"vtla-e2-other-net-{self.token}"
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.participant = self.output / "participant"
        self.internal = self.output / "internal"
        self.participant.mkdir()
        self.internal.mkdir()
        # Unix socket 路径有 108 字节上限；短随机目录与长期日志目录分离。
        self.channel = Path(tempfile.mkdtemp(prefix="vtla-e2-"))
        self.docker_log = (self.internal / "docker.log").open("a")
        self.host_log = None
        self.host_process = None
        self.created = []
        self.network_created = False
        self.closed = False
        self.cleanup_errors = []
        self.endpoint = None
        self.other_address = None

    def _run(self, *args, timeout=60):
        result = self.docker.run(*args, timeout=timeout)
        self.docker_log.write(json.dumps({
            "argv": args, "exit_code": result.returncode,
            "stdout": result.stdout[-4000:], "stderr": result.stderr[-4000:],
        }, ensure_ascii=False) + "\n")
        self.docker_log.flush()
        return result

    def _checked(self, *args, timeout=60):
        result = self._run(*args, timeout=timeout)
        if result.returncode:
            raise _platform_fault("sandbox_docker_command_failed", result.stderr.strip()[-500:])
        return result

    def _wait_ready(self, path, process=None, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if path.is_file():
                return json.loads(path.read_text())
            if process is not None and process.poll() is not None:
                raise _platform_fault("sandbox_host_relay_exited", process.returncode)
            time.sleep(0.05)
        raise _platform_fault("sandbox_relay_ready_timeout", path.name)

    def start(self):
        host_ready = self.internal / "host-relay-ready.json"
        self.host_log = (self.internal / "host-relay.log").open("a")
        self.host_process = subprocess.Popen([
            sys.executable, str(RELAY_SCRIPT), "host",
            "--socket", str(self.channel / "relay.sock"),
            "--ready-file", str(host_ready),
        ], stdout=self.host_log, stderr=subprocess.STDOUT)
        try:
            ready = self._wait_ready(host_ready, self.host_process)
            self.endpoint = f"ws://127.0.0.1:{ready['port']}/"
            self.created.append(self.relay)
            self._checked(*relay_command(self.relay, self.image, self.channel,
                                         os.getuid(), os.getgid()))
            self._wait_ready(self.channel / "relay-ready.json")
            self.created.append(self.policy)
            self._checked(*policy_command(self.policy, self.relay, self.image,
                                          self.contract_id, self.seed))
            return self.endpoint
        except Exception:
            self.close()
            raise

    def container_running(self):
        result = self._run("container", "inspect", self.policy, "--format", "{{.State.Running}}")
        return result.returncode == 0 and result.stdout.strip() == "true"

    def exec(self, script, *, timeout=20):
        return self._run("exec", "--user", "65532:65532", self.policy,
                         "python", "-c", script, timeout=timeout)

    def namespace_evidence(self):
        relay_mode = self._checked("container", "inspect", self.relay, "--format",
                                   "{{.HostConfig.NetworkMode}}").stdout.strip()
        policy_mode = self._checked("container", "inspect", self.policy, "--format",
                                    "{{.HostConfig.NetworkMode}}").stdout.strip()
        interfaces = self.exec("import os; print(','.join(sorted(os.listdir('/sys/class/net'))))")
        relay_ns = self._checked("exec", self.relay, "python", "-c",
                                 "import os; print(os.readlink('/proc/self/ns/net'))")
        policy_ns = self.exec("import os; print(os.readlink('/proc/self/ns/net'))")
        listen_script = (
            "import json; print(json.dumps(sorted({int(line.split()[1].split(':')[1], 16) "
            "for path in ('/proc/net/tcp', '/proc/net/tcp6') "
            "for line in open(path).read().splitlines()[1:] if line.split()[3] == '0A'})))"
        )
        listen_ports = self.exec(listen_script)
        evidence = {
            "relay_network_mode": relay_mode, "policy_network_mode": policy_mode,
            "policy_interfaces": interfaces.stdout.strip(),
            "relay_netns": relay_ns.stdout.strip(), "policy_netns": policy_ns.stdout.strip(),
            "lo_listen_ports": json.loads(listen_ports.stdout),
        }
        if (relay_mode != "none" or not policy_mode.startswith("container:")
                or evidence["policy_interfaces"] != "lo"
                or evidence["relay_netns"] != evidence["policy_netns"]
                or evidence["lo_listen_ports"] != [8000]):
            raise _platform_fault("sandbox_namespace_verification_failed", json.dumps(evidence))
        return evidence

    def network_gateway(self, network="bridge"):
        result = self._checked("network", "inspect", network, "--format",
                               "{{(index .IPAM.Config 0).Gateway}}")
        gateway = result.stdout.strip()
        if not gateway:
            raise _platform_fault("sandbox_gateway_unavailable", network)
        return gateway

    def start_other_service(self):
        self._checked("network", "create", "--internal", "--driver", "bridge", self.network)
        self.network_created = True
        self.created.append(self.other)
        self._checked(*other_container_command(self.other, self.network, self.image))
        result = self._checked("container", "inspect", self.other, "--format", "{{json .}}")
        document = json.loads(result.stdout)
        self.other_address = document["NetworkSettings"]["Networks"][self.network]["IPAddress"]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + 15
        while True:
            try:
                with opener.open(f"http://{self.other_address}:18080/", timeout=2) as response:
                    return {"address": self.other_address, "host_http_status": response.status}
            except OSError:
                if time.monotonic() >= deadline:
                    raise _platform_fault("sandbox_other_service_not_ready")
                time.sleep(0.1)

    def _save_logs(self, name):
        result = self._run("logs", "--tail", "200", name)
        target = self.participant / "policy.log" if name == self.policy else self.internal / f"{name}.log"
        target.write_text(result.stdout + result.stderr)

    def close(self):
        if self.closed:
            return list(self.cleanup_errors)
        self.closed = True
        errors = []
        for name in reversed(self.created):
            try:
                self._save_logs(name)
                result = self._run("container", "rm", "-f", name)
                if result.returncode:
                    errors.append(f"{name}:{result.stderr.strip()[-200:]}")
            except (ProtocolFault, OSError) as error:
                errors.append(f"{name}:{error}")
        self.created.clear()
        if self.network_created:
            try:
                result = self._run("network", "rm", self.network)
                if result.returncode:
                    errors.append(result.stderr.strip()[-200:])
            except (ProtocolFault, OSError) as error:
                errors.append(str(error))
            self.network_created = False
        if self.host_process is not None:
            self.host_process.terminate()
            try:
                self.host_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.host_process.kill()
                self.host_process.wait()
            self.host_process = None
        if self.host_log is not None:
            self.host_log.close()
            self.host_log = None
        self.docker_log.close()
        try:
            if self.channel.exists():
                for path in sorted(self.channel.rglob("*"), reverse=True):
                    if path.is_file() or path.is_socket():
                        path.unlink()
                    elif path.is_dir():
                        path.rmdir()
                self.channel.rmdir()
        except OSError as error:
            errors.append(f"channel:{error}")
        self.cleanup_errors = errors
        return list(errors)
