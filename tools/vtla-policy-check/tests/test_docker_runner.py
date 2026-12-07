from __future__ import annotations

import json

from vtla_policy_check.docker_runner import DockerSandbox


class Completed:
    def __init__(self, stdout="", returncode=0):
        self.stdout, self.returncode, self.stderr = stdout, returncode, ""


class FakeDocker:
    def __init__(self):
        self.commands = []
        self.network = None

    def run(self, *args, timeout=60):
        self.commands.append(args)
        if args[:2] == ("network", "create"):
            self.network = args[-1]
        if args[:2] == ("container", "inspect") and "{{json .}}" in args:
            document = {"NetworkSettings": {"Networks": {self.network: {"IPAddress": "172.30.0.2"}}}}
            return Completed(json.dumps(document))
        if args[:2] == ("container", "inspect"):
            return Completed("true\n")
        if args[0] == "logs":
            return Completed("log")
        return Completed()


def test_sandbox_is_internal_read_only_unprivileged_and_cleaned_up():
    docker = FakeDocker()
    sandbox = DockerSandbox("local:image", "ar508_o6_right.v1", gpu_count=0, cli=docker)
    assert sandbox.start() == "ws://172.30.0.2:8000/"
    create = next(command for command in docker.commands if command[:2] == ("network", "create"))
    assert "--internal" in create
    run = next(command for command in docker.commands if command[0] == "run")
    assert "--read-only" in run and "--cap-drop" in run and "ALL" in run
    assert run[run.index("--user") + 1] == "65532:65532"
    assert "--gpus" not in run and "VTLA_EMBODIMENT=ar508_o6_right.v1" in run
    assert "VTLA_NETWORK_MODE=offline" in run
    assert sandbox.container_running()
    assert sandbox.close() == []
    assert docker.commands[-2][:3] == ("container", "rm", "-f")
    assert docker.commands[-1][:2] == ("network", "rm")


def test_sandbox_internet_mode_allows_bridge_egress():
    docker = FakeDocker()
    sandbox = DockerSandbox(
        "local:agent", "ar508_l20_bimanual.v1", gpu_count=0, network_mode="internet", cli=docker
    )
    assert sandbox.start() == "ws://172.30.0.2:8000/"
    create = next(command for command in docker.commands if command[:2] == ("network", "create"))
    assert "--internal" not in create
    run = next(command for command in docker.commands if command[0] == "run")
    assert "VTLA_NETWORK_MODE=internet" in run
    assert sandbox.close() == []
