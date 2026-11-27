from __future__ import annotations

from sandbox.runner import (
    SharedNetworkSandbox,
    other_container_command,
    policy_command,
    relay_command,
)

DIGEST = "sha256:" + "a" * 64


def test_relay_has_no_external_network_and_policy_shares_its_namespace(tmp_path):
    relay = relay_command("relay", DIGEST, tmp_path, 1000, 1000)
    policy = policy_command("policy", "relay", DIGEST, "ar508_o6_right.v1", 202)
    assert relay[relay.index("--network") + 1] == "none"
    assert policy[policy.index("--network") + 1] == "container:relay"
    assert relay[relay.index(DIGEST) + 2] == "container"
    assert policy[-1] == DIGEST
    for command in (relay, policy):
        assert "--read-only" in command
        assert command[command.index("--cap-drop") + 1] == "ALL"
        assert "no-new-privileges" in command
        assert "--pids-limit" in command and "--memory" in command and "--cpus" in command
        assert not any(arg.startswith("seccomp=unconfined") for arg in command)


def test_other_service_is_on_a_separate_internal_network():
    command = other_container_command("other", "other-net", DIGEST)
    assert command[command.index("--network") + 1] == "other-net"
    assert command[-5:] == ["-m", "http.server", "18080", "--bind", "0.0.0.0"]


def test_unix_socket_uses_short_runtime_path(tmp_path):
    sandbox = SharedNetworkSandbox(DIGEST, "ar508_o6_right.v1", tmp_path / "new")
    assert len(str(sandbox.channel / "relay.sock")) < 108
    assert sandbox.channel.parent != sandbox.output
    sandbox.close()


def test_close_is_idempotent_before_start(tmp_path):
    sandbox = SharedNetworkSandbox(DIGEST, "ar508_o6_right.v1", tmp_path / "new")
    assert sandbox.close() == []
    assert sandbox.close() == []
    assert not sandbox.channel.exists()
