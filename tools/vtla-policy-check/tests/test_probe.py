from __future__ import annotations

import numpy as np
import pytest

from vtla_policy_check import codec
from vtla_policy_check.probe import ProtocolProbe
from vtla_policy_check.protocol import ProtocolFault, policy_fault

RIGHT = "ar508_o6_right.v1"
L20 = "ar508_l20_right.v1"


def metadata(contract=RIGHT, name="fixture"):
    return {
        "schema": "evolabs.vtla.policy.v1", "embodiment": contract,
        "observation_keys": ["observation.state", "observation.images.chest_left",
                             "observation.tactile.right", "prompt"],
        "image_layout": "HWC", "image_size": [64, 64], "action_horizon": 2,
        "model_name": name,
    }


def fake_factory(document, behavior="ok", packets=None, change_second=False):
    connections = []

    class Transport:
        def __init__(self, endpoint, timeout, *, container_running=None):
            self.index = len(connections)
            connections.append(self)
            self.closed = False

        def open(self, deadline=None):
            current = dict(document, model_name="changed") if change_second and self.index else document
            return codec.packb(current), current

        def infer(self, packet):
            if packets is not None:
                packets.append(packet)
            dims = 23 if document["embodiment"] == L20 else 13
            if behavior == "shape":
                return {"actions": np.zeros((2, dims - 1), dtype=np.float32)}
            if behavior == "nonfinite":
                return {"actions": np.full((2, dims), np.nan, dtype=np.float32)}
            if behavior == "timeout":
                raise policy_fault("inference_timeout")
            return {"actions": np.zeros((2, dims), dtype=np.float32)}

        def close(self):
            self.closed = True

    return Transport


def run_probe(contract=RIGHT, behavior="ok", packets=None, change_second=False):
    probe = ProtocolProbe("ws://unused", contract, steps=2,
                          transport_factory=fake_factory(metadata(contract), behavior, packets,
                                                        change_second))
    return probe.run()


@pytest.mark.parametrize(("contract", "dims", "grid"), [
    (RIGHT, 13, (5, 10, 4)),
    (L20, 23, (5, 12, 6)),
])
def test_o6_and_l20_observation_samples(contract, dims, grid):
    packets = []
    report = run_probe(contract, packets=packets)
    assert report["action_dims"] == dims
    assert report["steps"] == 2 and report["inference_calls"] == 1
    packet = packets[0]
    assert packet["observation.state"].shape == (dims,)
    assert packet["observation.tactile.right"].shape == grid
    assert packet["observation.images.chest_left"].shape == (64, 64, 3)
    assert packet["vtla.step"] == 0


@pytest.mark.parametrize(("behavior", "reason"), [
    ("shape", "policy_action_shape_invalid"),
    ("nonfinite", "policy_action_not_finite"),
    ("timeout", "inference_timeout"),
])
def test_action_faults_and_timeout(behavior, reason):
    with pytest.raises(ProtocolFault) as caught:
        run_probe(behavior=behavior)
    assert caught.value.reason == reason
    assert (caught.value.category, caught.value.scope) == ("policy_fault", "episode")


def test_metadata_change_is_a_job_fault():
    with pytest.raises(ProtocolFault) as caught:
        run_probe(change_second=True)
    assert caught.value.reason == "policy_metadata_changed"
    assert (caught.value.category, caught.value.scope) == ("policy_fault", "job")
