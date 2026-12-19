"""Tests for starter/policy-check contract parity, codec safety, and live server probes."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import socket
import threading

import numpy as np
import pytest
import websockets

from vtla_policy_check import codec, contracts, probe, protocol, reference_server

REPO_ROOT = Path(__file__).resolve().parents[3]
STARTER_DIR = REPO_ROOT / "starter"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_ws_server(handler, port: int):
    ready = threading.Event()
    stop_box: dict[str, object] = {}

    def target():
        async def runner():
            stop_evt = asyncio.Event()
            stop_box["loop"] = asyncio.get_running_loop()
            stop_box["stop"] = stop_evt
            async with websockets.serve(handler, "127.0.0.1", port, compression=None, max_size=64 * 1024 * 1024):
                ready.set()
                await stop_evt.wait()

        asyncio.run(runner())

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)
    return thread, stop_box


def _stop_ws_server(thread: threading.Thread, stop_box: dict[str, object]) -> None:
    loop = stop_box.get("loop")
    stop_evt = stop_box.get("stop")
    if isinstance(loop, asyncio.AbstractEventLoop) and isinstance(stop_evt, asyncio.Event):
        loop.call_soon_threadsafe(stop_evt.set)
    thread.join(timeout=5.0)


@pytest.mark.parametrize("name", ("ar508_l20_bimanual.v1", "ar508_o6_bimanual.v1"))
def test_starter_contracts_match_policy_check_contracts(name: str) -> None:
    starter_doc = json.loads((STARTER_DIR / f"{name}.json").read_text(encoding="utf-8"))
    canonical_doc = json.loads((contracts.ROOT / f"{name}.json").read_text(encoding="utf-8"))
    canonical = contracts.load(name)
    assert starter_doc == canonical_doc
    assert starter_doc["joint_names"] == list(canonical.joint_names)
    assert canonical.dims == len(starter_doc["joint_names"])


def test_codec_returns_writable_array_and_rejects_unsafe_dtypes() -> None:
    arr = np.arange(8, dtype=np.float32).reshape(2, 4)
    unpacked = codec.unpackb(codec.packb({"a": arr}))["a"]
    assert unpacked.flags.writeable
    unpacked[0, 0] = 99.0
    assert unpacked[0, 0] == 99.0

    with pytest.raises(ValueError):
        codec.packb(np.array([object()], dtype=object))
    with pytest.raises(ValueError):
        codec.unpackb(
            codec.msgpack.packb(
                {b"__ndarray__": True, b"data": b"\x00" * 8, b"dtype": "|O", b"shape": [1]},
                use_bin_type=True,
            )
        )
    with pytest.raises(ValueError):
        codec.unpackb(
            codec.msgpack.packb(
                {b"__ndarray__": True, b"data": None, b"dtype": "<f4", b"shape": [1]},
                use_bin_type=True,
            )
        )


def test_protocol_rejects_boolean_actions() -> None:
    meta = {
        "schema": "evolabs.vtla.policy.v1",
        "embodiment": "ar508_o6_right.v1",
        "observation_keys": ["observation.state", "prompt", "observation.images.head_left"],
        "image_layout": "HWC",
        "image_size": [384, 384],
        "action_horizon": 1,
        "model_name": "test",
        "model_version": "0.1",
    }
    spec = protocol.parse_metadata(meta, "ar508_o6_right.v1")
    with pytest.raises(protocol.ProtocolFault) as exc:
        protocol.parse_actions({"actions": [[True] + [0.0] * 12]}, spec)
    assert exc.value.reason == "policy_action_not_numeric"


@pytest.mark.parametrize("embodiment", ("ar508_l20_bimanual.v1", "ar508_o6_bimanual.v1"))
def test_live_starter_server_passes_protocol_probe(embodiment: str) -> None:
    starter_mod = _load_module("vtla_starter_server", STARTER_DIR / "server.py")
    policy = starter_mod.StarterPolicy(embodiment=embodiment, action_horizon=4)
    port = _free_port()
    thread, stop_box = _run_ws_server(starter_mod.build_ws_handler(policy), port)
    try:
        contract = contracts.load(embodiment)
        report = probe.ProtocolProbe(
            f"ws://127.0.0.1:{port}", embodiment, steps=4, startup_timeout=5.0, request_timeout=5.0
        ).run()
        assert report["contract"] == embodiment
        assert report["action_dims"] == contract.dims
        assert report["inference_calls"] == 1
    finally:
        _stop_ws_server(thread, stop_box)


@pytest.mark.parametrize(
    "embodiment",
    (
        "ar508_l20_bimanual.v1",
        "ar508_l20_bimanual_syn6.v1",
        "ar508_l20_right.v1",
        "ar508_l20_right_syn6.v1",
        "ar508_o6_bimanual.v1",
        "ar508_o6_right.v1",
    ),
)
def test_reference_server_metadata_valid_across_all_contracts(embodiment: str) -> None:
    meta = reference_server.metadata(embodiment)
    spec = protocol.parse_metadata(meta, embodiment)
    assert spec.embodiment.id == embodiment
    assert spec.action_horizon == 4
