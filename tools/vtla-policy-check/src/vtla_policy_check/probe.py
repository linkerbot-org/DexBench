"""断网协议自检：钉住首帧 metadata，新连接复验，再按 action horizon 回放公开样例。"""

from __future__ import annotations

import time
import uuid

from .limits import REQUEST_TIMEOUT_S, STARTUP_TIMEOUT_S
from .protocol import (
    JOB,
    ProtocolFault,
    latency_summary,
    metadata_digest,
    parse_actions,
    parse_metadata,
    policy_fault,
)
from .samples import observation
from .transport import WebSocketTransport


class ProtocolProbe:
    def __init__(self, endpoint, contract_id, *, steps=50,
                 startup_timeout=STARTUP_TIMEOUT_S, request_timeout=REQUEST_TIMEOUT_S,
                 transport_factory=WebSocketTransport, container_running=None):
        if type(steps) is not int or not 1 <= steps <= 10000:
            raise ValueError("steps_must_be_between_1_and_10000")
        self.endpoint, self.contract_id, self.steps = endpoint, contract_id, steps
        self.startup_timeout, self.request_timeout = startup_timeout, request_timeout
        self.transport_factory = transport_factory
        self.container_running = container_running

    def _transport(self):
        return self.transport_factory(self.endpoint, self.request_timeout,
                                      container_running=self.container_running)

    @staticmethod
    def _handshake(transport, deadline=None):
        raw, metadata = transport.open(deadline)
        return raw, metadata, metadata_digest(raw)

    def run(self):
        first = self._transport()
        try:
            _raw, metadata, digest = self._handshake(
                first, time.monotonic() + self.startup_timeout)
            spec = parse_metadata(metadata, self.contract_id)
        finally:
            first.close()
        transport = self._transport()
        latencies = []
        try:
            # 第二个连接模拟新 episode；metadata 原始字节和解码字典都不能变化。
            _second_raw, second_metadata, second_digest = self._handshake(transport)
            if second_digest != digest or second_metadata != metadata:
                raise policy_fault("policy_metadata_changed", scope=JOB)
            episode_id = uuid.uuid4().hex
            calls = 0
            for step in range(0, self.steps, spec.action_horizon):
                packet = observation(spec, episode_id, step)
                started = time.perf_counter()
                result = transport.infer(packet)
                latencies.append(time.perf_counter() - started)
                actions, _info = parse_actions(result, spec)
                calls += 1
                if actions.shape != (spec.action_horizon, spec.embodiment.dims):
                    raise ProtocolFault("platform_fault", "episode", "checker_action_projection_invalid")
            return {
                "contract": self.contract_id,
                "metadata": metadata,
                "metadata_sha256": digest,
                "steps": self.steps,
                "inference_calls": calls,
                "action_horizon": spec.action_horizon,
                "action_dims": spec.embodiment.dims,
                "latency": latency_summary(latencies),
            }
        finally:
            transport.close()
