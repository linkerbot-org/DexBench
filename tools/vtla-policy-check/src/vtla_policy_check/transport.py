"""与 training PolicyTransport 相同的 openPI WebSocket 传输，不依赖训练包。"""

from __future__ import annotations

import time

from . import codec
from .protocol import EPISODE, JOB, policy_fault

CONNECT_RETRY_S = 0.5


class WebSocketTransport:
    def __init__(self, url, timeout, *, container_running=None):
        from websockets.sync.client import connect

        self.url, self.timeout = url, timeout
        self.container_running = container_running
        self.connect_ws = connect
        self.ws = None

    def open(self, deadline=None):
        self.close()
        while True:
            if deadline is None:
                open_timeout = self.timeout
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise policy_fault("startup_timeout", scope=JOB)
                open_timeout = min(self.timeout, remaining)
            try:
                self.ws = self.connect_ws(self.url, compression=None, max_size=64 * 1024 * 1024,
                                          open_timeout=open_timeout, close_timeout=2, proxy=None)
                break
            except OSError as error:
                if deadline is not None and time.monotonic() >= deadline:
                    raise policy_fault("startup_timeout", scope=JOB) from None
                if self.container_running is not None and not self.container_running():
                    raise policy_fault("policy_container_exited", scope=JOB) from None
                if deadline is None:
                    raise policy_fault("policy_connection_refused", detail=type(error).__name__) from None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise policy_fault("startup_timeout", scope=JOB) from None
                time.sleep(min(CONNECT_RETRY_S, remaining))
                if time.monotonic() >= deadline:
                    raise policy_fault("startup_timeout", scope=JOB) from None
            except Exception as error:  # noqa: BLE001 - 非 WebSocket 响应统一为镜像协议故障
                raise policy_fault("policy_websocket_handshake_failed",
                                   scope=JOB if deadline else EPISODE,
                                   detail=f"{type(error).__name__}: {error}") from None
        if deadline is None:
            raw = self._receive_raw(self.timeout, "policy_metadata_timeout", EPISODE)
        else:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise policy_fault("startup_timeout", scope=JOB)
            raw = self._receive_raw(remaining, "startup_timeout", JOB)
        try:
            metadata = codec.unpackb(raw)
        except Exception:  # noqa: BLE001 - 非法 msgpack 不暴露解码器内部异常
            self.close()
            raise policy_fault("policy_metadata_not_msgpack", scope=JOB) from None
        return raw, metadata

    def _receive_raw(self, timeout, timeout_reason, scope):
        from websockets.exceptions import ConnectionClosed

        if self.ws is None:
            raise policy_fault("policy_connection_closed", scope=scope)
        try:
            message = self.ws.recv(timeout=timeout)
        except TimeoutError:
            self.close()
            raise policy_fault(timeout_reason, scope=scope) from None
        except (ConnectionClosed, OSError) as error:
            self.close()
            raise policy_fault("policy_connection_closed", scope=scope, detail=error) from None
        if isinstance(message, str):
            self.close()
            raise policy_fault("policy_text_frame", scope=scope, detail=message)
        return message

    def infer(self, observation):
        from websockets.exceptions import ConnectionClosed

        if self.ws is None:
            raise policy_fault("policy_connection_closed")
        try:
            self.ws.send(codec.packb(observation))
        except (ConnectionClosed, OSError) as error:
            self.close()
            raise policy_fault("policy_connection_closed", detail=error) from None
        raw = self._receive_raw(self.timeout, "inference_timeout", EPISODE)
        try:
            return codec.unpackb(raw)
        except Exception:  # noqa: BLE001
            self.close()
            raise policy_fault("policy_response_not_msgpack") from None

    def close(self):
        if self.ws is not None:
            ws, self.ws = self.ws, None
            try:
                ws.close()
            except Exception:  # noqa: BLE001
                pass
