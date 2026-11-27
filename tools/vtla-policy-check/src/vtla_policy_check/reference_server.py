"""最小 CPU 参考策略：metadata 固定，动作保持当前状态；无状态时返回零动作。"""

from __future__ import annotations

import os

import numpy as np
from websockets.sync.server import serve

from . import codec
from .contracts import load
from .protocol import SCHEMA, STATE_KEY


def metadata(contract_id):
    contract = load(contract_id)
    keys = [STATE_KEY, "observation.images.chest_left", "prompt"]
    keys += [f"observation.tactile.{side}" for side in contract.tactile_sides]
    return {
        "schema": SCHEMA, "embodiment": contract_id, "observation_keys": keys,
        "image_layout": "HWC", "image_size": [180, 320], "image_resize": "stretch",
        "action_horizon": 4, "model_name": "vtla-cpu-hold-reference", "model_version": "1",
    }


def serve_policy(host="0.0.0.0", port=8000, contract_id=None):
    contract_id = contract_id or os.environ.get("VTLA_EMBODIMENT", "ar508_o6_right.v1")
    contract = load(contract_id)
    document = metadata(contract_id)
    metadata_frame = codec.packb(document)  # 同一镜像所有连接逐字节相同。
    horizon = document["action_horizon"]

    def handler(ws):
        ws.send(metadata_frame)
        for message in ws:
            request = codec.unpackb(message)
            if STATE_KEY in request:
                action = np.asarray(request[STATE_KEY], dtype=np.float32)
            else:
                action = np.zeros(contract.dims, dtype=np.float32)
            actions = np.repeat(action[None, :], horizon, axis=0)
            ws.send(codec.packb({"actions": actions,
                                 "server_timing": {"infer_ms": 0.0}}))

    with serve(handler, host, port, compression=None, max_size=64 * 1024 * 1024) as server:
        print(f"VTLA CPU reference listening on {host}:{port} contract={contract_id}", flush=True)
        server.serve_forever()


def main():
    serve_policy(port=int(os.environ.get("VTLA_PORT", "8000")))


if __name__ == "__main__":
    main()
