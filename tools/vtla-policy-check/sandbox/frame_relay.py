"""E2 最小帧转发替身：宿主 WebSocket ↔ Unix socket ↔ 同 namespace 策略 WebSocket。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import traceback
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

MAX_FRAME_BYTES = 64 * 1024 * 1024


async def read_frame(reader):
    header = await reader.readexactly(4)
    size = int.from_bytes(header, "big")
    if size > MAX_FRAME_BYTES:
        raise ValueError("relay_frame_too_large")
    return await reader.readexactly(size)


async def write_frame(writer, payload):
    if not isinstance(payload, bytes) or len(payload) > MAX_FRAME_BYTES:
        raise TypeError("relay_frame_invalid")
    writer.write(len(payload).to_bytes(4, "big") + payload)
    await writer.drain()


async def _ws_to_stream(ws, writer):
    async for message in ws:
        await write_frame(writer, message)


async def _stream_to_ws(reader, ws):
    while True:
        try:
            payload = await read_frame(reader)
        except asyncio.IncompleteReadError:
            return
        await ws.send(payload)


async def bridge(ws, reader, writer):
    tasks = {asyncio.create_task(_ws_to_stream(ws, writer)),
             asyncio.create_task(_stream_to_ws(reader, ws))}
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            task.result()
    finally:
        writer.close()
        await writer.wait_closed()


async def _policy_connection(url, startup_timeout):
    deadline = time.monotonic() + startup_timeout
    while True:
        try:
            return await connect(url, compression=None, max_size=MAX_FRAME_BYTES,
                                 open_timeout=min(5, startup_timeout))
        except OSError:
            if time.monotonic() >= deadline:
                raise
            await asyncio.sleep(0.1)


async def container_main(args):
    socket_path = Path(args.socket)
    if socket_path.exists():
        raise RuntimeError("relay_socket_exists")
    lock = asyncio.Lock()

    async def handler(reader, writer):
        async with lock:
            try:
                ws = await _policy_connection(args.policy_url, args.startup_timeout)
                async with ws:
                    await bridge(ws, reader, writer)
            except Exception:  # noqa: BLE001 - 内部日志保留真实转发故障，连接必须关闭
                traceback.print_exc()

    server = await asyncio.start_unix_server(handler, path=str(socket_path))
    Path(args.ready_file).write_text(json.dumps({"ready": True, "socket": str(socket_path)}))
    print(json.dumps({"ready": True, "mode": "container"}), flush=True)
    async with server:
        await server.serve_forever()


async def host_main(args):
    async def handler(ws):
        try:
            reader, writer = await asyncio.open_unix_connection(args.socket)
            await bridge(ws, reader, writer)
        except Exception:  # noqa: BLE001 - 内部日志保留真实替身故障，不向参赛者伪造响应
            traceback.print_exc()

    server = await serve(handler, "127.0.0.1", 0, compression=None,
                         max_size=MAX_FRAME_BYTES)
    port = server.sockets[0].getsockname()[1]
    Path(args.ready_file).write_text(json.dumps({"ready": True, "port": port}))
    print(json.dumps({"ready": True, "mode": "host", "port": port}), flush=True)
    async with server:
        await server.serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    container = subparsers.add_parser("container")
    container.add_argument("--socket", required=True)
    container.add_argument("--policy-url", default="ws://127.0.0.1:8000")
    container.add_argument("--ready-file", required=True)
    container.add_argument("--startup-timeout", type=float, default=60)
    host = subparsers.add_parser("host")
    host.add_argument("--socket", required=True)
    host.add_argument("--ready-file", required=True)
    args = parser.parse_args(argv)
    if os.name != "posix":
        raise RuntimeError("unix_socket_required")
    asyncio.run(container_main(args) if args.mode == "container" else host_main(args))


if __name__ == "__main__":
    main()
