from __future__ import annotations

import asyncio

import pytest

from sandbox.frame_relay import MAX_FRAME_BYTES, read_frame, write_frame


class Writer:
    def __init__(self):
        self.data = bytearray()

    def write(self, data):
        self.data.extend(data)

    async def drain(self):
        return None


def test_frame_round_trip_and_oversize_rejection():
    async def run():
        writer = Writer()
        await write_frame(writer, b"msgpack")
        reader = asyncio.StreamReader()
        reader.feed_data(writer.data)
        reader.feed_eof()
        assert await read_frame(reader) == b"msgpack"
        with pytest.raises(TypeError):
            await write_frame(writer, "text")
        too_large = asyncio.StreamReader()
        too_large.feed_data((MAX_FRAME_BYTES + 1).to_bytes(4, "big"))
        with pytest.raises(ValueError, match="relay_frame_too_large"):
            await read_frame(too_large)

    asyncio.run(run())
