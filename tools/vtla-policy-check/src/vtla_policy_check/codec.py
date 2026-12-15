# Copyright 2026 EvoLabs
# Copyright (c) 2013-2022, Lev E. Givon. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# 改编自 OpenPI（Apache-2.0）的 msgpack_numpy.py；上游又基于
# msgpack-numpy（BSD-3-Clause）。完整版权与 BSD 免责声明见 NOTICE。

"""openPI 兼容的 MessagePack + NumPy 编解码；不接受 object/pickle dtype。"""

from __future__ import annotations

import functools

import msgpack
import numpy as np


def _check_dtype(dtype: np.dtype) -> np.dtype:
    if dtype.kind in ("V", "O", "c") or dtype.hasobject:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return dtype


def pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)):
        _check_dtype(obj.dtype)
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(),
                b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj):
    if b"__ndarray__" in obj:
        data = obj.get(b"data")
        if not isinstance(data, (bytes, bytearray)):
            raise ValueError("Invalid __ndarray__ data buffer")
        dtype = _check_dtype(np.dtype(obj[b"dtype"]))
        return np.ndarray(buffer=data, dtype=dtype, shape=tuple(obj[b"shape"])).copy()
    if b"__npgeneric__" in obj:
        dtype = _check_dtype(np.dtype(obj[b"dtype"]))
        return dtype.type(obj[b"data"])
    return obj


Packer = functools.partial(msgpack.Packer, default=pack_array)
packb = functools.partial(msgpack.packb, default=pack_array)
Unpacker = functools.partial(msgpack.Unpacker, object_hook=unpack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)
