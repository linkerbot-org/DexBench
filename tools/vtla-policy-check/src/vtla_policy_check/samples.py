"""公开、确定性的合同形状观测样例；不含任何测试集或仿真真值。"""

from __future__ import annotations

from functools import cache

import numpy as np

from .protocol import NATIVE_SIZE, build_observation

PROMPT = "Pick up the object and place it in the target area."


@cache
def _image(camera):
    height, width = NATIVE_SIZE
    y = np.arange(height, dtype=np.uint16)[:, None]
    x = np.arange(width, dtype=np.uint16)[None, :]
    offset = sum(camera.encode()) % 251
    red = np.broadcast_to(x + offset, (height, width))
    green = np.broadcast_to(y + offset, (height, width))
    image = np.stack((red, green, x + y + offset), axis=-1)
    return (image % 256).astype(np.uint8)


@cache
def _tactile(shape):
    values = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    return (values % 64).astype(np.uint8)


def observation(spec, episode_id, step):
    """按镜像声明生成一帧；O6 为 13 维/[5,10,4]，L20 为 23 维/[5,12,6]。"""
    contract = spec.embodiment
    state = np.sin((np.arange(contract.dims, dtype=np.float64) + step) / 30.0)
    images = {name: np.roll(_image(name), step % 16, axis=1) for name in spec.cameras}
    tactile = {side: np.roll(_tactile(contract.tactile_shapes[side]), step % 8)
               for side in spec.tactile_sides}
    return build_observation(spec, state=state, images=images, tactile=tactile,
                             prompt=PROMPT, episode_id=episode_id, step=step)
