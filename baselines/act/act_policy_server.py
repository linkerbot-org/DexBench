#!/usr/bin/env python3
"""VTLA-Bench Arena Policy Server for ACT-Touch / ACT-Vision (evolabs.vtla.policy.v1).

Serves:
  - ACT-Touch (46-DoF proprio + 3 RGB cameras + bilateral 12x6 L20 tactile history H=8 + 7-task one-hot)
  - ACT-Vision (46-DoF proprio + 3 RGB cameras + 7-task one-hot, no tactile ablation)

Conforms strictly to `evolabs.vtla.policy.v1`:
  - Binds 0.0.0.0:${VTLA_PORT:-8000}, compression=None, max_size=64 MiB
  - Immediately sends binary msgpack metadata frame on connect
  - Accepts msgpack observation frames, returns {"actions": (action_horizon, 46) float64}
  - Runs fully offline under read-only rootfs, non-root UID 65532.
"""
from __future__ import annotations

import asyncio
import functools
import os
from collections import deque
from pathlib import Path

import msgpack
import numpy as np
import torch
import torch.nn as nn
import websockets
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

# ---- OpenPI-compatible msgpack_numpy codec ----
def _pack_array(obj):
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"],
            dtype=np.dtype(obj[b"dtype"]),
            shape=obj[b"shape"],
        ).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array, use_bin_type=True)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array, raw=False)

CAMERAS = ("head", "wrist_left", "wrist_right")
ARENA_TO_TRAIN_CAM = {
    "head_left": "head",
    "wrist_left": "wrist_left",
    "wrist_right": "wrist_right",
}
TASK_ORDER = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
STATE_DIM = 46
ACTION_DIM = 46
TACTILE_LATENT = 32
TASK_DIM = len(TASK_ORDER)
TACTILE_NORM_SCALE = 32.0

_PROMPT_TO_TASK_IDX: tuple[tuple[tuple[str, ...], int], ...] = (
    (("aluminum can", "slip", "罐子", "止滑", "s1_grasp_slip_recovery"), 0),
    (("+90 degrees", "reorient", "掌心", "重定向", "s2_inhand_reorient"), 1),
    (("blackout", "peg", "bore", "全黑", "孔位", "s3_blind_insertion"), 2),
    (("bottle cap", "unscrew", "瓶盖", "拧开", "s4_bimanual_screw"), 3),
    (("hand over", "mid-air", "递给", "交接", "s5_tactile_handover"), 4),
    (("deformable cup", "craft cup", "套叠", "叠杯", "s6_vbd_cup_stack"), 5),
    (("therapy ball", "opaque bin", "盲抓", "分拣", "s7_vbd_blind_ball_grasp"), 6),
)


def _prompt_to_task_onehot(prompt: str) -> np.ndarray:
    oh = np.zeros((TASK_DIM,), dtype=np.float32)
    low = (prompt or "").lower()
    for keywords, idx in _PROMPT_TO_TASK_IDX:
        if any(kw in low for kw in keywords):
            oh[idx] = 1.0
            return oh
    return oh


class TactileEncoder(nn.Module):
    def __init__(self, history: int = 8, latent_dim: int = TACTILE_LATENT) -> None:
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(10, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.temporal = nn.Sequential(
            nn.Linear(history * 65, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
            nn.Tanh(),
        )

    def forward(self, tactile: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, H = tactile.shape[:2]
        x = tactile.reshape(B * H, 10, 12, 6)
        feat = self.spatial(x).reshape(B, H, 64)
        feat = feat * valid.unsqueeze(-1)
        cat = torch.cat([feat, valid.unsqueeze(-1)], dim=-1).reshape(B, H * 65)
        return self.temporal(cat)


class TactileTokenEncoder(nn.Module):
    """Zero-anchored spatial-temporal tactile encoder for independent Transformer token fusion."""

    def __init__(self, history: int = 4, latent_dim: int = TACTILE_LATENT) -> None:
        super().__init__()
        self.history = int(history)
        self.spatial = nn.Sequential(
            nn.Conv2d(10, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.temporal = nn.Sequential(
            nn.Linear(history * 84, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
        )

    def _encode_raw(self, tactile: torch.Tensor) -> torch.Tensor:
        B, H = tactile.shape[:2]
        x = tactile.reshape(B * H, 10, 12, 6)
        conv_feat = self.spatial(x)
        ch_mean = x.mean(dim=(2, 3))
        ch_max = x.amax(dim=(2, 3))
        feat = torch.cat([conv_feat, ch_mean, ch_max], dim=-1).reshape(B, H * 84)
        return self.temporal(feat)

    def forward(self, tactile: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        z = self._encode_raw(tactile)
        z0 = self._encode_raw(torch.zeros_like(tactile[:1]))
        return torch.tanh(z - z0)


_EMBODIMENT_DOF = {
    "ar508_l20_bimanual.v1": 46,
    "ar508_o6_bimanual.v1": 26,
    "ar508_l20_bimanual_syn6.v1": 26,
    "ar508_l20_right.v1": 23,
    "ar508_o6_right.v1": 13,
    "ar508_l20_right_syn6.v1": 13,
}


def _resolve_embodiment(action_dim: int) -> str:
    env_emb = os.environ.get("VTLA_EMBODIMENT", "").strip()
    if env_emb in _EMBODIMENT_DOF and _EMBODIMENT_DOF[env_emb] == action_dim:
        return env_emb
    return {
        46: "ar508_l20_bimanual.v1",
        26: "ar508_o6_bimanual.v1",
        23: "ar508_l20_right.v1",
        13: "ar508_o6_right.v1",
    }.get(action_dim, "ar508_l20_bimanual.v1")


def _sample_tactile_window(
    cur: list[np.ndarray],
    history: int,
    ring_stride: int,
    *,
    edge_pad: bool,
) -> tuple[np.ndarray, np.ndarray]:
    tac_win = np.zeros((history, 2, 5, 12, 6), dtype=np.float32)
    tac_valid = np.zeros((history,), dtype=np.float32)
    n = len(cur)
    for h in range(history):
        idx = n - 1 - (history - 1 - h) * ring_stride
        if edge_pad:
            tac_win[h] = cur[max(0, idx)]
            tac_valid[h] = 1.0
        elif idx >= 0:
            tac_win[h] = cur[idx]
            tac_valid[h] = 1.0
    return tac_win, tac_valid


def _canonicalize_side_tactile(arr: np.ndarray) -> np.ndarray:
    """Convert single-hand tactile frame to canonical (5, 12, 6) (center-padding O6 10x4 if needed)."""
    if arr.shape[-2:] == (12, 6):
        return arr
    if arr.shape[-2:] == (10, 4):
        out = np.zeros((*arr.shape[:-2], 12, 6), dtype=arr.dtype)
        out[..., 1:11, 1:5] = arr
        return out
    raise ValueError(f"Unsupported tactile shape {arr.shape} (expected (*, 12, 6) or (*, 10, 4))")


class ACTArenaModel(nn.Module):
    def __init__(self, checkpoint_path: Path, device: torch.device) -> None:
        super().__init__()
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        ckpt_args = ckpt.get("args") or {}
        self.stats = ckpt["stats"]
        self.state_dim_raw = int(len(self.stats["state_mean"]))
        self.action_dim = int(len(self.stats["action_mean"]))
        self.embodiment = _resolve_embodiment(self.action_dim)
        self.use_tactile = not bool(ckpt_args.get("no_tactile", False))
        self.tactile_fusion = str(ckpt_args.get("tactile_fusion", "concat"))
        self.contact_gated = bool(ckpt_args.get("contact_gated", False))
        self.image_size = int(ckpt_args.get("image_size", 384))
        self.chunk_size = int(ckpt_args.get("chunk_size", 50))
        self.tactile_history = int(ckpt_args.get("tactile_history", 8))
        self.tactile_stride = max(1, int(ckpt_args.get("tactile_stride", 1)))

        use_token_fusion = self.use_tactile and self.tactile_fusion == "token"
        state_dim = self.state_dim_raw + (TACTILE_LATENT if (self.use_tactile and not use_token_fusion) else 0) + TASK_DIM
        input_features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
            **{
                f"observation.images.{cam}": PolicyFeature(
                    type=FeatureType.VISUAL, shape=(3, self.image_size, self.image_size)
                )
                for cam in CAMERAS
            },
        }
        norm_keys = ["VISUAL", "STATE", "ACTION"]
        if use_token_fusion:
            input_features["observation.environment_state"] = PolicyFeature(
                type=FeatureType.ENV, shape=(TACTILE_LATENT,)
            )
            norm_keys.append("ENV")

        cfg = ACTConfig(
            chunk_size=self.chunk_size,
            n_action_steps=10,
            vision_backbone="resnet18",
            pretrained_backbone_weights=None,  # offline; weights come from checkpoint
            dim_model=512,
            n_heads=8,
            dim_feedforward=3200,
            n_encoder_layers=4,
            n_decoder_layers=1,
            use_vae=True,
            latent_dim=32,
            n_vae_encoder_layers=4,
            dropout=0.1,
            kl_weight=float(ckpt_args.get("kl_weight", 10.0)),
            input_features=input_features,
            output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,))},
            normalization_mapping={k: NormalizationMode.IDENTITY for k in norm_keys},
        )
        self.policy = ACTPolicy(cfg)
        if not self.use_tactile:
            self.tactile_encoder = None
        elif use_token_fusion:
            self.tactile_encoder = TactileTokenEncoder(history=self.tactile_history, latent_dim=TACTILE_LATENT)
        else:
            self.tactile_encoder = TactileEncoder(history=self.tactile_history, latent_dim=TACTILE_LATENT)
        missing, unexpected = self.load_state_dict(ckpt["state_dict"], strict=True)
        print(
            f"[ACTArena] Loaded {checkpoint_path.name} (step={ckpt.get('step')}, "
            f"val_loss={ckpt.get('val_loss')}, use_tactile={self.use_tactile}, "
            f"fusion={self.tactile_fusion}, H={self.tactile_history}, "
            f"missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )

        self.state_mean = np.asarray(self.stats["state_mean"], dtype=np.float32)
        self.state_std = np.maximum(np.asarray(self.stats["state_std"], dtype=np.float32), 1e-6)
        self.action_mean = np.asarray(self.stats["action_mean"], dtype=np.float32)
        self.action_std = np.maximum(np.asarray(self.stats["action_std"], dtype=np.float32), 1e-6)

        self.device = device
        self.to(device)
        self.eval()

    @torch.inference_mode()
    def infer(self, obs: dict, tac_ring: deque[np.ndarray], action_horizon: int = 10) -> np.ndarray:
        raw_state = np.asarray(obs["observation.state"], dtype=np.float32).reshape(self.state_dim_raw)
        norm_state = (raw_state - self.state_mean) / self.state_std
        state_t = torch.from_numpy(norm_state).unsqueeze(0).to(self.device)
        task_t = torch.from_numpy(_prompt_to_task_onehot(str(obs.get("prompt") or ""))).unsqueeze(0).to(self.device)

        policy_batch: dict[str, torch.Tensor] = {}
        if self.use_tactile and self.tactile_encoder is not None:
            raw_left = obs.get("observation.tactile.left")
            left = (
                np.zeros((5, 12, 6), dtype=np.float32)
                if raw_left is None
                else _canonicalize_side_tactile(np.asarray(raw_left, dtype=np.float32)) / TACTILE_NORM_SCALE
            )
            raw_right = obs.get("observation.tactile.right")
            right = (
                np.zeros((5, 12, 6), dtype=np.float32)
                if raw_right is None
                else _canonicalize_side_tactile(np.asarray(raw_right, dtype=np.float32)) / TACTILE_NORM_SCALE
            )
            tac_ring.append(np.stack([left, right], axis=0))
            ring_stride = max(1, round(self.tactile_stride / max(1, action_horizon)))
            if self.tactile_fusion == "token":
                tac_win, _ = _sample_tactile_window(
                    list(tac_ring), self.tactile_history, ring_stride, edge_pad=True
                )
                tac_t = torch.from_numpy(tac_win).unsqueeze(0).to(self.device)
                tac_latent = self.tactile_encoder(tac_t)
                policy_batch["observation.state"] = torch.cat([state_t, task_t], dim=-1)
                policy_batch["observation.environment_state"] = tac_latent
            else:
                tac_win, tac_valid = _sample_tactile_window(
                    list(tac_ring), self.tactile_history, ring_stride, edge_pad=False
                )
                tac_t = torch.from_numpy(tac_win).unsqueeze(0).to(self.device)
                tac_latent = self.tactile_encoder(
                    tac_t,
                    torch.from_numpy(tac_valid).unsqueeze(0).to(self.device),
                )
                if self.contact_gated:
                    has_contact = (tac_t.abs().amax(dim=(1, 2, 3, 4, 5)) > 0).to(tac_latent.dtype).unsqueeze(-1)
                    tac_latent = tac_latent * has_contact
                policy_batch["observation.state"] = torch.cat([state_t, tac_latent, task_t], dim=-1)
        else:
            policy_batch["observation.state"] = torch.cat([state_t, task_t], dim=-1)

        for arena_cam, train_cam in ARENA_TO_TRAIN_CAM.items():
            raw_img = obs.get(f"observation.images.{arena_cam}")
            if raw_img is None:
                img = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
            else:
                img = np.array(raw_img, dtype=np.uint8, copy=True)
            img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
            policy_batch[f"observation.images.{train_cam}"] = img_t

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            chunk = self.policy.predict_action_chunk(policy_batch)
        chunk_np = chunk[0, :, :self.action_dim].float().cpu().numpy()
        return (chunk_np * self.action_std[None, :] + self.action_mean[None, :]).astype(np.float64)


class ChunkSmoother:
    def __init__(
        self,
        action_horizon: int = 10,
        chunk_size: int = 50,
        ensemble_k: float = 0.25,
        ema_alpha: float = 0.65,
        action_dim: int = ACTION_DIM,
    ) -> None:
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.chunk_size = int(chunk_size)
        self.ensemble_k = float(ensemble_k)
        self.ema_alpha = float(ema_alpha)
        max_dq = np.full(self.action_dim, 0.080, dtype=np.float64)
        max_dq[0 : min(14, self.action_dim)] = 0.045
        if self.action_dim == 46:
            max_dq[14:18] = 0.045
            max_dq[30:34] = 0.045
        elif self.action_dim == 26:
            max_dq[14:16] = 0.050
            max_dq[20:22] = 0.050
        self.max_dq = max_dq
        self.max_ddq = np.where(np.arange(self.action_dim) < 14, 0.020, 0.035)
        self._history: list[tuple[int, np.ndarray]] = []
        self._last_cmd: np.ndarray | None = None
        self._last_dq: np.ndarray = np.zeros(self.action_dim, dtype=np.float64)
        self._step_cursor: int = 0

    def reset(self) -> None:
        self._history.clear()
        self._last_cmd = None
        self._last_dq = np.zeros(self.action_dim, dtype=np.float64)
        self._step_cursor = 0

    def step_chunk(self, raw_chunk: np.ndarray, cur_state: np.ndarray) -> np.ndarray:
        t0 = self._step_cursor
        self._history.append((t0, raw_chunk))
        self._history = [(s, ch) for (s, ch) in self._history if s + len(ch) > t0]
        if self._last_cmd is None:
            self._last_cmd = np.asarray(cur_state, dtype=np.float64).reshape(self.action_dim).copy()
            self._last_dq = np.zeros(self.action_dim, dtype=np.float64)
        out = np.zeros((self.action_horizon, self.action_dim), dtype=np.float64)
        for h in range(self.action_horizon):
            t_abs = t0 + h
            w_sum = 0.0
            acc = np.zeros(self.action_dim, dtype=np.float64)
            for s, ch in self._history:
                idx = t_abs - s
                if 0 <= idx < len(ch):
                    age = float(t0 - s) / max(1.0, float(self.action_horizon))
                    w = float(np.exp(-self.ensemble_k * age))
                    acc += w * ch[idx]
                    w_sum += w
            target = acc / w_sum if w_sum > 0.0 else raw_chunk[min(h, len(raw_chunk) - 1)]
            blended = self._last_cmd + self.ema_alpha * (target - self._last_cmd)
            desired_dq = blended - self._last_cmd
            ddq = np.clip(desired_dq - self._last_dq, -self.max_ddq, self.max_ddq)
            dq = np.clip(self._last_dq + ddq, -self.max_dq, self.max_dq)
            cmd = self._last_cmd + dq
            out[h] = cmd
            self._last_cmd = cmd
            self._last_dq = dq
        self._step_cursor += self.action_horizon
        return out


def _contract_observation_keys(embodiment: str, use_tactile: bool) -> list[str]:
    is_bimanual = "bimanual" in embodiment
    obs_keys = ["observation.state", "prompt", "observation.images.head_left"]
    if is_bimanual:
        obs_keys.append("observation.images.wrist_left")
    obs_keys.append("observation.images.wrist_right")
    if use_tactile:
        if is_bimanual:
            obs_keys.append("observation.tactile.left")
        obs_keys.append("observation.tactile.right")
    return obs_keys


def build_metadata(model: ACTArenaModel, model_name: str, model_version: str, action_horizon: int) -> dict:
    obs_keys = _contract_observation_keys(model.embodiment, model.use_tactile)
    image_resize = os.environ.get(
        "IMAGE_RESIZE",
        "stretch" if model.embodiment == "ar508_o6_bimanual.v1" else "letterbox",
    )
    return {
        "schema": "evolabs.vtla.policy.v1",
        "embodiment": model.embodiment,
        "observation_keys": obs_keys,
        "image_layout": "HWC",
        "image_size": [model.image_size, model.image_size],
        "image_resize": image_resize,
        "action_horizon": int(action_horizon),
        "model_name": model_name,
        "model_version": model_version,
    }


async def run_server() -> None:
    port = int(os.environ.get("VTLA_PORT", "8000"))
    dev_str = os.environ.get("VTLA_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_str if (dev_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    checkpoint_path = Path(os.environ.get("CHECKPOINT_PATH", "/opt/models/best.pt"))
    action_horizon = int(os.environ.get("ACTION_HORIZON", "10"))
    model_name = os.environ.get("MODEL_NAME", "act-touch")
    model_version = os.environ.get("MODEL_VERSION", "v1-s1-s7")

    model = ACTArenaModel(checkpoint_path, device)
    meta_doc = build_metadata(model, model_name, model_version, action_horizon)
    metadata_bytes = packb(meta_doc)
    ring_stride = max(1, round(model.tactile_stride / max(1, action_horizon)))
    ring_cap = (model.tactile_history - 1) * ring_stride + 1
    tac_grid = (5, 10, 4) if "o6" in model.embodiment else (5, 12, 6)

    dummy_obs: dict = {
        "observation.state": np.zeros(model.state_dim_raw, dtype=np.float32),
        "prompt": "Warmup.",
    }
    for key in meta_doc["observation_keys"]:
        if key.startswith("observation.images."):
            dummy_obs[key] = np.zeros((model.image_size, model.image_size, 3), dtype=np.uint8)
        elif key.startswith("observation.tactile."):
            dummy_obs[key] = np.zeros(tac_grid, dtype=np.uint8)
    _ = model.infer(dummy_obs, deque(maxlen=ring_cap), action_horizon)
    print(f"[ACTArena] Warmup done on {device}; listening on ws://0.0.0.0:{port}", flush=True)

    async def handler(websocket):
        try:
            await websocket.send(metadata_bytes)
            tac_ring: deque[np.ndarray] = deque(maxlen=ring_cap)
            smoother = ChunkSmoother(
                action_horizon=action_horizon,
                chunk_size=model.chunk_size,
                action_dim=model.action_dim,
            )
            cur_ep: str | None = None
            async for raw in websocket:
                obs = unpackb(raw)
                ep_id = obs.get("vtla.episode_id")
                step = obs.get("vtla.step", 0)
                if ep_id != cur_ep or step == 0:
                    tac_ring.clear()
                    smoother.reset()
                    cur_ep = ep_id
                raw_chunk = model.infer(obs, tac_ring, action_horizon)
                actions = smoother.step_chunk(raw_chunk, obs["observation.state"])
                await websocket.send(packb({"actions": actions}))
        except websockets.exceptions.ConnectionClosed:
            return

    async with websockets.serve(handler, "0.0.0.0", port, compression=None, max_size=64 * 1024 * 1024):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(run_server())
