#!/usr/bin/env python3
"""Train SmolVLA-Touch (450M Flow-Matching VLA + 720-taxel L20 Tactile Encoder) on VTLA-Bench S1-S7.

Architecture:
- Pretrained backbone: lerobot/smolvla_base (SmolVLM2-500M-Video-Instruct frozen vision encoder
  + trainable Flow-Matching Action Expert + trainable state/action projections).
- Tactile branch: TactileEncoder encodes H=8 recent frames of bilateral L20 volar tactile arrays
  (2 hands x 5 fingers x 12 x 6 = 720 taxels) into a 32-d latent vector, concatenated with
  normalized 46-DoF proprioception (78-d state token).
- Output: 46-DoF action chunks (chunk_size=50 @ 30 Hz = 1.67s horizon) conditioned on per-task
  natural-language prompts.
- Disk-safe: saves only trainable parameters (~400 MB/ckpt) + normalization stats + config.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import OrderedDict
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.io import decode_jpeg

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

CAMERAS = ("head", "wrist_left", "wrist_right")
TASK_SLUG_TO_CODE = {
    "s1": "S1",
    "s1_grasp_slip_recovery": "S1",
    "s2": "S2",
    "s2_inhand_reorient": "S2",
    "s3": "S3",
    "s3_blind_insertion": "S3",
    "s4": "S4",
    "s4_bimanual_screw": "S4",
    "s5": "S5",
    "s5_tactile_handover": "S5",
    "s6": "S6",
    "s6_vbd_cup_stack": "S6",
    "s7": "S7",
    "s7_vbd_blind_ball_grasp": "S7",
}
STATE_DIM = 46
ACTION_DIM = 46
TACTILE_LATENT = 32
DEEP_TACTILE_LATENT = 128
COMBINED_STATE_DIM = STATE_DIM + TACTILE_LATENT  # 78


def normalize_task_id(task_id: str) -> str:
    """Normalize short codes (S1-S7) or canonical slugs (s1_grasp_slip_recovery..) to S1-S7."""
    key = str(task_id).strip().lower()
    if key in TASK_SLUG_TO_CODE:
        return TASK_SLUG_TO_CODE[key]
    raise ValueError(f"Unknown VTLA-Bench task identifier: {task_id!r}")


def resolve_dataset_root(data_root: Path) -> Path:
    """Resolve dataset root containing index.json (auto-selecting o6/ cohort subdir when present)."""
    root = Path(data_root)
    if not (root / "index.json").is_file() and (root / "o6" / "index.json").is_file():
        return root / "o6"
    return root


def resolve_jpeg_episode_dir(jpeg_cache_dir: Path, rel_dir: str) -> Path | None:
    """Resolve per-episode JPEG pack cache directory across root and o6/ cohort layouts."""
    for candidate in (jpeg_cache_dir / rel_dir, jpeg_cache_dir / "o6" / rel_dir):
        if (candidate / "offsets.npy").is_file() and (candidate / "frames.jpack").is_file():
            return candidate
    return None


def has_split_episodes(data_root: Path, split: str, tasks: list[str] | None = None) -> bool:
    idx_doc = json.loads((resolve_dataset_root(data_root) / "index.json").read_text(encoding="utf-8"))
    allowed = {normalize_task_id(t) for t in tasks} if tasks else None
    return any(
        ep.get("split") == split and (allowed is None or normalize_task_id(ep["task_id"]) in allowed)
        for ep in idx_doc.get("episodes", [])
    )


def canonicalize_tactile_grid(arr: np.ndarray) -> np.ndarray:
    """Convert tactile frame(s) to canonical (..., 12, 6) layout (center-padding O6 10x4 if needed)."""
    if arr.shape[-2:] == (12, 6):
        return arr
    if arr.shape[-2:] == (10, 4):
        out = np.zeros((*arr.shape[:-2], 12, 6), dtype=arr.dtype)
        out[..., 1:11, 1:5] = arr
        return out
    raise ValueError(f"Unsupported tactile grid shape {arr.shape[-2:]} (expected (12, 6) or (10, 4))")


def canonicalize_episode_tactile(arr: np.ndarray) -> np.ndarray:
    """Canonicalize tactile episode to bilateral (T, 2, 5, 12, 6) uint8 without duplicating single-hand data."""
    padded = canonicalize_tactile_grid(np.asarray(arr, dtype=np.uint8))
    if padded.ndim == 5 and padded.shape[1:3] == (2, 5):
        return padded
    if padded.ndim == 5 and padded.shape[1:3] == (1, 5):
        padded = padded[:, 0]
    if padded.ndim == 4 and padded.shape[1] == 5:
        out = np.zeros((padded.shape[0], 2, 5, 12, 6), dtype=np.uint8)
        out[:, 1] = padded
        return out
    raise ValueError(f"Unsupported episode tactile shape {arr.shape}")


def decode_frame_rgb(video_path: Path, frame_idx: int) -> np.ndarray:
    """Decode a single RGB frame (H, W, 3) uint8 from a short H.264 MP4 using PyAV."""
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        # Estimate target pts from average_rate for fast keyframe seek
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        if frame_idx > 15 and stream.time_base is not None:
            target_sec = max(0.0, (frame_idx - 2) / fps)
            target_pts = int(target_sec / float(stream.time_base))
            container.seek(target_pts, stream=stream, any_frame=False, backward=True)
        last_rgb = None
        for frame in container.decode(stream):
            cur_idx = int(round(float(frame.pts * stream.time_base) * fps)) if frame.pts is not None else 0
            last_rgb = frame.to_ndarray(format="rgb24")
            if cur_idx >= frame_idx:
                return last_rgb
        if last_rgb is not None:
            return last_rgb
    raise RuntimeError(f"Failed to decode frame {frame_idx} from {video_path}")


class VTLASmolVLADataset(Dataset):
    """Task-balanced random-window dataset over preprocessed 384x384 VTLA-Bench episodes."""

    def __init__(
        self,
        data_root: Path,
        split: str = "train",
        chunk_size: int = 50,
        tactile_history: int = 8,
        tactile_stride: int = 1,
        edge_pad_tactile: bool = False,
        epoch_samples: int = 16000,
        seed: int = 42,
        tasks: list[str] | None = None,
        stats_override: dict | None = None,
        recompute_stats: bool = False,
        jpeg_cache_dir: Path | None = None,
        contact_sample_prob: float = 0.0,
        image_size: int = 384,
    ) -> None:
        self.data_root = resolve_dataset_root(data_root)
        self.jpeg_cache_dir = Path(jpeg_cache_dir) if jpeg_cache_dir is not None else None
        self.image_size = int(image_size)
        self.split = split
        self.chunk_size = chunk_size
        self.tactile_history = tactile_history
        self.tactile_stride = max(1, int(tactile_stride))
        self.edge_pad_tactile = bool(edge_pad_tactile)
        self.epoch_samples = epoch_samples
        self.contact_sample_prob = float(contact_sample_prob)

        idx_doc = json.loads((self.data_root / "index.json").read_text(encoding="utf-8"))
        allowed_tasks = {normalize_task_id(t) for t in tasks} if tasks else None
        self.episodes = []
        for raw_ep in idx_doc["episodes"]:
            if raw_ep.get("split") != split:
                continue
            task_code = normalize_task_id(raw_ep["task_id"])
            if allowed_tasks is not None and task_code not in allowed_tasks:
                continue
            self.episodes.append({**raw_ep, "task_code": task_code})
        if not self.episodes:
            raise ValueError(f"No episodes found for split={split} tasks={tasks} in {self.data_root}")

        self.by_task: dict[str, list[dict]] = {}
        for ep in self.episodes:
            self.by_task.setdefault(ep["task_code"], []).append(ep)
        self.task_ids = sorted(self.by_task.keys())

        # Keep traj.npz in RAM (all 350 episodes' traj.npz total < 45 MB!)
        self.traj_cache: dict[str, dict[str, np.ndarray]] = {}
        self.contact_indices: dict[str, np.ndarray] = {}
        self.jpeg_offsets: dict[str, np.ndarray] = {}
        self.jpeg_ep_dirs: dict[str, Path] = {}
        for ep in self.episodes:
            ep_dir = self.data_root / ep["rel_dir"]
            d = np.load(ep_dir / "traj.npz")
            state_arr = d["state"].astype(np.float32)
            ep["n_frames"] = int(ep.get("n_frames") or state_arr.shape[0])
            tac = canonicalize_episode_tactile(d["tactile"])
            self.traj_cache[ep["rel_dir"]] = {
                "state": state_arr,
                "action": d["action"].astype(np.float32),
                "tactile": tac,
            }
            if split == "train":
                fmax = tac.reshape(tac.shape[0], -1).max(axis=1)
                # Frames with active tactile contact (or within 10 frames after contact onset)
                nf_lim = max(1, tac.shape[0] - 1)
                nz = fmax[:nf_lim] > 0
                if nz.any():
                    # Include 10-frame lookback window so contact-history frames are covered
                    win = np.convolve(nz.astype(np.int32), np.ones(11, dtype=np.int32), mode="full")[:nf_lim] > 0
                    self.contact_indices[ep["rel_dir"]] = np.flatnonzero(win)
                else:
                    self.contact_indices[ep["rel_dir"]] = np.empty((0,), dtype=np.int64)
            if self.jpeg_cache_dir is not None:
                ep_cache = resolve_jpeg_episode_dir(self.jpeg_cache_dir, ep["rel_dir"])
                if ep_cache is not None:
                    self.jpeg_ep_dirs[ep["rel_dir"]] = ep_cache
                    self.jpeg_offsets[ep["rel_dir"]] = np.load(ep_cache / "offsets.npy")
        sample_traj = next(iter(self.traj_cache.values()))
        self.state_dim = int(sample_traj["state"].shape[-1])
        self.action_dim = int(sample_traj["action"].shape[-1])

        if stats_override is not None:
            self.stats = stats_override
        elif recompute_stats and split == "train":
            all_s = np.concatenate([v["state"] for v in self.traj_cache.values()], axis=0)
            all_a = np.concatenate([v["action"] for v in self.traj_cache.values()], axis=0)
            self.stats = {
                "state_mean": all_s.mean(axis=0).astype(np.float32).tolist(),
                "state_std": np.maximum(all_s.std(axis=0), 1e-2).astype(np.float32).tolist(),
                "action_mean": all_a.mean(axis=0).astype(np.float32).tolist(),
                "action_std": np.maximum(all_a.std(axis=0), 1e-2).astype(np.float32).tolist(),
            }
        else:
            self.stats = idx_doc["stats"]
        self.state_mean = np.asarray(self.stats["state_mean"], dtype=np.float32)
        self.state_std = np.maximum(np.asarray(self.stats["state_std"], dtype=np.float32), 1e-6)
        self.action_mean = np.asarray(self.stats["action_mean"], dtype=np.float32)
        self.action_std = np.maximum(np.asarray(self.stats["action_std"], dtype=np.float32), 1e-6)

        # Deterministic validation indices
        self.val_pairs: list[tuple[dict, int]] = []
        if split != "train":
            rng = random.Random(seed)
            for ep in self.episodes:
                nf = ep["n_frames"]
                for _ in range(8):
                    self.val_pairs.append((ep, rng.randint(0, max(0, nf - 2))))

    def __len__(self) -> int:
        return self.epoch_samples if self.split == "train" else len(self.val_pairs)

    def __getitem__(self, index: int) -> dict:
        if self.split == "train":
            # Uniformly balance across tasks so every task gets equal gradient steps
            tid = self.task_ids[index % len(self.task_ids)]
            ep = random.choice(self.by_task[tid])
            c_idx = self.contact_indices.get(ep["rel_dir"])
            if (
                self.contact_sample_prob > 0.0
                and c_idx is not None
                and len(c_idx) > 0
                and random.random() < self.contact_sample_prob
            ):
                t = int(c_idx[random.randint(0, len(c_idx) - 1)])
            else:
                t = random.randint(0, max(0, ep["n_frames"] - 2))
        else:
            ep, t = self.val_pairs[index]

        ep_dir = self.data_root / ep["rel_dir"]
        traj = self.traj_cache[ep["rel_dir"]]
        nf = traj["state"].shape[0]
        t = min(t, nf - 1)

        # Normalize proprioception
        state = (traj["state"][t] - self.state_mean) / self.state_std  # (46,)

        # Tactile history window [t - H + 1 .. t], left-padded with zeros
        H = self.tactile_history
        S = self.tactile_stride
        tac_win = np.zeros((H, 2, 5, 12, 6), dtype=np.float32)
        tac_valid = np.zeros((H,), dtype=np.float32)
        for h in range(H):
            src_t = t - S * (H - 1 - h)
            if self.edge_pad_tactile:
                tac_win[h] = traj["tactile"][max(0, src_t)].astype(np.float32) / 32.0
                tac_valid[h] = 1.0
            elif src_t >= 0:
                tac_win[h] = traj["tactile"][src_t].astype(np.float32) / 32.0
                tac_valid[h] = 1.0

        # Action chunk [t .. t + chunk_size - 1], padded with last action if past end
        C = self.chunk_size
        act_chunk = np.zeros((C, self.action_dim), dtype=np.float32)
        act_is_pad = np.zeros((C,), dtype=np.bool_)
        for c in range(C):
            src_t = t + c
            if src_t < nf:
                act_chunk[c] = (traj["action"][src_t] - self.action_mean) / self.action_std
            else:
                act_chunk[c] = (traj["action"][nf - 1] - self.action_mean) / self.action_std
                act_is_pad[c] = True

        # Decode 3 camera RGB images at frame t -> (3, H, W) float32 in [0, 1]
        sample = {
            "state": torch.from_numpy(state),
            "tactile": torch.from_numpy(tac_win),
            "tactile_valid": torch.from_numpy(tac_valid),
            "action": torch.from_numpy(act_chunk),
            "action_is_pad": torch.from_numpy(act_is_pad),
            "task": ep["prompt"],
            "task_id": ep["task_id"],
        }
        if self.jpeg_cache_dir is not None and ep["rel_dir"] in self.jpeg_offsets:
            offs = self.jpeg_offsets[ep["rel_dir"]]
            jpack_dir = self.jpeg_ep_dirs[ep["rel_dir"]]
            with open(jpack_dir / "frames.jpack", "rb") as jf:
                for ci, cam in enumerate(CAMERAS):
                    off, ln = int(offs[ci, t, 0]), int(offs[ci, t, 1])
                    jf.seek(off)
                    raw = jf.read(ln)
                    buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                    img = decode_jpeg(buf).float().div_(255.0)
                    if img.shape[-2:] != (self.image_size, self.image_size):
                        img = F.interpolate(
                            img.unsqueeze(0), size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
                        ).squeeze(0)
                    sample[f"observation.images.{cam}"] = img
        else:
            for cam in CAMERAS:
                rgb = decode_frame_rgb(ep_dir / f"{cam}.mp4", t)
                img = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
                if img.shape[-2:] != (self.image_size, self.image_size):
                    img = F.interpolate(
                        img.unsqueeze(0), size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
                    ).squeeze(0)
                sample[f"observation.images.{cam}"] = img
        return sample


class TactileEncoder(nn.Module):
    """Spatial-temporal encoder for bilateral LinkerHand L20 volar tactile arrays (H, 2, 5, 12, 6)."""

    def __init__(self, history: int = 8, latent_dim: int = TACTILE_LATENT) -> None:
        super().__init__()
        # Per-frame spatial conv over 10 fingers x (12x6) taxel grid
        self.spatial = nn.Sequential(
            nn.Conv2d(10, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),  # -> (32, 6, 3)
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),  # -> (32, 2, 2) = 128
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
        # tactile: (B, H, 2, 5, 12, 6), valid: (B, H)
        B, H = tactile.shape[:2]
        x = tactile.reshape(B * H, 10, 12, 6)
        feat = self.spatial(x).reshape(B, H, 64)
        feat = feat * valid.unsqueeze(-1)
        cat = torch.cat([feat, valid.unsqueeze(-1)], dim=-1).reshape(B, H * 65)
        return self.temporal(cat)


class TactileTokenEncoder(nn.Module):
    """Zero-anchored spatial-temporal tactile encoder for token or Action-Expert fusion."""

    def __init__(self, history: int = 4, latent_dim: int = TACTILE_LATENT, out_std: float | None = 0.01) -> None:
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
        if out_std is not None:
            nn.init.normal_(self.temporal[-1].weight, mean=0.0, std=float(out_std))
            nn.init.zeros_(self.temporal[-1].bias)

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
        has_contact = (tactile.amax(dim=(1, 2, 3, 4, 5)) > 0).to(dtype=z.dtype).unsqueeze(-1)
        return torch.tanh(z - z0) * has_contact


class StateAndTactileTokenProj(nn.Module):
    """Emits [proprio_token, tactile_token] as two independent prefix tokens in SmolVLA."""

    def __init__(self, base_proj: nn.Linear, tac_dim: int = TACTILE_LATENT) -> None:
        super().__init__()
        self.base_proj = base_proj
        self.tac_proj = nn.Linear(tac_dim, base_proj.out_features)
        nn.init.normal_(self.tac_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.tac_proj.bias)
        self._cur_tac: torch.Tensor | None = None

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        s_tok = self.base_proj(state)
        if s_tok.ndim == 2:
            s_tok = s_tok.unsqueeze(1)
        assert self._cur_tac is not None
        t_tok = self.tac_proj(self._cur_tac).unsqueeze(1)
        return torch.cat([s_tok, t_tok], dim=1)


class ActionTimeAndTactileProj(nn.Module):
    """Zero-anchored FiLM + residual tactile conditioning directly on Action Expert tokens.

    Wraps `VLAFlowMatching.action_time_mlp_out` so tactile features flow directly into the
    16 trainable Action Expert layers (bypassing the 16 frozen SmolVLM2 prefix layers).
    When tactile == 0 or dropped out, `z == 0` -> exact identity `h * 1 + 0 == h`.
    """

    def __init__(self, base_out: nn.Linear, tac_dim: int = TACTILE_LATENT) -> None:
        super().__init__()
        self.base_out = base_out
        hidden = base_out.out_features
        self.tac_shift = nn.Linear(tac_dim, hidden, bias=False)
        self.tac_scale = nn.Linear(tac_dim, hidden, bias=False)
        nn.init.zeros_(self.tac_shift.weight)
        nn.init.zeros_(self.tac_scale.weight)
        self._cur_tac: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.base_out(x)
        assert self._cur_tac is not None
        z = self._cur_tac.to(dtype=self.tac_shift.weight.dtype)
        shift = self.tac_shift(z).to(dtype=h.dtype).unsqueeze(1)
        scale = torch.tanh(self.tac_scale(z)).to(dtype=h.dtype).unsqueeze(1)
        return h * (1.0 + scale) + shift


class DeepTactileEncoder(nn.Module):
    """High-sensitivity zero-anchored spatial-temporal tactile encoder for 16-layer Action Expert adaLN.

    Uses log1p(8*x) gentle-contact amplification, per-finger active-taxel area, and explicit
    temporal contact deltas (slip / onset / force-rate), strictly anchored so tactile==0 -> z==0.
    """

    def __init__(self, history: int = 4, latent_dim: int = DEEP_TACTILE_LATENT) -> None:
        super().__init__()
        self.history = int(history)
        self.spatial = nn.Sequential(
            nn.Conv2d(10, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),  # (48, 2, 2) = 192
            nn.Flatten(),
            nn.Linear(192, 64),
            nn.SiLU(),
        )
        in_dim = self.history * 94 + max(0, self.history - 1) * 20
        self.temporal = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
        )

    def _encode_raw(self, tactile: torch.Tensor) -> torch.Tensor:
        # tactile: (B, H, 2, 5, 12, 6), scaled by /32.0
        B, H = tactile.shape[:2]
        x_lin = tactile.reshape(B, H, 10, 12, 6).clamp_min(0.0)
        x_log = torch.log1p(8.0 * x_lin)
        conv_feat = self.spatial(x_log.reshape(B * H, 10, 12, 6)).reshape(B, H, 64)
        ch_mean = x_log.mean(dim=(3, 4))  # (B, H, 10)
        ch_max = x_log.amax(dim=(3, 4))  # (B, H, 10)
        ch_area = (x_lin > 0.005).to(dtype=x_log.dtype).mean(dim=(3, 4))  # (B, H, 10)
        step_feat = torch.cat([conv_feat, ch_mean, ch_max, ch_area], dim=-1).reshape(B, H * 94)
        if H > 1:
            d_mean = (ch_mean[:, 1:] - ch_mean[:, :-1]).reshape(B, (H - 1) * 10)
            d_max = (ch_max[:, 1:] - ch_max[:, :-1]).reshape(B, (H - 1) * 10)
            feat = torch.cat([step_feat, d_mean, d_max], dim=-1)
        else:
            feat = step_feat
        return self.temporal(feat)

    def forward(self, tactile: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        z = self._encode_raw(tactile)
        z0 = self._encode_raw(torch.zeros_like(tactile[:1]))
        has_contact = (tactile.amax(dim=(1, 2, 3, 4, 5)) > 0).to(dtype=z.dtype).unsqueeze(-1)
        return torch.tanh(z - z0) * has_contact


class TactileModulatedRMSNorm(nn.Module):
    """Wraps a LlamaRMSNorm in SmolVLA's Action Expert with zero-anchored adaLN FiLM.

    Bias-free projection guarantees exact identity h*(1+0)+0 == h whenever z == 0 (no contact
    or dropped out), while small std=1e-3 weight init enables immediate step-1 gradients into
    DeepTactileEncoder across all 16 Action Expert layers + final norm (33 sites total).
    """

    def __init__(self, base_norm: nn.Module, tac_dim: int = DEEP_TACTILE_LATENT, hidden_size: int = 720) -> None:
        super().__init__()
        self.base_norm = base_norm
        self.tac_proj = nn.Linear(tac_dim, 2 * hidden_size, bias=False)
        nn.init.normal_(self.tac_proj.weight, mean=0.0, std=1e-3)
        self._cur_tac: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.base_norm(x)
        z = self._cur_tac
        if z is None:
            return h
        ss = self.tac_proj(z.to(dtype=self.tac_proj.weight.dtype)).to(dtype=h.dtype)
        scale, shift = ss.chunk(2, dim=-1)
        scale = torch.tanh(scale).unsqueeze(1)
        shift = shift.unsqueeze(1)
        return (h * (1.0 + scale) + shift).to(dtype=h.dtype)


class SmolVLATouch(nn.Module):
    def __init__(
        self,
        pretrained_dir: Path,
        vlm_model_name: str,
        state_dim_raw: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        image_size: int = 384,
        chunk_size: int = 50,
        tactile_history: int = 8,
        use_tactile: bool = True,
        tactile_fusion: str = "concat",
        state_noise_std: float = 0.0,
        tactile_dropout: float = 0.0,
        contact_gated: bool = False,
        tactile_scale_jitter: float = 0.0,
    ) -> None:
        super().__init__()
        self.state_dim_raw = int(state_dim_raw)
        self.action_dim = int(action_dim)
        self.use_tactile = bool(use_tactile)
        self.tactile_fusion = str(tactile_fusion)
        self.state_noise_std = float(state_noise_std)
        self.tactile_dropout = float(tactile_dropout)
        self.contact_gated = bool(contact_gated)
        self.tactile_scale_jitter = float(tactile_scale_jitter)
        use_token_fusion = self.use_tactile and self.tactile_fusion == "token"
        use_expert_fusion = self.use_tactile and self.tactile_fusion == "expert"
        use_deep_expert_fusion = self.use_tactile and self.tactile_fusion == "deep_expert"
        no_concat_state = use_token_fusion or use_expert_fusion or use_deep_expert_fusion
        state_dim = (
            (self.state_dim_raw + TACTILE_LATENT)
            if (self.use_tactile and not no_concat_state)
            else self.state_dim_raw
        )
        cfg = PreTrainedConfig.from_pretrained(str(pretrained_dir))
        cfg.input_features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
            **{
                f"observation.images.{cam}": PolicyFeature(
                    type=FeatureType.VISUAL, shape=(3, image_size, image_size)
                )
                for cam in CAMERAS
            },
        }
        cfg.output_features = {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,))
        }
        cfg.normalization_mapping = {
            k: NormalizationMode.IDENTITY for k in ("VISUAL", "STATE", "ACTION")
        }
        cfg.max_state_dim = max(48, ((state_dim + 7) // 8) * 8)
        cfg.max_action_dim = max(32, ((self.action_dim + 7) // 8) * 8)
        cfg.vlm_model_name = vlm_model_name
        cfg.load_vlm_weights = False
        cfg.chunk_size = chunk_size
        cfg.n_action_steps = 10
        cfg.num_steps = 10
        cfg.resize_imgs_with_padding = (image_size, image_size)
        cfg.freeze_vision_encoder = True
        cfg.train_expert_only = True
        cfg.train_state_proj = True
        cfg.device = "cpu"

        # Instantiate with our 78-d (touch) or 46-d (vision-only) state / 46-d action config,
        # then load matching weights from smolvla_base
        self.policy = SmolVLAPolicy(cfg)
        from safetensors.torch import load_file

        base_sd = load_file(str(pretrained_dir / "model.safetensors"))
        cur_sd = self.policy.state_dict()
        loadable = {}
        skipped = []
        for k, v in base_sd.items():
            if k in cur_sd and cur_sd[k].shape == v.shape:
                loadable[k] = v
            else:
                skipped.append(k)
        missing, unexpected = self.policy.load_state_dict(loadable, strict=False)
        tag = "SmolVLATouch" if self.use_tactile else "SmolVLAVision"
        print(
            f"[{tag}] Loaded {len(loadable)}/{len(base_sd)} tensors from smolvla_base "
            f"(skipped shape-changed proj layers: {len(skipped)}, missing: {len(missing)})",
            flush=True,
        )

        self._tac_norms: list[TactileModulatedRMSNorm] = []
        if not self.use_tactile:
            self.tactile_encoder = None
        elif use_deep_expert_fusion:
            exp = self.policy.model.vlm_with_expert.lm_expert
            hidden = int(exp.config.hidden_size)
            for layer in exp.layers:
                layer.input_layernorm = TactileModulatedRMSNorm(
                    layer.input_layernorm, tac_dim=DEEP_TACTILE_LATENT, hidden_size=hidden
                )
                layer.post_attention_layernorm = TactileModulatedRMSNorm(
                    layer.post_attention_layernorm, tac_dim=DEEP_TACTILE_LATENT, hidden_size=hidden
                )
                self._tac_norms.append(layer.input_layernorm)
                self._tac_norms.append(layer.post_attention_layernorm)
            exp.norm = TactileModulatedRMSNorm(
                exp.norm, tac_dim=DEEP_TACTILE_LATENT, hidden_size=hidden
            )
            self._tac_norms.append(exp.norm)
            self.tactile_encoder = DeepTactileEncoder(
                history=tactile_history, latent_dim=DEEP_TACTILE_LATENT
            )
        elif use_expert_fusion:
            self.policy.model.action_time_mlp_out = ActionTimeAndTactileProj(
                self.policy.model.action_time_mlp_out, tac_dim=TACTILE_LATENT
            )
            self.tactile_encoder = TactileTokenEncoder(
                history=tactile_history, latent_dim=TACTILE_LATENT, out_std=None
            )
        elif use_token_fusion:
            self.policy.model.state_proj = StateAndTactileTokenProj(
                self.policy.model.state_proj, tac_dim=TACTILE_LATENT
            )
            self.tactile_encoder = TactileTokenEncoder(history=tactile_history, latent_dim=TACTILE_LATENT)
        else:
            self.tactile_encoder = TactileEncoder(history=tactile_history, latent_dim=TACTILE_LATENT)

        # Keep trainable parameters in FP32 for stable AdamW updates under bf16 autocast
        for p in self.parameters():
            if p.requires_grad:
                p.data = p.data.float()

    def forward(self, batch: dict, device: torch.device) -> torch.Tensor:
        state = batch["state"].to(device, non_blocking=True)
        if self.training and self.state_noise_std > 0.0:
            state = state + self.state_noise_std * torch.randn_like(state)
        if self.use_tactile and self.tactile_encoder is not None:
            tac = batch["tactile"].to(device, non_blocking=True)
            if self.training and self.tactile_scale_jitter > 0.0:
                scale = 1.0 + (2.0 * torch.rand((tac.shape[0], 1, 1, 1, 1, 1), device=device, dtype=tac.dtype) - 1.0) * self.tactile_scale_jitter
                tac = tac * scale
            if self.tactile_fusion in ("token", "expert", "deep_expert"):
                tac_latent = self.tactile_encoder(tac)
                if self.training and self.tactile_dropout > 0.0:
                    keep = (torch.rand((tac_latent.shape[0], 1), device=device) >= self.tactile_dropout).to(tac_latent.dtype)
                    tac_latent = tac_latent * keep
                if self.tactile_fusion == "deep_expert":
                    for mod in self._tac_norms:
                        mod._cur_tac = tac_latent
                elif self.tactile_fusion == "expert":
                    self.policy.model.action_time_mlp_out._cur_tac = tac_latent
                else:
                    self.policy.model.state_proj._cur_tac = tac_latent
                combined_state = state
            else:
                tac_valid = batch["tactile_valid"].to(device, non_blocking=True)
                tac_latent = self.tactile_encoder(tac, tac_valid)
                if self.contact_gated:
                    has_contact = (tac.abs().amax(dim=(1, 2, 3, 4, 5)) > 0).to(tac_latent.dtype).unsqueeze(-1)
                    tac_latent = tac_latent * has_contact
                if self.training and self.tactile_dropout > 0.0:
                    keep = (torch.rand((tac_latent.shape[0], 1), device=device) >= self.tactile_dropout).to(tac_latent.dtype)
                    tac_latent = tac_latent * keep
                combined_state = torch.cat([state, tac_latent], dim=-1)
        else:
            combined_state = state

        policy_batch = {
            "observation.state": combined_state,
            "action": batch["action"].to(device, non_blocking=True),
            "action_is_pad": batch["action_is_pad"].to(device, non_blocking=True),
            "task": batch["task"],
        }
        for cam in CAMERAS:
            k = f"observation.images.{cam}"
            policy_batch[k] = batch[k].to(device, non_blocking=True)

        # Tokenize task text via SmolVLA's language tokenizer
        lang_tokens, lang_masks = self._tokenize_tasks(batch["task"], device)
        policy_batch["observation.language.tokens"] = lang_tokens
        policy_batch["observation.language.attention_mask"] = lang_masks

        loss, _ = self.policy.forward(policy_batch)
        return loss

    def _tokenize_tasks(self, tasks: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        tok = self.policy.model.vlm_with_expert.processor.tokenizer
        prompts = [t if t.endswith("\n") else f"{t}\n" for t in tasks]
        enc = tok(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=self.policy.config.tokenizer_max_length,
            return_tensors="pt",
        )
        return enc["input_ids"].to(device), enc["attention_mask"].to(device).bool()


def save_trainable_checkpoint(
    path: Path,
    model: SmolVLATouch,
    optimizer: torch.optim.Optimizer,
    step: int,
    val_loss: float | None,
    stats: dict,
    args: argparse.Namespace,
) -> None:
    trainable_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if model.get_parameter(k).requires_grad}
    payload = {
        "step": step,
        "val_loss": val_loss,
        "trainable_state_dict": trainable_sd,
        "stats": stats,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("./vtla_data"))
    ap.add_argument("--pretrained-dir", type=Path, default=Path("./pretrained/smolvla_base"))
    ap.add_argument("--vlm-model-name", type=str, default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    ap.add_argument("--out-dir", type=Path, default=Path("./checkpoints/smolvla_touch_pub350"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=384)
    ap.add_argument("--chunk-size", type=int, default=50)
    ap.add_argument("--tactile-history", type=int, default=8)
    ap.add_argument("--tactile-stride", type=int, default=1)
    ap.add_argument("--tactile-fusion", type=str, default="concat", choices=("concat", "token", "expert", "deep_expert"))
    ap.add_argument("--tactile-scale-jitter", type=float, default=0.0)
    ap.add_argument("--tactile-lr-mult", type=float, default=1.0, help="LR multiplier for tactile encoder & FiLM heads")
    ap.add_argument("--contact-sample-prob", type=float, default=0.0, help="Probability of sampling contact-active frames per draw")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-tactile", action="store_true", help="Disable TactileEncoder (vision+proprio ablation)")
    ap.add_argument("--state-noise-std", type=float, default=0.0, help="Gaussian proprio noise std during training")
    ap.add_argument("--tactile-dropout", type=float, default=0.0, help="Per-sample tactile latent dropout prob during training")
    ap.add_argument("--contact-gated", action="store_true", help="Gate tactile latent to zero whenever tactile history has zero contact")
    ap.add_argument("--tasks", type=str, default="", help="Comma-separated task subset, e.g. S7 or S3 (empty = all)")
    ap.add_argument("--recompute-stats", action="store_true", help="Recompute per-subset state/action normalization stats")
    ap.add_argument("--jpeg-cache-dir", type=Path, default=None, help="Optional pre-extracted per-episode JPEG pack cache")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task_list = [normalize_task_id(t) for t in args.tasks.split(",") if t.strip()] or None
    recompute = bool(args.recompute_stats or (task_list is not None))
    edge_pad = args.tactile_fusion in ("token", "expert", "deep_expert")
    train_ds = VTLASmolVLADataset(
        args.data_root, split="train", chunk_size=args.chunk_size,
        tactile_history=args.tactile_history, tactile_stride=args.tactile_stride,
        edge_pad_tactile=edge_pad,
        epoch_samples=args.steps * args.batch_size * args.grad_accum + 1000,
        seed=args.seed,
        tasks=task_list,
        recompute_stats=recompute,
        jpeg_cache_dir=args.jpeg_cache_dir,
        contact_sample_prob=args.contact_sample_prob,
        image_size=args.image_size,
    )
    if has_split_episodes(args.data_root, "val", task_list):
        val_ds: VTLASmolVLADataset | None = VTLASmolVLADataset(
            args.data_root, split="val", chunk_size=args.chunk_size,
            tactile_history=args.tactile_history, tactile_stride=args.tactile_stride,
            edge_pad_tactile=edge_pad, seed=args.seed,
            tasks=task_list,
            stats_override=train_ds.stats,
            jpeg_cache_dir=args.jpeg_cache_dir,
            image_size=args.image_size,
        )
    else:
        val_ds = None
        print("[SmolVLATouch] WARNING: No 'val' split episodes found; skipping held-out validation.", flush=True)
    val_eps_cnt = len(val_ds.episodes) if val_ds is not None else 0
    print(
        f"[Dataset] tasks={train_ds.task_ids} train_eps={len(train_ds.episodes)} val_eps={val_eps_cnt} recompute_stats={recompute}",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True,
        drop_last=len(train_ds) >= args.batch_size,
        persistent_workers=(args.workers > 0),
    )
    val_loader = (
        DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=min(2, args.workers), pin_memory=True,
        )
        if val_ds is not None
        else None
    )

    model = SmolVLATouch(
        pretrained_dir=args.pretrained_dir,
        vlm_model_name=args.vlm_model_name,
        state_dim_raw=train_ds.state_dim,
        action_dim=train_ds.action_dim,
        image_size=args.image_size,
        chunk_size=args.chunk_size,
        tactile_history=args.tactile_history,
        use_tactile=not args.no_tactile,
        tactile_fusion=args.tactile_fusion,
        state_noise_std=args.state_noise_std,
        tactile_dropout=args.tactile_dropout,
        contact_gated=args.contact_gated,
        tactile_scale_jitter=args.tactile_scale_jitter,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    if args.tactile_lr_mult != 1.0:
        tac_params, base_params = [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if (
                pname.startswith("tactile_encoder.")
                or ".tac_proj." in pname
                or ".tac_shift." in pname
                or ".tac_scale." in pname
            ):
                tac_params.append(p)
            else:
                base_params.append(p)
        n_tac = sum(p.numel() for p in tac_params)
        print(
            f"[Model] trainable={n_train/1e6:.2f}M (base={(n_train-n_tac)/1e6:.2f}M @ lr={args.lr:.1e}, "
            f"tactile={n_tac/1e6:.2f}M @ lr={args.lr*args.tactile_lr_mult:.1e}) / total={n_total/1e6:.2f}M on {device}",
            flush=True,
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": base_params, "lr": args.lr},
                {"params": tac_params, "lr": args.lr * args.tactile_lr_mult},
            ],
            betas=(0.9, 0.95),
            weight_decay=1e-4,
        )
    else:
        print(f"[Model] trainable={n_train/1e6:.2f}M / total={n_total/1e6:.2f}M on {device}", flush=True)
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return max(1e-2, (step + 1) / max(1, args.warmup_steps))
        prog = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        return (args.min_lr / args.lr) + (1.0 - args.min_lr / args.lr) * cos

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val = float("inf")
    saved_ckpts: list[Path] = []
    train_iter = iter(train_loader)
    t_start = time.time()
    running_loss = 0.0

    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(batch, device) / args.grad_accum
            loss.backward()
            step_loss += float(loss.detach().cpu())

        nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()
        running_loss += step_loss

        if step % args.log_every == 0 or step == 1:
            avg = running_loss / (args.log_every if step > 1 else 1)
            running_loss = 0.0
            elapsed = time.time() - t_start
            sps = step / max(elapsed, 1e-3)
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"step={step:05d}/{args.steps} loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                f"steps/s={sps:.2f} vram={vram_gb:.1f}GB elapsed={elapsed/60:.1f}m",
                flush=True,
            )

        val_loss = None
        if step % args.val_every == 0 or step == args.steps:
            if val_loader is not None:
                model.eval()
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                torch.manual_seed(args.seed + 999)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(args.seed + 999)
                v_losses = []
                with torch.no_grad():
                    for vb in val_loader:
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            vl = model(vb, device)
                        v_losses.append(float(vl.detach().cpu()))
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, device)
                val_loss = float(np.mean(v_losses)) if v_losses else float("nan")
                print(f"[VAL] step={step:05d} val_loss={val_loss:.4f} (best={best_val:.4f})", flush=True)
                if val_loss < best_val:
                    best_val = val_loss
                    save_trainable_checkpoint(
                        args.out_dir / "best.pt", model, optimizer, step, val_loss, train_ds.stats, args
                    )
                model.train()
            else:
                print(f"[VAL] step={step:05d} skipped (no 'val' split)", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = args.out_dir / f"step_{step:05d}.pt"
            save_trainable_checkpoint(ckpt_path, model, optimizer, step, val_loss, train_ds.stats, args)
            saved_ckpts.append(ckpt_path)
            # Keep only latest 2 rolling checkpoints + best.pt to stay disk-safe
            while len(saved_ckpts) > 2:
                old = saved_ckpts.pop(0)
                old.unlink(missing_ok=True)
            print(f"[CKPT] saved {ckpt_path.name}", flush=True)

    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
