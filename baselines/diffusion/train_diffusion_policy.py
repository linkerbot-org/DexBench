#!/usr/bin/env python3
"""Multi-task Diffusion Policy (DiffPol-Touch & DiffPol-Vision) trainer on VTLA-Bench S1-S7 (350 eps).

Architecture:
  - LeRobot DiffusionPolicy (1D Conditional U-Net + DDIM scheduler, down_dims=(256, 512, 1024))
  - 3x ResNet-18 ImageNet-1k visual encoders (192x192 -> 176x176 crop) + SpatialSoftmax (32 kp/cam)
  - Proprioception (46-DoF L20 or 26-DoF O6, z-score) + 7-task one-hot (S1-S7)
  - DiffPol-Touch: zero-anchored TactileTokenEncoder (H=4, stride=10, 32-dim) via observation.environment_state FiLM conditioning
  - DiffPol-Vision: identical architecture without tactile encoder (--no-tactile)
  - EMA weights (decay=0.995) + validation denoised L1 checkpointing -> best.pt
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import av
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

CAMERAS = ("head", "wrist_left", "wrist_right")
TASK_ORDER = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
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
TASK_DIM = 7
TACTILE_NORM_SCALE = 32.0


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


def compute_episode_cache_digest(ep_records: list[tuple[str, int]], image_size: int = 0) -> str:
    """Compute deterministic 12-hex SHA-256 digest over ordered (rel_dir, n_frames) pairs and image_size."""
    payload = json.dumps(
        {
            "image_size": int(image_size),
            "episodes": [[str(rel_dir), int(n_frames)] for rel_dir, n_frames in ep_records],
        },
        separators=(",", ":"),
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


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


def _decode_one_episode(task_args: tuple[str, int, int]) -> tuple[int, int, np.ndarray]:
    ep_dir_s, T, image_size = task_args
    ep_dir = Path(ep_dir_s)
    out = np.empty((T, len(CAMERAS), image_size, image_size, 3), dtype=np.uint8)
    for ci, cam in enumerate(CAMERAS):
        frames = []
        with av.open(str(ep_dir / f"{cam}.mp4")) as container:
            for frame in container.decode(video=0):
                arr = frame.to_ndarray(format="rgb24")
                if arr.shape[0] != image_size or arr.shape[1] != image_size:
                    arr = np.asarray(Image.fromarray(arr).resize((image_size, image_size), Image.BILINEAR), dtype=np.uint8)
                frames.append(arr)
        n_copy = min(T, len(frames))
        for ti in range(n_copy):
            out[ti, ci] = frames[ti]
        if n_copy < T:
            for ti in range(n_copy, T):
                out[ti, ci] = frames[n_copy - 1]
    return T, image_size, out


class TactileTokenEncoder(nn.Module):
    """Zero-anchored spatial-temporal tactile encoder identical to ACT-Touch v4-token."""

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

    def forward(self, tactile: torch.Tensor) -> torch.Tensor:
        z = self._encode_raw(tactile)
        z0 = self._encode_raw(torch.zeros_like(tactile[:1]))
        return torch.tanh(z - z0)


class DiffusionArenaWrapper(nn.Module):
    """Multi-task Diffusion Policy wrapper with optional zero-anchored tactile token conditioning."""

    def __init__(
        self,
        *,
        state_dim_raw: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        use_tactile: bool = True,
        image_size: int = 192,
        crop_size: int = 176,
        horizon: int = 48,
        n_action_steps: int = 10,
        tactile_history: int = 4,
        pretrained: bool = True,
        num_inference_steps: int = 16,
    ) -> None:
        super().__init__()
        self.state_dim_raw = int(state_dim_raw)
        self.action_dim = int(action_dim)
        self.use_tactile = bool(use_tactile)
        self.image_size = int(image_size)
        self.horizon = int(horizon)
        self.tactile_history = int(tactile_history)

        state_dim = self.state_dim_raw + TASK_DIM
        input_features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
            **{
                f"observation.images.{cam}": PolicyFeature(
                    type=FeatureType.VISUAL, shape=(3, image_size, image_size)
                )
                for cam in CAMERAS
            },
        }
        norm_keys = ["VISUAL", "STATE", "ACTION"]
        if self.use_tactile:
            input_features["observation.environment_state"] = PolicyFeature(
                type=FeatureType.ENV, shape=(TACTILE_LATENT,)
            )
            norm_keys.append("ENV")

        cfg = DiffusionConfig(
            n_obs_steps=1,
            horizon=horizon,
            n_action_steps=n_action_steps,
            vision_backbone="resnet18",
            pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if pretrained else None,
            use_group_norm=False,
            crop_shape=(crop_size, crop_size),
            crop_is_random=True,
            spatial_softmax_num_keypoints=32,
            use_separate_rgb_encoder_per_camera=False,
            down_dims=(256, 512, 1024),
            kernel_size=5,
            n_groups=8,
            diffusion_step_embed_dim=128,
            use_film_scale_modulation=True,
            noise_scheduler_type="DDIM",
            num_train_timesteps=100,
            beta_schedule="squaredcos_cap_v2",
            prediction_type="epsilon",
            clip_sample=True,
            clip_sample_range=1.0,
            num_inference_steps=num_inference_steps,
            do_mask_loss_for_padding=True,
            input_features=input_features,
            output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,))},
            normalization_mapping={k: NormalizationMode.IDENTITY for k in norm_keys},
        )
        self.policy = DiffusionPolicy(cfg)
        self.tactile_encoder = (
            TactileTokenEncoder(history=tactile_history, latent_dim=TACTILE_LATENT)
            if self.use_tactile
            else None
        )


class MemmapDiffusionDataset(Dataset):
    def __init__(
        self,
        episodes: list[dict],
        stats: dict,
        memmap_path: Path,
        total_frames: int,
        image_size: int = 192,
        *,
        horizon: int = 48,
        tactile_history: int = 4,
        tactile_stride: int = 10,
        state_noise_std: float = 0.015,
        tactile_scale_jitter: float = 0.15,
        is_train: bool = True,
    ) -> None:
        self.episodes = episodes
        self.memmap_path = str(memmap_path)
        self.total_frames = int(total_frames)
        self.image_size = int(image_size)
        self._mm: np.memmap | None = None
        self.state_mean = np.asarray(stats["state_mean"], dtype=np.float32)
        self.state_std = np.maximum(np.asarray(stats["state_std"], dtype=np.float32), 1e-6)
        self.action_min = np.asarray(stats["action_min"], dtype=np.float32)
        self.action_span = np.maximum(np.asarray(stats["action_span"], dtype=np.float32), 1e-6)
        self.state_dim = int(len(self.state_mean))
        self.action_dim = int(len(self.action_min))
        self.horizon = horizon
        self.H = tactile_history
        self.stride = tactile_stride
        self.state_noise_std = state_noise_std if is_train else 0.0
        self.tactile_scale_jitter = tactile_scale_jitter if is_train else 0.0

        self.index: list[tuple[int, int]] = []
        for ei, ep in enumerate(self.episodes):
            T = len(ep["state"])
            for t in range(T):
                self.index.append((ei, t))

    def _get_mm(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(
                self.memmap_path,
                dtype=np.uint8,
                mode="r",
                shape=(self.total_frames, len(CAMERAS), self.image_size, self.image_size, 3),
            )
        return self._mm

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ei, t = self.index[idx]
        ep = self.episodes[ei]
        T = len(ep["state"])

        raw_s = ep["state"][t]
        norm_s = (raw_s - self.state_mean) / self.state_std
        if self.state_noise_std > 0.0:
            norm_s = norm_s + np.random.normal(0.0, self.state_noise_std, size=norm_s.shape).astype(np.float32)
        state_vec = np.concatenate([norm_s, ep["task_oh"]], axis=0)

        # Action horizon (horizon, action_dim) normalized to [-1, 1] via min-max
        end = min(T, t + self.horizon)
        act_slice = ep["action"][t:end]
        pad_len = self.horizon - len(act_slice)
        if pad_len > 0:
            act_chunk = np.concatenate([act_slice, np.repeat(act_slice[-1:], pad_len, axis=0)], axis=0)
            is_pad = np.zeros((self.horizon,), dtype=bool)
            is_pad[len(act_slice) :] = True
        else:
            act_chunk = act_slice
            is_pad = np.zeros((self.horizon,), dtype=bool)
        norm_act = 2.0 * (act_chunk - self.action_min[None, :]) / self.action_span[None, :] - 1.0
        norm_act = np.clip(norm_act, -1.0, 1.0).astype(np.float32)

        tac_win = np.empty((self.H, 2, 5, 12, 6), dtype=np.float32)
        for hi in range(self.H):
            ti = max(0, t - (self.H - 1 - hi) * self.stride)
            tac_win[hi] = ep["tactile"][ti].astype(np.float32) / TACTILE_NORM_SCALE
        if self.tactile_scale_jitter > 0.0:
            scale = float(np.random.uniform(1.0 - self.tactile_scale_jitter, 1.0 + self.tactile_scale_jitter))
            tac_win = tac_win * scale

        item = {
            "observation.state": torch.from_numpy(state_vec).unsqueeze(0),
            "tactile": torch.from_numpy(tac_win),
            "action": torch.from_numpy(norm_act),
            "action_is_pad": torch.from_numpy(is_pad),
        }
        mm = self._get_mm()
        gidx = ep["frame_offset"] + t
        for ci, cam in enumerate(CAMERAS):
            img = np.array(mm[gidx, ci], copy=True)
            item[f"observation.images.{cam}"] = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        return item


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path("./vtla_data"))
    p.add_argument("--out-dir", type=Path, default=Path("./checkpoints/diffpol_touch_pub350"))
    p.add_argument("--cache-dir", type=Path, default=None, help="Directory for decoded RGB frame memmap cache")
    p.add_argument("--no-tactile", action="store_true")
    p.add_argument("--image-size", type=int, default=192)
    p.add_argument("--crop-size", type=int, default=176)
    p.add_argument("--horizon", type=int, default=48)
    p.add_argument("--steps", type=int, default=25000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--val-every", type=int, default=2500)
    p.add_argument("--tasks", type=str, default="", help="Comma-separated task subset, e.g. S7 or s7_vbd_blind_ball_grasp (empty = all)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    use_tactile = not args.no_tactile
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    data_root = resolve_dataset_root(args.data_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir if args.cache_dir is not None else (data_root / ".frame_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    idx_doc = json.loads((data_root / "index.json").read_text(encoding="utf-8"))
    allowed_tasks = {normalize_task_id(t) for t in args.tasks.split(",") if t.strip()} or None
    ep_entries = [
        {**e, "task_code": normalize_task_id(e["task_id"])}
        for e in idx_doc["episodes"]
        if allowed_tasks is None or normalize_task_id(e["task_id"]) in allowed_tasks
    ]
    if not ep_entries:
        raise ValueError(f"No episodes found for tasks={args.tasks!r} in {data_root}")

    ep_meta = []
    total_frames = 0
    for e in ep_entries:
        d = data_root / e["rel_dir"]
        z = np.load(d / "traj.npz")
        T = int(len(z["state"]))
        ep_meta.append((e, d, z, T, total_frames))
        total_frames += T

    cache_digest = compute_episode_cache_digest(
        [(e["rel_dir"], T) for (e, _d, _z, T, _off) in ep_meta],
        args.image_size,
    )
    mm_stem = f"decoded_{len(ep_meta)}eps_{args.image_size}_{cache_digest}"
    mm_path = cache_dir / f"{mm_stem}.bin"
    mm_meta_path = cache_dir / f"{mm_stem}.meta.json"
    need_decode = True
    if mm_path.is_file() and mm_meta_path.is_file():
        saved = json.loads(mm_meta_path.read_text(encoding="utf-8"))
        if (
            saved.get("total_frames") == total_frames
            and saved.get("image_size") == args.image_size
            and saved.get("episodes_digest") == cache_digest
        ):
            need_decode = False

    t0 = time.perf_counter()
    if need_decode:
        print(
            f"[TrainDiffPol] Parallel decoding {len(ep_meta)} eps "
            f"({total_frames} frames @ {args.image_size}x{args.image_size}) -> {mm_path}...",
            flush=True,
        )
        mm_w = np.memmap(
            str(mm_path),
            dtype=np.uint8,
            mode="w+",
            shape=(total_frames, len(CAMERAS), args.image_size, args.image_size, 3),
        )
        jobs = [(str(d), T, args.image_size) for (_e, d, _z, T, _off) in ep_meta]
        with ProcessPoolExecutor(max_workers=12) as pool:
            for idx_ep, (_T, _sz, arr) in enumerate(pool.map(_decode_one_episode, jobs)):
                off = ep_meta[idx_ep][4]
                T_ep = ep_meta[idx_ep][3]
                mm_w[off : off + T_ep] = arr
                if (idx_ep + 1) % 50 == 0 or idx_ep + 1 == len(ep_meta):
                    print(f"  decoded {idx_ep+1}/{len(ep_meta)} eps ({time.perf_counter()-t0:.1f}s)", flush=True)
        mm_w.flush()
        del mm_w
        mm_meta_path.write_text(
            json.dumps(
                {
                    "total_frames": total_frames,
                    "image_size": args.image_size,
                    "episodes_digest": cache_digest,
                }
            ),
            encoding="utf-8",
        )

    train_eps, val_eps = [], []
    for e, _d, z, T, off in ep_meta:
        oh = np.zeros((TASK_DIM,), dtype=np.float32)
        oh[TASK_ORDER.index(e["task_code"])] = 1.0
        rec = {
            "episode_id": e["episode_id"],
            "state": z["state"][:T].astype(np.float32),
            "action": z["action"][:T].astype(np.float32),
            "tactile": canonicalize_episode_tactile(z["tactile"][:T]),
            "task_oh": oh,
            "frame_offset": off,
        }
        if e.get("split") == "val":
            val_eps.append(rec)
        else:
            train_eps.append(rec)
    if not train_eps:
        raise ValueError(f"No 'train' split episodes found in {data_root}")

    all_s = np.concatenate([e["state"] for e in train_eps], axis=0)
    all_a = np.concatenate([e["action"] for e in train_eps], axis=0)
    act_min = all_a.min(axis=0).astype(np.float32)
    act_max = all_a.max(axis=0).astype(np.float32)
    act_span = np.maximum(act_max - act_min, 0.05).astype(np.float32)
    act_mid = 0.5 * (act_min + act_max)
    act_min_adj = (act_mid - 0.5 * act_span).astype(np.float32)
    stats = {
        "state_mean": all_s.mean(axis=0).astype(np.float32),
        "state_std": np.maximum(all_s.std(axis=0), 1e-2).astype(np.float32),
        "action_min": act_min_adj,
        "action_span": act_span,
    }
    print(
        f"[TrainDiffPol] Ready ({'Touch' if use_tactile else 'Vision'}): "
        f"{len(train_eps)} train + {len(val_eps)} val eps ({total_frames} frames, dof={all_a.shape[-1]})",
        flush=True,
    )

    train_ds = MemmapDiffusionDataset(train_eps, stats, mm_path, total_frames, args.image_size, horizon=args.horizon, is_train=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=max(0, args.workers),
        pin_memory=True,
        drop_last=len(train_ds) >= args.batch_size,
        persistent_workers=args.workers > 0,
    )
    if val_eps:
        val_ds = MemmapDiffusionDataset(val_eps, stats, mm_path, total_frames, args.image_size, horizon=args.horizon, is_train=False)
        val_indices = np.linspace(0, len(val_ds) - 1, min(len(val_ds), 1024), dtype=int).tolist()
        val_sub = torch.utils.data.Subset(val_ds, val_indices)
        val_workers = min(2, max(0, args.workers))
        val_loader: DataLoader | None = DataLoader(
            val_sub,
            batch_size=32,
            shuffle=False,
            num_workers=val_workers,
            pin_memory=True,
            persistent_workers=val_workers > 0,
        )
    else:
        val_loader = None
        print("[TrainDiffPol] WARNING: No 'val' split episodes found; skipping held-out validation.", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = DiffusionArenaWrapper(
        state_dim_raw=train_ds.state_dim,
        action_dim=train_ds.action_dim,
        use_tactile=use_tactile,
        image_size=args.image_size,
        crop_size=args.crop_size,
        horizon=args.horizon,
        n_action_steps=10,
        tactile_history=4,
        pretrained=True,
        num_inference_steps=16,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()

    backbone_params, other_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(param)
        else:
            other_params.append(param)
    optim = torch.optim.AdamW(
        [{"params": other_params, "lr": args.lr}, {"params": backbone_params, "lr": args.lr_backbone}],
        betas=(0.95, 0.999),
        weight_decay=1e-6,
    )

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        min_ratio = args.min_lr / args.lr
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    ckpt_args = {
        "no_tactile": not use_tactile,
        "tactile_fusion": "token" if use_tactile else "none",
        "image_size": args.image_size,
        "crop_size": args.crop_size,
        "horizon": args.horizon,
        "n_action_steps": 10,
        "tactile_history": 4,
        "tactile_stride": 10,
        "num_inference_steps": 16,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "lr_backbone": args.lr_backbone,
        "ema_decay": args.ema_decay,
        "seed": args.seed,
    }

    best_val = float("inf")
    step = 0
    t_start = time.perf_counter()
    it = iter(train_loader)
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)

        model.train()
        tac = batch.pop("tactile").to(device, non_blocking=True)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if use_tactile and model.tactile_encoder is not None:
                batch["observation.environment_state"] = model.tactile_encoder(tac).unsqueeze(1)
            loss, _ = model.policy(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optim.step()
        sched.step()
        step += 1
        eff_decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, eff_decay)

        if step % 1000 == 0 or step == 1:
            dt = time.perf_counter() - t_start
            print(f"[step {step:5d}/{args.steps}] eps_mse={loss.item():.5f} rate={step/dt:.1f} it/s", flush=True)

        if step % args.val_every == 0 or step == args.steps:
            if val_loader is not None:
                ema_model.eval()
                val_eps_mses = []
                val_act_l1s = []
                with torch.no_grad():
                    for bi, vb in enumerate(val_loader):
                        vtac = vb.pop("tactile").to(device, non_blocking=True)
                        vb = {k: v.to(device, non_blocking=True) for k, v in vb.items()}
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            if use_tactile and ema_model.tactile_encoder is not None:
                                vb["observation.environment_state"] = ema_model.tactile_encoder(vtac).unsqueeze(1)
                            vloss, _ = ema_model.policy(vb)
                        val_eps_mses.append(float(vloss.item()))
                        if bi < 4:
                            vb_inf = dict(vb)
                            vb_inf["observation.images"] = torch.stack(
                                [vb[f"observation.images.{c}"] for c in CAMERAS], dim=-4
                            )
                            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                                gc = ema_model.policy.diffusion._prepare_global_conditioning(vb_inf)
                                pred = ema_model.policy.diffusion.conditional_sample(gc.shape[0], global_cond=gc)
                            valid_mask = (~vb["action_is_pad"]).unsqueeze(-1).expand_as(pred).float()
                            l1 = ((pred.float() - vb["action"].float()).abs() * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
                            val_act_l1s.append(float(l1.item()))
                v_mse = float(np.mean(val_eps_mses))
                v_l1 = float(np.mean(val_act_l1s))
                print(f"  [VAL step {step:5d}] val_eps_mse={v_mse:.5f} val_ddim_l1={v_l1:.5f} (best={best_val:.5f})", flush=True)
                if v_l1 < best_val:
                    best_val = v_l1
                    tmp_ckpt = args.out_dir / "best.pt.tmp"
                    torch.save(
                        {
                            "step": step,
                            "val_loss": v_l1,
                            "val_eps_mse": v_mse,
                            "args": ckpt_args,
                            "stats": stats,
                            "state_dict": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                        },
                        tmp_ckpt,
                    )
                    os.replace(tmp_ckpt, args.out_dir / "best.pt")
            else:
                print(f"  [VAL step {step:5d}] skipped (no 'val' split); saving last.pt", flush=True)
                tmp_last = args.out_dir / "last.pt.tmp"
                torch.save(
                    {
                        "step": step,
                        "val_loss": None,
                        "val_eps_mse": None,
                        "args": ckpt_args,
                        "stats": stats,
                        "state_dict": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                    },
                    tmp_last,
                )
                os.replace(tmp_last, args.out_dir / "last.pt")
    print(f"[TrainDiffPol] DONE in {(time.perf_counter()-t_start)/60:.1f} min! best_val_l1={best_val:.5f}", flush=True)


if __name__ == "__main__":
    main()
