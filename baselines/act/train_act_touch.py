#!/usr/bin/env python3
"""Train ACT-Touch (Action Chunking with Transformers + L20 Tactile Encoder + Task Conditioning)
on VTLA-Bench S1-S7 (350 episodes, 3 RGB cameras + 46-DoF proprio + 720-taxel bilateral tactile).

State token fed to ACT:
  - 46-DoF normalized proprioception
  - 32-dim TactileEncoder latent (H=8 frames, bilateral 5x12x6 uint8 / 32.0) [when use_tactile=True]
  - 7-dim task one-hot vector (S1..S7) derived from task_id / prompt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

CAMERAS = ("head", "wrist_left", "wrist_right")
TASK_ORDER = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
TASK_TO_IDX = {t: i for i, t in enumerate(TASK_ORDER)}
STATE_DIM = 46
ACTION_DIM = 46
TACTILE_LATENT = 32
TASK_DIM = len(TASK_ORDER)  # 7
TACTILE_NORM_SCALE = 32.0


def decode_frame_rgb(video_path: Path, frame_idx: int) -> np.ndarray:
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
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


class VTLAACTDataset(Dataset):
    """Task-balanced random-window dataset over preprocessed 384x384 VTLA-Bench episodes."""

    def __init__(
        self,
        data_root: Path,
        split: str = "train",
        chunk_size: int = 50,
        tactile_history: int = 8,
        epoch_samples: int = 32000,
        seed: int = 42,
    ) -> None:
        self.data_root = data_root
        self.split = split
        self.chunk_size = chunk_size
        self.tactile_history = tactile_history
        self.epoch_samples = epoch_samples

        idx_doc = json.loads((data_root / "index.json").read_text())
        self.stats = idx_doc["stats"]
        self.state_mean = np.asarray(self.stats["state_mean"], dtype=np.float32)
        self.state_std = np.asarray(self.stats["state_std"], dtype=np.float32)
        self.action_mean = np.asarray(self.stats["action_mean"], dtype=np.float32)
        self.action_std = np.asarray(self.stats["action_std"], dtype=np.float32)

        self.episodes = [e for e in idx_doc["episodes"] if e["split"] == split]
        if not self.episodes:
            raise ValueError(f"No episodes found for split={split} in {data_root}")

        self.by_task: dict[str, list[dict]] = {}
        for ep in self.episodes:
            self.by_task.setdefault(ep["task_id"], []).append(ep)
        self.task_ids = sorted(self.by_task.keys())

        self.traj_cache: dict[str, dict[str, np.ndarray]] = {}
        for ep in self.episodes:
            d = np.load(data_root / ep["rel_dir"] / "traj.npz")
            self.traj_cache[ep["rel_dir"]] = {
                "state": d["state"].astype(np.float32),
                "action": d["action"].astype(np.float32),
                "tactile": d["tactile"].astype(np.uint8),
            }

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
            tid = self.task_ids[index % len(self.task_ids)]
            ep = random.choice(self.by_task[tid])
            t = random.randint(0, max(0, ep["n_frames"] - 2))
        else:
            ep, t = self.val_pairs[index]

        ep_dir = self.data_root / ep["rel_dir"]
        traj = self.traj_cache[ep["rel_dir"]]
        nf = traj["state"].shape[0]
        t = min(t, nf - 1)

        state = (traj["state"][t] - self.state_mean) / self.state_std  # (46,)

        task_oh = np.zeros((TASK_DIM,), dtype=np.float32)
        task_oh[TASK_TO_IDX[ep["task_id"]]] = 1.0

        H = self.tactile_history
        tac_win = np.zeros((H, 2, 5, 12, 6), dtype=np.float32)
        tac_valid = np.zeros((H,), dtype=np.float32)
        for h in range(H):
            src_t = t - (H - 1 - h)
            if src_t >= 0:
                tac_win[h] = traj["tactile"][src_t].astype(np.float32) / TACTILE_NORM_SCALE
                tac_valid[h] = 1.0

        C = self.chunk_size
        act_chunk = np.zeros((C, ACTION_DIM), dtype=np.float32)
        act_is_pad = np.zeros((C,), dtype=np.bool_)
        for c in range(C):
            src_t = t + c
            if src_t < nf:
                act_chunk[c] = (traj["action"][src_t] - self.action_mean) / self.action_std
            else:
                act_chunk[c] = (traj["action"][nf - 1] - self.action_mean) / self.action_std
                act_is_pad[c] = True

        sample = {
            "state": torch.from_numpy(state),
            "task_onehot": torch.from_numpy(task_oh),
            "tactile": torch.from_numpy(tac_win),
            "tactile_valid": torch.from_numpy(tac_valid),
            "action": torch.from_numpy(act_chunk),
            "action_is_pad": torch.from_numpy(act_is_pad),
        }
        for cam in CAMERAS:
            rgb = decode_frame_rgb(ep_dir / f"{cam}.mp4", t)
            img = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            sample[f"observation.images.{cam}"] = img
        return sample


class TactileEncoder(nn.Module):
    """Spatial-temporal encoder for bilateral LinkerHand L20 volar tactile arrays (H, 2, 5, 12, 6)."""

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


class ACTTouch(nn.Module):
    def __init__(
        self,
        *,
        image_size: int = 384,
        chunk_size: int = 50,
        tactile_history: int = 8,
        use_tactile: bool = True,
        vision_backbone: str = "resnet18",
        dim_model: int = 512,
        kl_weight: float = 10.0,
        state_noise_std: float = 0.0,
        tactile_dropout: float = 0.0,
        contact_gated: bool = False,
    ) -> None:
        super().__init__()
        self.use_tactile = bool(use_tactile)
        self.tactile_history = int(tactile_history)
        self.chunk_size = int(chunk_size)
        self.image_size = int(image_size)
        self.state_noise_std = float(state_noise_std)
        self.tactile_dropout = float(tactile_dropout)
        self.contact_gated = bool(contact_gated)
        state_dim = STATE_DIM + (TACTILE_LATENT if self.use_tactile else 0) + TASK_DIM

        cfg = ACTConfig(
            chunk_size=chunk_size,
            n_action_steps=10,
            vision_backbone=vision_backbone,
            pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if vision_backbone == "resnet18" else None,
            dim_model=dim_model,
            n_heads=8,
            dim_feedforward=3200,
            n_encoder_layers=4,
            n_decoder_layers=1,
            use_vae=True,
            latent_dim=32,
            n_vae_encoder_layers=4,
            dropout=0.1,
            kl_weight=kl_weight,
            input_features={
                "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
                **{
                    f"observation.images.{cam}": PolicyFeature(
                        type=FeatureType.VISUAL, shape=(3, image_size, image_size)
                    )
                    for cam in CAMERAS
                },
            },
            output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
            normalization_mapping={k: NormalizationMode.IDENTITY for k in ("VISUAL", "STATE", "ACTION")},
        )
        self.policy = ACTPolicy(cfg)
        self.tactile_encoder = (
            TactileEncoder(history=tactile_history, latent_dim=TACTILE_LATENT) if self.use_tactile else None
        )

    def _build_state(self, batch: dict, device: torch.device) -> torch.Tensor:
        state = batch["state"].to(device, non_blocking=True)
        if self.training and self.state_noise_std > 0.0:
            state = state + self.state_noise_std * torch.randn_like(state)
        task_oh = batch["task_onehot"].to(device, non_blocking=True)
        if self.use_tactile and self.tactile_encoder is not None:
            tac = batch["tactile"].to(device, non_blocking=True)
            tac_valid = batch["tactile_valid"].to(device, non_blocking=True)
            tac_latent = self.tactile_encoder(tac, tac_valid)
            if self.contact_gated:
                has_contact = (tac.abs().amax(dim=(1, 2, 3, 4, 5)) > 0).to(tac_latent.dtype).unsqueeze(-1)
                tac_latent = tac_latent * has_contact
            if self.training and self.tactile_dropout > 0.0:
                keep = (torch.rand((tac_latent.shape[0], 1), device=device) >= self.tactile_dropout).to(tac_latent.dtype)
                tac_latent = tac_latent * keep
            return torch.cat([state, tac_latent, task_oh], dim=-1)
        return torch.cat([state, task_oh], dim=-1)

    def forward_loss(self, batch: dict, device: torch.device) -> tuple[torch.Tensor, dict]:
        combined_state = self._build_state(batch, device)
        policy_batch = {
            "observation.state": combined_state,
            "action": batch["action"].to(device, non_blocking=True),
            "action_is_pad": batch["action_is_pad"].to(device, non_blocking=True),
        }
        for cam in CAMERAS:
            k = f"observation.images.{cam}"
            policy_batch[k] = batch[k].to(device, non_blocking=True)
        loss, loss_dict = self.policy.forward(policy_batch)
        return loss, loss_dict

    @torch.inference_mode()
    def eval_l1(self, batch: dict, device: torch.device) -> float:
        combined_state = self._build_state(batch, device)
        policy_batch = {"observation.state": combined_state}
        for cam in CAMERAS:
            k = f"observation.images.{cam}"
            policy_batch[k] = batch[k].to(device, non_blocking=True)
        pred = self.policy.predict_action_chunk(policy_batch)[:, :, :ACTION_DIM]
        target = batch["action"].to(device, non_blocking=True)
        not_pad = ~batch["action_is_pad"].to(device, non_blocking=True)
        l1 = (pred - target).abs().mean(dim=-1)
        return float((l1 * not_pad).sum().item() / max(1.0, float(not_pad.sum().item())))


def save_checkpoint(path: Path, model: ACTTouch, step: int, val_loss: float | None, stats: dict, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "val_loss": val_loss,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "stats": stats,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        },
        str(tmp),
    )
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("./vtla_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("./checkpoints/act_touch_v1"))
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--image-size", type=int, default=384)
    ap.add_argument("--chunk-size", type=int, default=50)
    ap.add_argument("--tactile-history", type=int, default=8)
    ap.add_argument("--kl-weight", type=float, default=10.0)
    ap.add_argument("--no-tactile", action="store_true")
    ap.add_argument("--state-noise-std", type=float, default=0.0)
    ap.add_argument("--tactile-dropout", type=float, default=0.0)
    ap.add_argument("--contact-gated", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = VTLAACTDataset(
        args.data_root, split="train", chunk_size=args.chunk_size,
        tactile_history=args.tactile_history,
        epoch_samples=args.steps * args.batch_size + args.batch_size * 4,
        seed=args.seed,
    )
    val_ds = VTLAACTDataset(
        args.data_root, split="val", chunk_size=args.chunk_size,
        tactile_history=args.tactile_history, seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=min(4, args.workers), pin_memory=True,
    )

    model = ACTTouch(
        image_size=args.image_size,
        chunk_size=args.chunk_size,
        tactile_history=args.tactile_history,
        use_tactile=not args.no_tactile,
        kl_weight=args.kl_weight,
        state_noise_std=args.state_noise_std,
        tactile_dropout=args.tactile_dropout,
        contact_gated=args.contact_gated,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[ACTTouch] Params: {n_params / 1e6:.2f}M | use_tactile={not args.no_tactile} | device={device}", flush=True)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": backbone_params, "lr": args.lr_backbone},
        ],
        weight_decay=1e-4,
    )

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = (step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        prog = min(1.0, max(0.0, prog))
        min_ratio = args.min_lr / args.lr
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val = float("inf")
    t_start = time.time()
    running_loss = 0.0
    running_l1 = 0.0
    running_n = 0

    model.train()
    train_iter = iter(train_loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, loss_dict = model.forward_loss(batch, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        scheduler.step()

        running_loss += float(loss.item())
        running_l1 += float(loss_dict.get("l1_loss", loss.item()))
        running_n += 1

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t_start
            sps = step / max(dt, 1e-6)
            eta_min = (args.steps - step) / max(sps, 1e-6) / 60.0
            print(
                f"[step {step:5d}/{args.steps}] loss={running_loss/running_n:.4f} "
                f"l1={running_l1/running_n:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                f"speed={sps:.2f} it/s ETA={eta_min:.1f}m",
                flush=True,
            )
            running_loss = 0.0
            running_l1 = 0.0
            running_n = 0

        if step % args.val_every == 0 or step == args.steps:
            model.eval()
            val_l1_sum, val_cnt = 0.0, 0
            with torch.inference_mode():
                for vb in val_loader:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        vl1 = model.eval_l1(vb, device)
                    val_l1_sum += vl1
                    val_cnt += 1
            val_loss = val_l1_sum / max(1, val_cnt)
            print(f"  [VAL step {step:5d}] val_l1={val_loss:.4f} (best={best_val:.4f})", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(args.out_dir / "best.pt", model, step, val_loss, train_ds.stats, args)
                print(f"  -> Saved new best.pt (val_loss={val_loss:.4f})", flush=True)
            model.train()

        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(args.out_dir / "last.pt", model, step, best_val if best_val < 1e9 else None, train_ds.stats, args)

    print(f"[ACTTouch] Training complete! Best val_loss={best_val:.4f} -> {args.out_dir / "best.pt"}", flush=True)


if __name__ == "__main__":
    main()
