#!/usr/bin/env python3
"""Train frozen BCBasePolicy from the public O6 S1 demonstrations (test_can_heavy 33-demo cluster).

Uses ONLY public observations (q_r, dq_r, right tactile 5x10x4, step_norm) — ZERO privileged state!
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from bc_base import BCBasePolicy
from features import CTRL_DT_S, MAX_EP_STEPS, RIGHT_IDX, build_bc_obs_np, tactile_features_from_grid_np


def load_s1_demos(demo_root: Path, can_cluster: str = "heavy") -> list[dict[str, np.ndarray]]:
    files = sorted(glob.glob(str(demo_root / "s1-*" / "traj.npz")))
    if not files:
        raise FileNotFoundError(f"No traj.npz found under {demo_root}")
    episodes: list[dict[str, np.ndarray]] = []
    for f in files:
        d = np.load(f)
        st = np.asarray(d["state"], dtype=np.float32)    # (T, 26)
        act = np.asarray(d["action"], dtype=np.float32)  # (T, 26)
        tac_r = np.asarray(d["tactile"][:, 1], dtype=np.uint8)  # (T, 5, 10, 4)
        is_light = float(st[min(180, len(st) - 1), 13]) < 0.0
        if can_cluster == "light" and not is_light:
            continue
        if can_cluster == "heavy" and is_light:
            continue

        T = len(st)
        q_r = st[:, RIGHT_IDX]
        u_r = act[:, RIGHT_IDX]
        dq_r = np.zeros_like(q_r)
        dq_r[1:] = (q_r[1:] - q_r[:-1]) / CTRL_DT_S

        obs_list = []
        prev_t20 = np.zeros(20, dtype=np.float32)
        for t in range(T):
            t20 = tactile_features_from_grid_np(tac_r[t])
            obs_list.append(build_bc_obs_np(q_r[t], dq_r[t], t20, prev_t20, t))
            prev_t20 = t20
        episodes.append(
            {
                "name": Path(f).parent.name,
                "obs": np.stack(obs_list, axis=0),
                "q_r": q_r,
                "u_r": u_r,
            }
        )
    return episodes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--demo-root",
        type=Path,
        default=Path("./vtla_data_o6/s1_grasp_slip_recovery"),
        help="Path to extracted public O6 S1 archive from luban-arena/vtla-bench-dataset.",
    )
    ap.add_argument("--can-cluster", choices=("heavy", "light"), default="heavy")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden-dim", type=int, default=192)
    ap.add_argument("--out", type=Path, default=Path("./checkpoints/bc_base_heavy.pt"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    episodes = load_s1_demos(args.demo_root, args.can_cluster)
    print(f"[BC] Loaded {len(episodes)} public O6 S1 demos (cluster={args.can_cluster})", flush=True)

    # Pad to max_T for ultra-fast full-episode GPU batching
    max_T = max(len(ep["obs"]) for ep in episodes)
    B = len(episodes)
    obs_dim = episodes[0]["obs"].shape[-1]
    obs_pad = np.zeros((B, max_T, obs_dim), dtype=np.float32)
    qr_pad = np.zeros((B, max_T, 13), dtype=np.float32)
    ur_pad = np.zeros((B, max_T, 13), dtype=np.float32)
    mask = np.zeros((B, max_T), dtype=np.float32)
    for i, ep in enumerate(episodes):
        T = len(ep["obs"])
        obs_pad[i, :T] = ep["obs"]
        qr_pad[i, :T] = ep["q_r"]
        ur_pad[i, :T] = ep["u_r"]
        mask[i, :T] = 1.0

    # Hold out 3 demos for validation monitoring (still fit final norm stats on train split)
    n_val = max(2, min(4, B // 8))
    tr_idx = np.arange(0, B - n_val)
    va_idx = np.arange(B - n_val, B)

    valid_tr = obs_pad[tr_idx][mask[tr_idx] > 0.5]
    obs_mean = valid_tr.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(valid_tr.std(axis=0), 1e-2).astype(np.float32)

    # Compute empirical mean demo trajectory u_nom[t] (MAX_EP_STEPS, 13) strictly from training demos
    u_nom_np = np.zeros((MAX_EP_STEPS, 13), dtype=np.float32)
    tr_full = np.zeros((len(tr_idx), MAX_EP_STEPS, 13), dtype=np.float32)
    for k, i in enumerate(tr_idx):
        ep_u = episodes[i]["u_r"]
        L = min(len(ep_u), MAX_EP_STEPS)
        tr_full[k, :L] = ep_u[:L]
        if L < MAX_EP_STEPS:
            tr_full[k, L:] = ep_u[-1]
    u_nom_np = tr_full.mean(axis=0).astype(np.float32)

    obs_t = torch.tensor(obs_pad, device=device)
    qr_t = torch.tensor(qr_pad, device=device)
    ur_t = torch.tensor(ur_pad, device=device)
    mask_t = torch.tensor(mask, device=device)

    model = BCBasePolicy(obs_dim=obs_dim, hidden_dim=args.hidden_dim, act_dim=13, nom_len=MAX_EP_STEPS).to(device)
    model.obs_mean.copy_(torch.tensor(obs_mean, device=device))
    model.obs_std.copy_(torch.tensor(obs_std, device=device))
    model.u_nom.copy_(torch.tensor(u_nom_np, device=device))

    # Weight hand joints 2.0x since grasp/preload/release precision is critical
    dof_w = torch.tensor([1.0] * 7 + [2.0] * 6, device=device).view(1, 1, 13)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    best_val = float("inf")
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        # Mild proprio + tactile noise so GRU tracks tactile events cleanly without destabilizing u_nom
        obs_in = obs_t[tr_idx].clone()
        obs_in[..., 0:13] += 0.025 * torch.randn_like(obs_in[..., 0:13])
        obs_in[..., 13:26] += 0.10 * torch.randn_like(obs_in[..., 13:26])
        obs_in[..., 26:56] += 0.05 * torch.randn_like(obs_in[..., 26:56])

        pred = model.forward_seq(obs_in, qr_t[tr_idx])
        err = (pred - ur_t[tr_idx]) ** 2 * dof_w
        loss = (err.mean(dim=-1) * mask_t[tr_idx]).sum() / mask_t[tr_idx].sum()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep % 50 == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                vpred = model.forward_seq(obs_t[va_idx], qr_t[va_idx])
                verr = (vpred - ur_t[va_idx]) ** 2 * dof_w
                vloss = float(((verr.mean(dim=-1) * mask_t[va_idx]).sum() / mask_t[va_idx].sum()).item())
                vmae_arm = float((torch.abs(vpred[..., :7] - ur_t[va_idx][..., :7]).mean(dim=-1) * mask_t[va_idx]).sum().item() / mask_t[va_idx].sum().item())
                vmae_hand = float((torch.abs(vpred[..., 7:] - ur_t[va_idx][..., 7:]).mean(dim=-1) * mask_t[va_idx]).sum().item() / mask_t[va_idx].sum().item())
            if vloss < best_val:
                best_val = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  ep={ep:4d}/{args.epochs} train_mse={loss.item():.6f} val_mse={vloss:.6f} "
                f"val_mae_arm={vmae_arm:.4f}rad val_mae_hand={vmae_hand:.4f}rad",
                flush=True,
            )

    assert best_state is not None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "obs_dim": obs_dim,
            "hidden_dim": args.hidden_dim,
            "act_dim": 13,
            "nom_len": MAX_EP_STEPS,
            "can_cluster": args.can_cluster,
            "n_demos": B,
            "best_val_mse": best_val,
        },
        args.out,
    )
    print(f"[BC] Saved {args.out} in {time.perf_counter()-t0:.1f}s (best_val_mse={best_val:.6f})", flush=True)


if __name__ == "__main__":
    main()
