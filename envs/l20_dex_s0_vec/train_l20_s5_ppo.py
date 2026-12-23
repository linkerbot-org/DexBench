#!/usr/bin/env python3
"""Asymmetric GRU Residual PPO trainer for LinkerHand L20 S5 bimanual handover (46-DoF, 28.57 Hz)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn

from _bootstrap import setup_l20_paths

setup_l20_paths()

from l20_common import S5_ACTOR_SINGLE_DIM, assert_train_seed  # noqa: E402
from l20_ppo_model import L20ResidualActorCritic  # noqa: E402
from l20_s5_vec_env import L20S5VecResidualEnv, PRIV_DIM  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Train L20 S5 Asymmetric GRU Residual PPO inside ghcr.io/luban-arena/vtla-sim:v1.4.0")
    ap.add_argument("--u-nom", type=Path, required=True)
    ap.add_argument("--vis-grid", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--rollout-steps", type=int, default=256)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup-iters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hist-len", type=int, default=2)
    ap.add_argument("--alpha-arm", type=float, default=0.035)
    ap.add_argument("--alpha-hand", type=float, default=0.16)
    ap.add_argument("--hand-roll-scale", type=float, default=0.25)
    ap.add_argument("--ema-arm", type=float, default=0.12)
    ap.add_argument("--ema-hand", type=float, default=0.25)
    ap.add_argument("--init-log-std-arm", type=float, default=-3.4)
    ap.add_argument("--init-log-std-hand", type=float, default=-3.0)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--critic-lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--randomize-every", type=int, default=60)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    seed = assert_train_seed(args.seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = L20S5VecResidualEnv(
        torch.load(args.u_nom, map_location="cpu", weights_only=True),
        torch.load(args.vis_grid, map_location="cpu", weights_only=True),
        num_envs=args.num_envs,
        hist_len=args.hist_len,
        alpha_arm=args.alpha_arm,
        alpha_hand=args.alpha_hand,
        hand_roll_scale=args.hand_roll_scale,
        ema_beta_arm=args.ema_arm,
        ema_beta_hand=args.ema_hand,
        seed=seed,
    )
    try:
        obs_a, obs_c = env.reset_envs()
        if args.smoke_only:
            t0 = time.perf_counter()
            z = torch.zeros((args.num_envs, 46), device=env.device)
            last_info = {}
            for _ in range(args.rollout_steps):
                obs_a, obs_c, rew, done, info = env.step(z)
                if info:
                    last_info = info
            dt = time.perf_counter() - t0
            print(
                f"L20_S5_SMOKE_OK steps={args.rollout_steps * args.num_envs} "
                f"sps={args.rollout_steps * args.num_envs / dt:.1f} info={last_info}",
                flush=True,
            )
            return

        actor_dim = args.hist_len * S5_ACTOR_SINGLE_DIM
        critic_dim = S5_ACTOR_SINGLE_DIM + PRIV_DIM
        model = L20ResidualActorCritic(
            actor_dim=actor_dim,
            critic_dim=critic_dim,
            act_dim=46,
            arm_dim=14,
            hidden_dim=320,
            init_log_std_arm=args.init_log_std_arm,
            init_log_std_hand=args.init_log_std_hand,
            use_gru=True,
            gru_hidden=256,
        ).to(env.device)
        actor_params = [p for n, p in model.named_parameters() if not n.startswith("critic")]
        critic_params = [p for n, p in model.named_parameters() if n.startswith("critic")]
        opt = torch.optim.AdamW(
            [{"params": actor_params, "lr": args.lr}, {"params": critic_params, "lr": args.critic_lr}],
            eps=1e-5,
        )

        a_mean = torch.zeros(actor_dim, device=env.device)
        a_var = torch.ones(actor_dim, device=env.device)
        c_mean = torch.zeros(critic_dim, device=env.device)
        c_var = torch.ones(critic_dim, device=env.device)
        obs_n = 1.0
        if args.resume is not None and args.resume.exists():
            ck = torch.load(args.resume, map_location=env.device, weights_only=True)
            model.load_state_dict(ck["state_dict"])
            if "actor_obs_mean" in ck and len(ck["actor_obs_mean"]) == actor_dim:
                a_mean = torch.tensor(ck["actor_obs_mean"], device=env.device, dtype=torch.float32)
                a_var = torch.tensor(ck["actor_obs_std"], device=env.device, dtype=torch.float32).pow(2)
                obs_n = 1e5
            print(f"[L20-S5] Resumed weights from {args.resume} (iter={ck.get('iteration')})", flush=True)

        def _norm(x: torch.Tensor, m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return torch.clamp((x - m) / (torch.sqrt(v) + 1e-5), -5.0, 5.0)

        def _upd(xa: torch.Tensor, xc: torch.Tensor) -> None:
            nonlocal obs_n, a_mean, a_var, c_mean, c_var
            if not (torch.isfinite(xa).all() and torch.isfinite(xc).all()):
                return
            n = float(xa.shape[0])
            tot = obs_n + n
            da, dc = xa.mean(0) - a_mean, xc.mean(0) - c_mean
            a_mean = a_mean + da * (n / tot)
            c_mean = c_mean + dc * (n / tot)
            a_var = (a_var * obs_n + xa.var(0, unbiased=False) * n + da.pow(2) * obs_n * n / tot) / tot
            c_var = (c_var * obs_n + xc.var(0, unbiased=False) * n + dc.pow(2) * obs_n * n / tot) / tot
            obs_n = tot

        alpha_list = env.alpha_vec[0].cpu().tolist()
        ema_list = env.ema_beta_vec[0].cpu().tolist()
        actor_h = model.init_actor_hidden(args.num_envs, env.device)
        T, N = args.rollout_steps, args.num_envs
        best_score = -1e9
        log_path = args.out_dir / "train_log.jsonl"
        t_start = time.perf_counter()

        for it in range(1, args.iters + 1):
            if args.randomize_every > 0 and it > 1 and it % args.randomize_every == 0:
                env.randomize_item_physics()
                obs_a, obs_c = env.reset_envs()
                actor_h.zero_()
            buf_a = torch.zeros((T, N, actor_dim), device=env.device)
            buf_c = torch.zeros((T, N, critic_dim), device=env.device)
            buf_act = torch.zeros((T, N, 46), device=env.device)
            buf_lp = torch.zeros((T, N), device=env.device)
            buf_val = torch.zeros((T, N), device=env.device)
            buf_rew = torch.zeros((T, N), device=env.device)
            buf_done = torch.zeros((T, N), device=env.device)
            init_ah, ep_metrics = actor_h.clone(), []
            for t in range(T):
                obs_a = torch.nan_to_num(obs_a, nan=0.0, posinf=5.0, neginf=-5.0)
                obs_c = torch.nan_to_num(obs_c, nan=0.0, posinf=5.0, neginf=-5.0)
                _upd(obs_a, obs_c)
                na, nc = _norm(obs_a, a_mean, a_var), _norm(obs_c, c_mean, c_var)
                with torch.no_grad():
                    act, lp, val, _m, actor_h = model.act_step(na, nc, actor_h)
                if not (torch.isfinite(act).all() and torch.isfinite(actor_h).all()):
                    actor_h = torch.nan_to_num(actor_h, nan=0.0)
                    act = torch.nan_to_num(act, nan=0.0)
                buf_a[t], buf_c[t], buf_act[t], buf_lp[t], buf_val[t] = na, nc, act, lp, val
                obs_a, obs_c, rew, done, info = env.step(act)
                buf_rew[t], buf_done[t] = rew, done.float()
                if done.any():
                    actor_h[:, done] = 0.0
                if info:
                    ep_metrics.append(info)
            with torch.no_grad():
                last_v = model.value(_norm(obs_c, c_mean, c_var))
            adv = torch.zeros((T, N), device=env.device)
            gae = torch.zeros(N, device=env.device)
            for t in reversed(range(T)):
                mask = 1.0 - buf_done[t]
                gae = (buf_rew[t] + args.gamma * (last_v if t == T - 1 else buf_val[t + 1]) * mask - buf_val[t]) + args.gamma * args.gae_lambda * mask * gae
                adv[t] = gae
            ret_t = adv + buf_val
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-6)
            for _ in range(4):
                lp_new, ent, v_new, _m = model.evaluate_sequences(buf_a, buf_c, buf_act, init_ah, buf_done)
                ratio = torch.exp(torch.clamp(lp_new - buf_lp, -10.0, 10.0))
                pg = -torch.min(ratio * adv_n, torch.clamp(ratio, 0.8, 1.2) * adv_n).mean()
                vf = 0.5 * (v_new - ret_t).pow(2).mean()
                loss = (0.0 if it <= args.warmup_iters else pg) + 0.5 * vf - 0.001 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                if torch.isfinite(loss):
                    opt.step()
            agg = (
                {
                    k: round(float(np.mean([m[k] for m in ep_metrics])), 4)
                    for k in (
                        "ret", "pass_rate", "donor", "overlap", "recv", "place",
                        "viol_gap", "viol_sup", "viol_pen", "viol_force", "max_pen_mm", "max_tug_n",
                    )
                    if k in ep_metrics[0]
                }
                if ep_metrics
                else {}
            )
            row = {
                "iter": it,
                "env_steps": it * T * N,
                "wall_s": round(time.perf_counter() - t_start, 1),
                "sps": round(it * T * N / max(time.perf_counter() - t_start, 1e-3), 1),
                "vf_loss": round(float(vf.item()), 4),
                "step_rew": round(float(buf_rew.mean().item()), 4),
                **agg,
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            if it <= 15 or it % 5 == 0 or it == args.iters:
                print(f"[L20-S5 it={it:3d}/{args.iters}] {row}", flush=True)
            ckpt = {
                "embodiment": "ar508_l20_bimanual.v1",
                "act_dim": 46,
                "arm_dim": 14,
                "actor_dim": actor_dim,
                "critic_dim": critic_dim,
                "hidden_dim": 320,
                "hist_len": args.hist_len,
                "use_gru": True,
                "gru_hidden": 256,
                "alpha_vec": alpha_list,
                "ema_beta_vec": ema_list,
                "actor_obs_mean": a_mean.detach().cpu().tolist(),
                "actor_obs_std": torch.sqrt(torch.clamp(a_var, min=1e-6)).detach().cpu().tolist(),
                "iteration": it,
                "metrics": row,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }
            torch.save(ckpt, args.out_dir / "s5_l20_latest.pt")
            if it % 50 == 0 or it == args.iters:
                torch.save(ckpt, args.out_dir / f"s5_l20_it{it:03d}.pt")
            sc = agg.get("pass_rate", -1.0) * 100.0 + agg.get("ret", -100.0) * 0.1
            if (ep_metrics and sc > best_score) or (it == args.iters and not (args.out_dir / "s5_l20_best.pt").is_file()):
                best_score = max(best_score, sc)
                torch.save(ckpt, args.out_dir / "s5_l20_best.pt")
        print(f"L20_S5_TRAIN_DONE best_score={best_score:.2f} out={args.out_dir}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
