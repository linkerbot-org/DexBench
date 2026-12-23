#!/usr/bin/env python3
"""Asymmetric GRU Residual PPO trainer for LinkerHand L20 S1 (23-DoF right arm+hand, 28.57 Hz, 5x12x6 tactile)."""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from _bootstrap import setup_l20_paths

setup_l20_paths()

from l20_common import S1_ACTOR_SINGLE_DIM, assert_train_seed  # noqa: E402
from l20_ppo_model import L20ResidualActorCritic, RunningMeanStd  # noqa: E402
from l20_s1_vec_env import L20S1VecResidualEnv, PRIV_DIM  # noqa: E402


def save_ckpt(
    path: Path,
    model: L20ResidualActorCritic,
    actor_norm: RunningMeanStd,
    critic_norm: RunningMeanStd,
    alpha_vec: list[float],
    ema_beta_vec: list[float],
    hist_len: int,
    iteration: int,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embodiment": "ar508_l20_bimanual.v1",
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "actor_dim": model.actor_dim,
            "critic_dim": model.critic_dim,
            "act_dim": model.act_dim,
            "arm_dim": model.arm_dim,
            "hidden_dim": model.hidden_dim,
            "hist_len": int(hist_len),
            "alpha_vec": [float(x) for x in alpha_vec],
            "ema_beta_vec": [float(x) for x in ema_beta_vec],
            "use_gru": bool(model.use_gru),
            "gru_hidden": int(model.gru_hidden),
            "phase_clean_prior": bool(metrics.get("_phase_clean_prior", True)),
            "vision_align": bool(metrics.get("_vision_align", True)),
            "actor_obs_mean": actor_norm.mean.detach().cpu().tolist(),
            "actor_obs_std": actor_norm.std.detach().cpu().tolist(),
            "critic_obs_mean": critic_norm.mean.detach().cpu().tolist(),
            "critic_obs_std": critic_norm.std.detach().cpu().tolist(),
            "iteration": int(iteration),
            "metrics": metrics,
        },
        path,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train L20 S1 Asymmetric GRU Residual PPO inside ghcr.io/luban-arena/vtla-sim:v1.4.0")
    ap.add_argument("--u-nom", type=Path, required=True)
    ap.add_argument("--vis-grid", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--hist-len", type=int, default=2)
    ap.add_argument("--alpha-arm", type=float, default=0.045)
    ap.add_argument("--alpha-hand", type=float, default=0.25)
    ap.add_argument("--hand-roll-scale", type=float, default=1.0)
    ap.add_argument("--ema-beta-arm", type=float, default=0.12)
    ap.add_argument("--ema-beta-hand", type=float, default=0.40)
    ap.add_argument("--init-log-std-arm", type=float, default=-3.2)
    ap.add_argument("--init-log-std-hand", type=float, default=-2.5)
    ap.add_argument("--hidden-dim", type=int, default=320)
    ap.add_argument("--gru-hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-eps", type=float, default=0.15)
    ap.add_argument("--ent-coef", type=float, default=0.0005)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--desired-kl", type=float, default=0.004)
    ap.add_argument("--resample-phys-every", type=int, default=40)
    ap.add_argument("--curr-start-span", type=float, default=0.006)
    ap.add_argument("--curr-end-span", type=float, default=0.017)
    ap.add_argument("--curr-warmup-iters", type=int, default=25)
    ap.add_argument("--curr-ramp-iters", type=int, default=65)
    ap.add_argument("--critic-warmup-iters", type=int, default=6)
    ap.add_argument("--phase-clean-prior", action="store_true")
    ap.add_argument("--no-vision-align", action="store_true")
    ap.add_argument("--vis-noise-mm", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--smoke-steps", type=int, default=705)
    args = ap.parse_args()

    seed = assert_train_seed(args.seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")

    u_doc = torch.load(args.u_nom, map_location="cpu", weights_only=True)
    g_doc = torch.load(args.vis_grid, map_location="cpu", weights_only=True)
    t_init0 = time.perf_counter()
    env = L20S1VecResidualEnv(
        u_doc,
        g_doc,
        num_envs=args.num_envs,
        hist_len=args.hist_len,
        alpha_arm=args.alpha_arm,
        alpha_hand=args.alpha_hand,
        hand_roll_scale=args.hand_roll_scale,
        ema_beta_arm=args.ema_beta_arm,
        ema_beta_hand=args.ema_beta_hand,
        phase_clean_prior=args.phase_clean_prior,
        vision_align=not args.no_vision_align,
        vis_noise_m=args.vis_noise_mm / 1000.0,
        seed=seed,
    )
    print(f"[L20-S1] Env(N={args.num_envs}, hist={args.hist_len}) ready in {time.perf_counter()-t_init0:.1f}s", flush=True)

    try:
        actor_obs, critic_obs = env.reset_all()
        if args.smoke_only:
            t0 = time.perf_counter()
            zero_act = torch.zeros((args.num_envs, 23), device=device, dtype=torch.float32)
            fin_list = []
            n_steps = int(args.smoke_steps)
            for s in range(n_steps):
                actor_obs, critic_obs, rew, dones, info = env.step(zero_act)
                if "finished" in info:
                    fin_list.append(info["finished"])
                if (s + 1) % 70 == 0 or s == 0 or (s + 1) == n_steps:
                    w = time.perf_counter() - t0
                    sps = (args.num_envs * (s + 1)) / max(w, 1e-6)
                    print(
                        f"  [SMOKE {s+1:3d}/{n_steps}] {w:5.1f}s ({sps:6.1f} sps) "
                        f"G={env.st_grasp.float().mean()*100:4.0f}% L={env.st_lift.float().mean()*100:4.0f}% "
                        f"Ld={env.st_load.float().mean()*100:4.0f}% Ar={env.st_arrest.float().mean()*100:4.0f}% "
                        f"H={env.st_lift_hold.float().mean()*100:4.0f}% T={env.st_transport.float().mean()*100:4.0f}% "
                        f"P={env.st_place.float().mean()*100:4.0f}% done={int(dones.sum())}",
                        flush=True,
                    )
            if fin_list:
                tot_n = sum(f["n"] for f in fin_list)
                agg = {k: round(sum(f[k] * f["n"] for f in fin_list) / tot_n, 3) for k in fin_list[0] if k != "n"}
                agg["n_finished"] = tot_n
                print(f"[L20-S1 SMOKE 0-RES] {json.dumps(agg)}", flush=True)
            return

        actor_dim = args.hist_len * S1_ACTOR_SINGLE_DIM
        critic_dim = actor_dim + PRIV_DIM
        h_alpha = [args.alpha_hand] * 16
        for ri in (4, 7, 10, 13):
            h_alpha[ri] = args.alpha_hand * args.hand_roll_scale
        alpha_list = [args.alpha_arm] * 7 + h_alpha
        ema_list = [args.ema_beta_arm] * 7 + [args.ema_beta_hand] * 16
        model = L20ResidualActorCritic(
            actor_dim=actor_dim,
            critic_dim=critic_dim,
            act_dim=23,
            arm_dim=7,
            hidden_dim=args.hidden_dim,
            init_log_std_arm=args.init_log_std_arm,
            init_log_std_hand=args.init_log_std_hand,
            use_gru=True,
            gru_hidden=args.gru_hidden,
        ).to(device)
        actor_norm = RunningMeanStd(actor_dim).to(device)
        critic_norm = RunningMeanStd(critic_dim).to(device)

        start_iter = 1
        if args.resume is not None and args.resume.exists():
            ck = torch.load(args.resume, map_location=device, weights_only=True)
            model.load_state_dict(ck["state_dict"])
            actor_norm.mean.copy_(torch.tensor(ck["actor_obs_mean"], device=device))
            actor_norm.var.copy_(torch.tensor(ck["actor_obs_std"], device=device).pow(2))
            actor_norm.count.fill_(1e4)
            critic_norm.mean.copy_(torch.tensor(ck["critic_obs_mean"], device=device))
            critic_norm.var.copy_(torch.tensor(ck["critic_obs_std"], device=device).pow(2))
            critic_norm.count.fill_(1e4)
            start_iter = int(ck.get("iteration", 0)) + 1
            print(f"[L20-S1] Resumed {args.resume} at iter {start_iter}", flush=True)

        lr = float(args.lr)
        assert model.actor_gru is not None
        actor_params = (
            list(model.actor_net.parameters())
            + list(model.actor_gru.parameters())
            + list(model.actor_mean.parameters())
            + [model.actor_log_std]
        )
        critic_params = list(model.critic_net.parameters()) + list(model.critic_val.parameters())
        actor_opt = torch.optim.AdamW(actor_params, lr=lr, eps=1e-5, weight_decay=1e-4)
        critic_opt = torch.optim.AdamW(critic_params, lr=float(args.critic_lr), eps=1e-5, weight_decay=1e-4)

        T, N = args.rollout_steps, args.num_envs
        actor_h = model.init_actor_hidden(N, device)
        buf_aobs = torch.zeros((T, N, actor_dim), device=device)
        buf_cobs = torch.zeros((T, N, critic_dim), device=device)
        buf_act = torch.zeros((T, N, 23), device=device)
        buf_logp = torch.zeros((T, N), device=device)
        buf_val = torch.zeros((T, N), device=device)
        buf_rew = torch.zeros((T, N), device=device)
        buf_term = torch.zeros((T, N), device=device)
        buf_done = torch.zeros((T, N), device=device)

        recent_fin: deque[dict[str, float]] = deque(maxlen=40)
        best_metric = -1e9
        args.out_dir.mkdir(parents=True, exist_ok=True)
        log_path = args.out_dir / "train_log.jsonl"
        t_train0 = time.perf_counter()

        for it in range(start_iter, args.iterations + 1):
            t_it0 = time.perf_counter()
            if it <= args.curr_warmup_iters:
                cur_span = args.curr_start_span
            elif it <= args.curr_warmup_iters + args.curr_ramp_iters:
                frac_c = float(it - args.curr_warmup_iters) / float(max(1, args.curr_ramp_iters))
                cur_span = args.curr_start_span + frac_c * (args.curr_end_span - args.curr_start_span)
            else:
                cur_span = args.curr_end_span
            env.set_can_xy_span(cur_span)

            if args.resample_phys_every > 0 and it > start_iter and (it % args.resample_phys_every == 0):
                env.randomize_mass_and_friction()
                actor_obs, critic_obs = env.reset_all()
                actor_h.zero_()

            model.eval()
            in_warmup = (start_iter == 1) and (it <= args.critic_warmup_iters)
            buf_h0 = actor_h.detach().clone()
            for t in range(T):
                actor_obs = torch.nan_to_num(actor_obs, nan=0.0, posinf=5.0, neginf=-5.0)
                critic_obs = torch.nan_to_num(critic_obs, nan=0.0, posinf=5.0, neginf=-5.0)
                actor_norm.update(actor_obs)
                critic_norm.update(critic_obs)
                a_n = actor_norm.normalize(actor_obs)
                c_n = critic_norm.normalize(critic_obs)
                if in_warmup:
                    raw_act = torch.zeros((N, 23), device=device)
                    with torch.no_grad():
                        mean0, actor_h = model._actor_mean_step(a_n, actor_h)
                        logp = model._dist_from_mean(mean0).log_prob(raw_act).sum(-1)
                        val = model.value(c_n)
                else:
                    raw_act, logp, val, _, actor_h = model.act_step(a_n, c_n, actor_h)
                buf_aobs[t], buf_cobs[t], buf_act[t], buf_logp[t], buf_val[t] = a_n, c_n, raw_act, logp, val
                actor_obs, critic_obs, rew, dones, info = env.step(raw_act)
                buf_rew[t], buf_term[t], buf_done[t] = rew, info["terminated"].float(), dones.float()
                if dones.any():
                    actor_h = actor_h * (1.0 - buf_done[t].view(1, N, 1))
                if "finished" in info:
                    recent_fin.append(info["finished"])

            with torch.no_grad():
                last_val = model.value(critic_norm.normalize(torch.nan_to_num(critic_obs)))
                adv = torch.zeros((T, N), device=device)
                last_gae = torch.zeros(N, device=device)
                for t in reversed(range(T)):
                    next_val = last_val if t == T - 1 else buf_val[t + 1]
                    delta = buf_rew[t] + args.gamma * next_val * (1.0 - buf_term[t]) - buf_val[t]
                    last_gae = delta + args.gamma * args.gae_lambda * (1.0 - buf_done[t]) * last_gae
                    adv[t] = last_gae
                ret = adv + buf_val
            adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

            model.train()
            vf_losses, kl_list = [], []
            early_stop_actor = False
            env_mb = max(1, N // args.minibatches)
            for _ in range(args.ppo_epochs):
                e_perm = torch.randperm(N, device=device)
                for start in range(0, N, env_mb):
                    eb = e_perm[start : start + env_mb]
                    new_logp, ent, new_val, mean_act = model.evaluate_sequences(
                        buf_aobs[:, eb], buf_cobs[:, eb], buf_act[:, eb], buf_h0[:, eb], buf_done[:, eb]
                    )
                    log_ratio = new_logp - buf_logp[:, eb]
                    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    kl_list.append(approx_kl)

                    vf_loss = 0.5 * (new_val - ret[:, eb]).pow(2).mean()
                    critic_opt.zero_grad()
                    vf_loss.backward()
                    nn.utils.clip_grad_norm_(critic_params, 1.0)
                    critic_opt.step()
                    vf_losses.append(float(vf_loss.item()))

                    if not in_warmup and not early_stop_actor:
                        if approx_kl > args.desired_kl * 2.5:
                            early_stop_actor = True
                            continue
                        mb_adv = adv_norm[:, eb]
                        pg_loss = torch.max(
                            -mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                        ).mean()
                        actor_loss = pg_loss - args.ent_coef * ent.mean() + 0.0002 * mean_act.pow(2).mean()
                        actor_opt.zero_grad()
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(actor_params, 0.5)
                        actor_opt.step()

            mean_kl = float(np.mean(kl_list)) if kl_list else 0.0
            if not in_warmup:
                if mean_kl > args.desired_kl * 2.0 or early_stop_actor:
                    lr = max(2.0e-5, lr / 1.35)
                elif 0.0 < mean_kl < args.desired_kl / 2.0:
                    lr = min(3.0e-4, lr * 1.2)
                for g in actor_opt.param_groups:
                    g["lr"] = lr

            agg: dict[str, float] = {}
            if recent_fin:
                tot_n = sum(f["n"] for f in recent_fin)
                for k in recent_fin[0]:
                    if k != "n":
                        agg[k] = sum(f[k] * f["n"] for f in recent_fin) / max(tot_n, 1)
                agg["n_fin_window"] = float(tot_n)

            sps = (T * N) / max(time.perf_counter() - t_it0, 1e-6)
            std_arm = float(torch.exp(model.actor_log_std[:7]).mean().item())
            std_hand = float(torch.exp(model.actor_log_std[7:]).mean().item())
            rec = {
                "iter": it,
                "_phase_clean_prior": bool(args.phase_clean_prior),
                "_vision_align": bool(not args.no_vision_align),
                "span_mm": round(cur_span * 1000.0, 1),
                "env_steps": it * T * N,
                "wall_s": round(time.perf_counter() - t_train0, 1),
                "sps": round(sps, 1),
                "lr": round(lr, 6),
                "kl": round(mean_kl, 5),
                "vf_loss": round(float(np.mean(vf_losses)), 3),
                "std_arm": round(std_arm, 3),
                "std_hand": round(std_hand, 3),
                "step_rew": round(float(buf_rew.mean().item()), 4),
                **{k: round(v, 3) for k, v in agg.items()},
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if it <= 12 or it % 5 == 0 or it == args.iterations:
                tag = "WARM" if in_warmup else "PPO "
                print(
                    f"[{tag} {it:3d}/{args.iterations} ±{cur_span*1000:4.1f}mm] ({sps:5.0f} sps) "
                    f"ret={agg.get('ret',0):6.2f} PASS={agg.get('pass_rate',0)*100:5.1f}% | "
                    f"FIN(G={agg.get('grasp',0)*100:3.0f} L={agg.get('lift',0)*100:3.0f} Ld={agg.get('load',0)*100:3.0f} "
                    f"Ar={agg.get('arrest',0)*100:3.0f} H={agg.get('lift_hold',0)*100:3.0f} "
                    f"T={agg.get('transport',0)*100:3.0f} P={agg.get('place',0)*100:3.0f}%) | "
                    f"V(og={agg.get('viol_overgrip',0)*100:2.0f} f={agg.get('viol_force',0)*100:2.0f} "
                    f"p={agg.get('viol_pen',0)*100:2.0f} d={agg.get('viol_drop',0)*100:2.0f}%) "
                    f"vf={rec['vf_loss']:5.2f} std=({std_arm:.2f},{std_hand:.2f}) lr={lr:.1e}",
                    flush=True,
                )

            in_full = cur_span >= args.curr_end_span - 1e-4
            sc = (1000.0 if in_full else 0.0) + agg.get("pass_rate", 0.0) * 100.0 + agg.get("ret", -1e6) * 0.1
            if (not in_warmup) and recent_fin and agg.get("n_fin_window", 0) >= 16 and sc > best_metric:
                best_metric = sc
                save_ckpt(args.out_dir / "s1_l20_best.pt", model, actor_norm, critic_norm, alpha_list, ema_list, args.hist_len, it, rec)
            if it % 25 == 0 or it == args.iterations:
                save_ckpt(args.out_dir / "s1_l20_latest.pt", model, actor_norm, critic_norm, alpha_list, ema_list, args.hist_len, it, rec)
                if not (args.out_dir / "s1_l20_best.pt").is_file() and not in_warmup:
                    save_ckpt(args.out_dir / "s1_l20_best.pt", model, actor_norm, critic_norm, alpha_list, ema_list, args.hist_len, it, rec)
            if it % 50 == 0 or it == args.iterations:
                save_ckpt(args.out_dir / f"s1_l20_it{it:03d}.pt", model, actor_norm, critic_norm, alpha_list, ema_list, args.hist_len, it, rec)
        print(f"L20_S1_TRAIN_DONE best_metric={best_metric:.2f} out={args.out_dir}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
