#!/usr/bin/env python3
"""Asymmetric Residual PPO trainer for S1 (ar508_o6_bimanual.v1) on GPU MJWarp.

- Frozen Mean-Anchored BCBasePolicy trained strictly from public O6 S1 demos (`traj.npz`).
- Actor receives ONLY 100% public evolabs.vtla.policy.v1 features (stacked history).
- Critic receives Actor obs + privileged physics state (training only).
- Supports `--smoke-only` to run a 64-env 0-residual baseline check in ~35s.
"""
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

from bc_base import BCBasePolicy
from features import ACTOR_SINGLE_DIM, MAX_EP_STEPS, assert_train_seed
from ppo_model import ResidualActorCritic, RunningMeanStd
from s1_vec_env import PRIV_DIM, S1VecResidualEnv


def save_ckpt(
    path: Path,
    model: ResidualActorCritic,
    actor_norm: RunningMeanStd,
    critic_norm: RunningMeanStd,
    alpha_vec: list[float],
    hist_len: int,
    iteration: int,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "actor_dim": model.actor_dim,
            "critic_dim": model.critic_dim,
            "hidden_dim": model.hidden_dim,
            "hist_len": int(hist_len),
            "alpha_vec": [float(x) for x in alpha_vec],
            "ema_beta_vec": [float(x) for x in metrics.get("_ema_beta_vec", [1.0] * 13)],
            "pure_nom": bool(metrics.get("_pure_nom", False)),
            "phase_clean_prior": bool(metrics.get("_phase_clean_prior", False)),
            "mask_tactile": bool(metrics.get("_mask_tactile", False)),
            "vision_align": bool(metrics.get("_vision_align", False)),
            "decimation": int(metrics.get("_decimation", 70)),
            "control_hz": round(float(metrics.get("_control_hz", 2000.0 / 70.0)), 4),
            "use_gru": bool(model.use_gru),
            "gru_hidden": int(model.gru_hidden),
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./checkpoints"))
    ap.add_argument(
        "--control-hz",
        type=float,
        default=200.0,
        help="Training control frequency: 200 (decim=10, native Dex S0), 100 (decim=20), or 28.6 (decim=70, legacy E2E).",
    )
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--iterations", type=int, default=350)
    ap.add_argument("--hist-len", type=int, default=4)
    ap.add_argument("--alpha-arm", type=float, default=0.045)
    ap.add_argument("--alpha-hand", type=float, default=0.25)
    ap.add_argument("--ema-beta-arm", type=float, default=0.15)
    ap.add_argument("--ema-beta-hand", type=float, default=0.50)
    ap.add_argument("--init-log-std-arm", type=float, default=-3.2)
    ap.add_argument("--init-log-std-hand", type=float, default=-2.5)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5, help="Actor learning rate")
    ap.add_argument("--critic-lr", type=float, default=3e-4, help="Critic learning rate")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-eps", type=float, default=0.15)
    ap.add_argument("--ent-coef", type=float, default=0.0005)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--desired-kl", type=float, default=0.004)
    ap.add_argument("--resample-phys-every", type=int, default=40)
    ap.add_argument("--curr-start-span", type=float, default=0.006)
    ap.add_argument("--curr-end-span", type=float, default=0.017)
    ap.add_argument("--curr-warmup-iters", type=int, default=40)
    ap.add_argument("--curr-ramp-iters", type=int, default=80)
    ap.add_argument("--curr-gate-pass", type=float, default=0.0, help="If >0, advance curriculum +0.5mm/iter whenever rolling pass_rate >= gate (with floor after warmup+ramp)")
    ap.add_argument("--critic-warmup-iters", type=int, default=6, help="Full-episode ObsNorm+Critic warmup iters before first Actor update")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--reset-log-std", action="store_true", help="When resuming, reset actor_log_std to init_log_std_{arm,hand}")
    ap.add_argument("--resume-critic-warmup", type=int, default=0, help="When resuming, update Critic only for first K iters using resumed policy")
    ap.add_argument("--pure-nom", action="store_true", help="Zero out BC GRU delta so base policy is pure 33-demo empirical mean u_nom[t]")
    ap.add_argument("--phase-clean-prior", action="store_true", help="Hold public-demo pre-load hand pose across random shock window [185..540] instead of time-smeared shock average")
    ap.add_argument("--mask-tactile", action="store_true", help="Zero out tactile inputs to Actor (proprio-only RL ablation; Critic unchanged)")
    ap.add_argument("--vision-align", action="store_true", help="Enable stage-wise visual approach/place prior alignment with realistic initial RGB localization noise")
    ap.add_argument("--vis-grid-path", type=Path, default=None, help="Path to precomputed vis_ik_grid_s1.pt cache (avoids writing into read-only source dir)")
    ap.add_argument("--vis-noise-mm", type=float, default=1.5, help="Std (mm) of simulated initial RGB localization noise during training (real RTX error ~0.5mm)")
    ap.add_argument("--use-gru", action="store_true", help="Enable Recurrent GRU Actor for episode-long tactile slip-latch memory")
    ap.add_argument("--gru-hidden", type=int, default=192)
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()
    assert_train_seed(args.seed)
    if abs(args.control_hz - 28.5714) <= 0.15 or abs(args.control_hz - 28.6) <= 0.15:
        decimation = 70
    elif abs(args.control_hz - 100.0) <= 1e-6:
        decimation = 20
    elif abs(args.control_hz - 200.0) <= 1e-6:
        decimation = 10
    else:
        raise SystemExit(f"Unsupported --control-hz={args.control_hz}; choose 28.6, 100, or 200.")
    ctrl_dt_s = float(decimation) / 2000.0
    max_steps = int(round(25.2 / ctrl_dt_s))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    bc_doc = torch.load(args.bc_ckpt, map_location=device, weights_only=True)
    bc_model = BCBasePolicy(
        obs_dim=int(bc_doc["obs_dim"]),
        hidden_dim=int(bc_doc["hidden_dim"]),
        act_dim=int(bc_doc["act_dim"]),
        nom_len=int(bc_doc.get("nom_len", MAX_EP_STEPS)),
    ).to(device)
    bc_model.load_state_dict(bc_doc["state_dict"])
    if args.pure_nom:
        bc_model.max_delta.zero_()
    if args.phase_clean_prior:
        # Remove random-onset shock time-smearing on hand joints [185..540] strictly using public demo pre-load pose
        pre_hand = bc_model.u_nom[185:186, 7:].clone()
        bc_model.u_nom[185:540, 7:] = torch.minimum(bc_model.u_nom[185:540, 7:], pre_hand)
    bc_model.eval()
    for p in bc_model.parameters():
        p.requires_grad_(False)

    t_init0 = time.perf_counter()
    env = S1VecResidualEnv(
        bc_model,
        num_envs=args.num_envs,
        hist_len=args.hist_len,
        alpha_arm=args.alpha_arm,
        alpha_hand=args.alpha_hand,
        ema_beta_arm=args.ema_beta_arm,
        ema_beta_hand=args.ema_beta_hand,
        mask_tactile=args.mask_tactile,
        vision_align=args.vision_align,
        vis_noise_m=args.vis_noise_mm / 1000.0,
        vis_grid_path=args.vis_grid_path,
        seed=args.seed,
        decimation=decimation,
        max_steps=max_steps,
    )
    print(
        f"[VEC] S1VecResidualEnv(N={args.num_envs}, hist={args.hist_len}, "
        f"hz={2000.0/decimation:.2f}, decim={decimation}, phase_scale={env.phase_scale:.4f}, "
        f"gamma={args.gamma}, lam={args.gae_lambda}, ema=({args.ema_beta_arm},{args.ema_beta_hand}), "
        f"max_steps={max_steps}, seed={args.seed}) "
        f"ready in {time.perf_counter()-t_init0:.1f}s",
        flush=True,
    )

    try:
        actor_obs, critic_obs = env.reset_all()

        if args.smoke_only:
            t0 = time.perf_counter()
            zero_act = torch.zeros((args.num_envs, 13), device=device, dtype=torch.float32)
            fin_list = []
            n_steps = min(max_steps + 5, 725)
            for s in range(n_steps):
                actor_obs, critic_obs, rew, dones, info = env.step(zero_act)
                if "finished" in info:
                    fin_list.append(info["finished"])
                if (s + 1) % 50 == 0 or s == 0:
                    w = time.perf_counter() - t0
                    cur_sps = (args.num_envs * (s + 1)) / max(w, 1e-6)
                    print(
                        f"  [SMOKE step {s+1:3d}/{n_steps}] {w:5.1f}s ({cur_sps:6.1f} sps) "
                        f"G={env.st_grasp.float().mean()*100:4.0f}% L={env.st_lift.float().mean()*100:4.0f}% "
                        f"Ld={env.st_load.float().mean()*100:4.0f}% Ar={env.st_arrest.float().mean()*100:4.0f}% "
                        f"done_now={int(dones.sum().item())} rew_mean={float(rew.mean().item()):.3f}",
                        flush=True,
                    )
            wall = time.perf_counter() - t0
            sps = (args.num_envs * n_steps) / max(wall, 1e-6)
            print(f"[SMOKE 0-RES] {args.num_envs} envs x {n_steps} steps in {wall:.1f}s ({sps:.1f} env-steps/s)", flush=True)
            if fin_list:
                tot_n = sum(f["n"] for f in fin_list)
                agg = {
                    k: round(sum(f[k] * f["n"] for f in fin_list) / tot_n, 3)
                    for k in fin_list[0]
                    if k != "n"
                }
                agg["n_finished"] = tot_n
                print(f"[SMOKE 0-RES] aggregate: {json.dumps(agg)}", flush=True)
            else:
                print("[SMOKE 0-RES] no episodes finished", flush=True)
            return

        actor_dim = args.hist_len * ACTOR_SINGLE_DIM
        critic_dim = actor_dim + PRIV_DIM
        alpha_list = [args.alpha_arm] * 7 + [args.alpha_hand] * 6

        model = ResidualActorCritic(
            actor_dim=actor_dim,
            critic_dim=critic_dim,
            act_dim=13,
            hidden_dim=args.hidden_dim,
            init_log_std_arm=args.init_log_std_arm,
            init_log_std_hand=args.init_log_std_hand,
            use_gru=args.use_gru,
            gru_hidden=args.gru_hidden,
        ).to(device)
        actor_norm = RunningMeanStd(actor_dim).to(device)
        critic_norm = RunningMeanStd(critic_dim).to(device)

        start_iter = 1
        if args.resume is not None and args.resume.exists():
            ckpt = torch.load(args.resume, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["state_dict"])
            actor_norm.mean.copy_(torch.tensor(ckpt["actor_obs_mean"], device=device))
            actor_norm.var.copy_(torch.tensor(ckpt["actor_obs_std"], device=device).pow(2))
            actor_norm.count.fill_(1e4)
            critic_norm.mean.copy_(torch.tensor(ckpt["critic_obs_mean"], device=device))
            critic_norm.var.copy_(torch.tensor(ckpt["critic_obs_std"], device=device).pow(2))
            critic_norm.count.fill_(1e4)
            start_iter = int(ckpt.get("iteration", 0)) + 1
            if args.reset_log_std:
                with torch.no_grad():
                    model.actor_log_std[:7].fill_(float(args.init_log_std_arm))
                    model.actor_log_std[7:].fill_(float(args.init_log_std_hand))
            print(f"[PPO] Resumed from {args.resume} at iter {start_iter} (reset_std={args.reset_log_std})", flush=True)

        lr = float(args.lr)
        actor_params = list(model.actor_net.parameters()) + list(model.actor_mean.parameters()) + [model.actor_log_std]
        if model.actor_gru is not None:
            actor_params += list(model.actor_gru.parameters())
        critic_params = list(model.critic_net.parameters()) + list(model.critic_val.parameters())
        actor_opt = torch.optim.AdamW(actor_params, lr=lr, eps=1e-5, weight_decay=1e-4)
        critic_opt = torch.optim.AdamW(critic_params, lr=float(args.critic_lr), eps=1e-5, weight_decay=1e-4)

        T = args.rollout_steps
        N = args.num_envs
        actor_h = model.init_actor_hidden(N, device)
        buf_aobs = torch.zeros((T, N, actor_dim), device=device, dtype=torch.float32)
        buf_cobs = torch.zeros((T, N, critic_dim), device=device, dtype=torch.float32)
        buf_act = torch.zeros((T, N, 13), device=device, dtype=torch.float32)
        buf_logp = torch.zeros((T, N), device=device, dtype=torch.float32)
        buf_val = torch.zeros((T, N), device=device, dtype=torch.float32)
        buf_rew = torch.zeros((T, N), device=device, dtype=torch.float32)
        buf_term = torch.zeros((T, N), device=device, dtype=torch.float32)
        buf_done = torch.zeros((T, N), device=device, dtype=torch.float32)

        recent_fin: deque[dict[str, float]] = deque(maxlen=40)
        best_metric = -1e9
        cur_span = float(args.curr_start_span)
        last_pass_rate = 0.0
        log_path = args.out_dir / "train_log.jsonl"
        args.out_dir.mkdir(parents=True, exist_ok=True)
        t_train0 = time.perf_counter()

        for it in range(start_iter, args.iterations + 1):
            t_it0 = time.perf_counter()

            # Smooth or performance-gated curriculum on can XY randomization (0.006m -> 0.017m)
            if args.curr_gate_pass > 0.0:
                if it > args.curr_warmup_iters:
                    if last_pass_rate >= args.curr_gate_pass:
                        cur_span = min(args.curr_end_span, cur_span + 0.0005)
                    elif it > args.curr_warmup_iters + args.curr_ramp_iters:
                        cur_span = min(args.curr_end_span, cur_span + 0.00025)
            else:
                if it <= args.curr_warmup_iters:
                    cur_span = args.curr_start_span
                elif it <= args.curr_warmup_iters + args.curr_ramp_iters:
                    frac_c = float(it - args.curr_warmup_iters) / float(max(1, args.curr_ramp_iters))
                    cur_span = args.curr_start_span + frac_c * (args.curr_end_span - args.curr_start_span)
                else:
                    cur_span = args.curr_end_span
            env.set_can_xy_span(cur_span)

            # Periodically refresh (mass_kg, mu) physics domain randomization across all N envs
            if args.resample_phys_every > 0 and it > start_iter and (it % args.resample_phys_every == 0):
                env.randomize_mass_and_friction()
                actor_obs, critic_obs = env.reset_all()
                actor_h.zero_()

            model.eval()
            in_zero_warmup = (start_iter == 1) and (it <= args.critic_warmup_iters)
            in_resume_warmup = (start_iter > 1) and (it < start_iter + args.resume_critic_warmup)
            in_critic_warmup = in_zero_warmup or in_resume_warmup
            buf_h0 = actor_h.detach().clone()
            for t in range(T):
                actor_norm.update(actor_obs)
                critic_norm.update(critic_obs)
                a_n = actor_norm.normalize(actor_obs)
                c_n = critic_norm.normalize(critic_obs)
                if in_zero_warmup:
                    # Pure 0-residual rollout during ObsNorm+Critic warmup so RunningMeanStd
                    # sees all 0..720 steps (approach/grasp/lift/shock/arrest/place) cleanly!
                    raw_act = torch.zeros((N, 13), device=device, dtype=torch.float32)
                    with torch.no_grad():
                        mean0, actor_h = model._actor_mean_step(a_n, actor_h)
                        dist0 = model._dist_from_mean(mean0)
                        logp = dist0.log_prob(raw_act).sum(dim=-1)
                        val = model.value(c_n)
                else:
                    raw_act, logp, val, _, actor_h = model.act_step(a_n, c_n, actor_h)

                buf_aobs[t] = a_n
                buf_cobs[t] = c_n
                buf_act[t] = raw_act
                buf_logp[t] = logp
                buf_val[t] = val

                actor_obs, critic_obs, rew, dones, info = env.step(raw_act)
                buf_rew[t] = rew
                buf_term[t] = info["terminated"].float()
                buf_done[t] = dones.float()
                if dones.any():
                    actor_h = actor_h * (1.0 - buf_done[t].view(1, N, 1))

                if "finished" in info:
                    recent_fin.append(info["finished"])

            # Compute GAE advantages & returns (bootstrapping on timeout truncations, NOT true terminations)
            with torch.no_grad():
                c_last = critic_norm.normalize(critic_obs)
                last_val = model.value(c_last)
                adv = torch.zeros((T, N), device=device, dtype=torch.float32)
                last_gae = torch.zeros(N, device=device, dtype=torch.float32)
                for t in reversed(range(T)):
                    next_val = last_val if t == T - 1 else buf_val[t + 1]
                    # Only zero bootstrap on true termination; timeout truncations bootstrap cleanly
                    not_term = 1.0 - buf_term[t]
                    not_done = 1.0 - buf_done[t]
                    delta = buf_rew[t] + args.gamma * next_val * not_term - buf_val[t]
                    last_gae = delta + args.gamma * args.gae_lambda * not_done * last_gae
                    adv[t] = last_gae
                ret = adv + buf_val

            # Normalize GAE advantages across entire (T, N) rollout batch
            adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

            model.train()
            pg_losses, vf_losses, ent_list, kl_list = [], [], [], []
            early_stop_actor = False
            if args.use_gru:
                # Sequence-chunked BPTT along env dimension N (preserves exact 128-step recurrent memory)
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

                        if not in_critic_warmup and not early_stop_actor:
                            if approx_kl > args.desired_kl * 2.5:
                                early_stop_actor = True
                                continue
                            mb_adv = adv_norm[:, eb]
                            pg1 = -mb_adv * ratio
                            pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                            pg_loss = torch.max(pg1, pg2).mean()
                            ent_mean = ent.mean()
                            mean_reg = 0.0002 * mean_act.pow(2).mean()
                            actor_loss = pg_loss - args.ent_coef * ent_mean + mean_reg

                            actor_opt.zero_grad()
                            actor_loss.backward()
                            nn.utils.clip_grad_norm_(actor_params, 0.5)
                            actor_opt.step()

                            pg_losses.append(float(pg_loss.item()))
                            ent_list.append(float(ent_mean.item()))
            else:
                b_aobs = buf_aobs.reshape(-1, actor_dim)
                b_cobs = buf_cobs.reshape(-1, critic_dim)
                b_act = buf_act.reshape(-1, 13)
                b_logp = buf_logp.reshape(-1)
                b_adv = adv_norm.reshape(-1)
                b_ret = ret.reshape(-1)

                batch_size = T * N
                mb_size = batch_size // args.minibatches
                for _ in range(args.ppo_epochs):
                    perm = torch.randperm(batch_size, device=device)
                    for start in range(0, batch_size, mb_size):
                        mb = perm[start : start + mb_size]
                        new_logp, ent, new_val, mean_act = model.evaluate_actions(b_aobs[mb], b_cobs[mb], b_act[mb])
                        log_ratio = new_logp - b_logp[mb]
                        ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                        with torch.no_grad():
                            approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                        kl_list.append(approx_kl)

                        vf_loss = 0.5 * (new_val - b_ret[mb]).pow(2).mean()
                        critic_opt.zero_grad()
                        vf_loss.backward()
                        nn.utils.clip_grad_norm_(critic_params, 1.0)
                        critic_opt.step()
                        vf_losses.append(float(vf_loss.item()))

                        if not in_critic_warmup and not early_stop_actor:
                            if approx_kl > args.desired_kl * 2.5:
                                early_stop_actor = True
                                continue
                            pg1 = -b_adv[mb] * ratio
                            pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                            pg_loss = torch.max(pg1, pg2).mean()
                            ent_mean = ent.mean()
                            mean_reg = 0.0002 * mean_act.pow(2).mean()
                            actor_loss = pg_loss - args.ent_coef * ent_mean + mean_reg

                            actor_opt.zero_grad()
                            actor_loss.backward()
                            nn.utils.clip_grad_norm_(actor_params, 0.5)
                            actor_opt.step()

                            pg_losses.append(float(pg_loss.item()))
                            ent_list.append(float(ent_mean.item()))

            mean_kl = float(np.mean(kl_list)) if kl_list else 0.0
            # Adaptive KL learning rate schedule on Actor only (gentle Residual RL bounds)
            if not in_critic_warmup:
                if mean_kl > args.desired_kl * 2.0 or early_stop_actor:
                    lr = max(2.0e-5, lr / 1.35)
                elif mean_kl < args.desired_kl / 2.0 and mean_kl > 0.0:
                    lr = min(4.0e-4, lr * 1.2)
                for g in actor_opt.param_groups:
                    g["lr"] = lr

            # Aggregate finished-episode stats
            agg: dict[str, float] = {}
            if recent_fin:
                tot_n = sum(f["n"] for f in recent_fin)
                for k in recent_fin[0]:
                    if k != "n":
                        agg[k] = sum(f[k] * f["n"] for f in recent_fin) / max(tot_n, 1)
                agg["n_fin_window"] = float(tot_n)
                last_pass_rate = float(agg.get("pass_rate", 0.0))

            it_wall = time.perf_counter() - t_it0
            sps = (T * N) / max(it_wall, 1e-6)
            std_arm = float(torch.exp(model.actor_log_std[:7]).mean().item())
            std_hand = float(torch.exp(model.actor_log_std[7:]).mean().item())

            rec = {
                "iter": it,
                "_pure_nom": bool(args.pure_nom),
                "_phase_clean_prior": bool(args.phase_clean_prior),
                "_mask_tactile": bool(args.mask_tactile),
                "_vision_align": bool(args.vision_align),
                "_decimation": int(decimation),
                "_control_hz": 2000.0 / float(decimation),
                "_reward_phase_scaled": True,
                "_ema_beta_vec": [float(args.ema_beta_arm)] * 7 + [float(args.ema_beta_hand)] * 6,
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
                "live_G": round(float(env.st_grasp.float().mean().item()), 3),
                "live_L": round(float(env.st_lift.float().mean().item()), 3),
                "live_Ld": round(float(env.st_load.float().mean().item()), 3),
                "live_Ar": round(float(env.st_arrest.float().mean().item()), 3),
                **{k: round(v, 3) for k, v in agg.items()},
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            if it < start_iter + max(args.critic_warmup_iters, args.resume_critic_warmup) + 4 or it % 5 == 0 or it == args.iterations:
                tag = "WARM" if in_critic_warmup else "PPO "
                print(
                    f"[{tag} {it:3d}/{args.iterations} ±{cur_span*1000:4.1f}mm] ({sps:5.0f} sps) "
                    f"ret={agg.get('ret', 0):6.2f} PASS={agg.get('pass_rate', 0)*100:5.1f}% | "
                    f"FIN(G={agg.get('grasp',0)*100:3.0f} L={agg.get('lift',0)*100:3.0f} "
                    f"Ld={agg.get('load',0)*100:3.0f} Ar={agg.get('arrest',0)*100:3.0f} "
                    f"H={agg.get('lift_hold',0)*100:3.0f} T={agg.get('transport',0)*100:3.0f} "
                    f"P={agg.get('place',0)*100:3.0f}%) "
                    f"LIVE(G={rec['live_G']*100:3.0f} L={rec['live_L']*100:3.0f} Ld={rec['live_Ld']*100:3.0f} Ar={rec['live_Ar']*100:3.0f}%) | "
                    f"V(og={agg.get('viol_overgrip',0)*100:2.0f} f={agg.get('viol_force',0)*100:2.0f} "
                    f"p={agg.get('viol_pen',0)*100:2.0f} d={agg.get('viol_drop',0)*100:2.0f}%) "
                    f"vf={rec['vf_loss']:5.2f} std=({std_arm:.2f},{std_hand:.2f}) lr={lr:.1e}",
                    flush=True,
                )

            # Save best & periodic checkpoints (prefer full-span checkpoints once curriculum finishes!)
            in_full = cur_span >= args.curr_end_span - 1e-4
            score_metric = (1000.0 if in_full else 0.0) + agg.get("pass_rate", 0.0) * 100.0 + agg.get("ret", -1e6) * 0.1
            if (not in_critic_warmup) and recent_fin and agg.get("n_fin_window", 0) >= 16 and score_metric > best_metric:
                best_metric = score_metric
                save_ckpt(
                    args.out_dir / "s1_residual_ppo_best.pt",
                    model,
                    actor_norm,
                    critic_norm,
                    alpha_list,
                    args.hist_len,
                    it,
                    rec,
                )
            if it % 25 == 0 or it == args.iterations:
                save_ckpt(
                    args.out_dir / "s1_residual_ppo_latest.pt",
                    model,
                    actor_norm,
                    critic_norm,
                    alpha_list,
                    args.hist_len,
                    it,
                    rec,
                )
    finally:
        env.close()


if __name__ == "__main__":
    main()
