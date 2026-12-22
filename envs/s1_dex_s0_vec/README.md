# S1 Public Train VecEnv (64-Env GPU MJWarp · Dex System 0 RL)

Public, sanitized **GPU-vectorized MJWarp training environment** for **LinkerBot DexGauge** task **`s1_grasp_slip_recovery`** (`AR5-08 + LinkerHand O6`, `ar508_o6_bimanual.v1`), supporting **native `200 Hz` (`decimation=10`), `100 Hz` (`decimation=20`), and `28.57 Hz` (`decimation=70`)** Residual PPO / tactile RL training inside the public simulator image `ghcr.io/luban-arena/vtla-sim:v1.4.0`.

> **English & 中文说明**：开放的是**并行训练环境（Train VecEnv）与公开训练种子范围 `[1, 19999]`**；公开开发集（`20261–20265`）、研究留出集（`30001+`）及**月度隐藏评测集（HMAC 锁定、含未见种子与分布外物理扰动）**严格隔离、绝不进入训练。

---

## 1. Train vs. Eval Seed Firewall（严格隔离）

| Seed Range | Purpose | Allowed in `S1VecResidualEnv`? |
|---|---|---:|
| `1 .. 19999` | Public RL training (`assert_train_seed`) | **YES** |
| `20261 .. 20265` | Public local dev eval (`local_eval`) | **BLOCKED (`ValueError`)** |
| `30001+` | Held-out ablations & closed monthly hidden test suites | **BLOCKED (`ValueError`)** |

All Actor observations are strictly public (`q_r, dq_r, u_prev - q_r, u_base_r, prev_res_r, calibrated O6 tactile 5×10×4`). Privileged simulator state (`can_pose, mass, mu, ext_fz, true_pen`) is exposed **only** to the asymmetric Critic during training and is never needed at evaluation time.

---

## 2. Files

- `s1_vec_env.py` — 64-env GPU-vectorized MJWarp `S1VecResidualEnv` with train-seed firewall and time-invariant reward/stage scaling across `28.57 / 100 / 200 Hz`.
- `features.py` — Calibrated `NewtonTactileO6` 20-D tactile encoder (includes exact `right.Thumb` column-axis parity), 57-D BC obs, 99-D public Actor obs, and `assert_train_seed()`.
- `bc_base.py` / `train_bc_base.py` — Mean-anchored GRU BC prior trained from the public O6 S1 archive (`luban-arena/vtla-bench-dataset`).
- `ppo_model.py` — Asymmetric Actor-Critic (`GRU` or `MLP`).
- `vis_prior.py` — Zero-leakage step-0 public `head` RGB localization + public AR5-08 kinematics IK trajectory alignment.
- `train_s1_s0_ppo.py` — End-to-end Residual PPO trainer (`--control-hz 200|100|28.6`).
- `serve_s0_policy.py` — Camera-free `evolabs.vtla.policy.v1` WebSocket server auto-matching checkpoint control rate (`gru_stride=1` for native `200 Hz`, `7` for `28.57 Hz`).

---

## 3. Quickstart Inside `ghcr.io/luban-arena/vtla-sim:v1.4.0`

### Step A: Train the public BC base prior (from `luban-arena/vtla-bench-dataset` O6 S1)
```bash
python3 envs/s1_dex_s0_vec/train_bc_base.py \
  --demo-root ./vtla_data_o6/s1_grasp_slip_recovery \
  --out ./checkpoints/bc_base_heavy.pt
```

### Step B: Smoke-test / train native **200 Hz Dex System 0** Residual PPO (64 GPU envs)
```bash
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD/envs/s1_dex_s0_vec:/work" \
  --entrypoint /isaac-sim/python.sh ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  /work/train_s1_s0_ppo.py \
    --bc-ckpt /work/checkpoints/bc_base_heavy.pt \
    --out-dir /work/checkpoints/s1_200hz_ppo \
    --control-hz 200 --num-envs 64 --use-gru \
    --phase-clean-prior --vision-align --seed 42
```
*(Add `--smoke-only` for a fast zero-residual rollout throughput check.)*

### Step C: Evaluate blind over WebSocket on the public `200 Hz` Dex System 0 track
```bash
# Terminal 1: start camera-free policy server
python3 envs/s1_dex_s0_vec/serve_s0_policy.py \
  --bc-ckpt ./checkpoints/bc_base_heavy.pt \
  --ppo-ckpt ./checkpoints/s1_200hz_ppo/s1_residual_ppo_best.pt \
  --port 8000

# Terminal 2: run official unmodified judge (seven-scene-0.3.2) at 200 Hz
docker run --rm --gpus all --network host -v "$PWD/dex_s0_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.4.0 -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_o6_bimanual.v1 \
  --track s0 --control-hz 200 \
  --tasks s1 --episodes 5 --seed-base 20261 --out /out
```
*(For official hidden-suite leaderboard submission, package `serve_s0_policy.py` + checkpoints into a Docker image and submit via https://bench.luban.tech.)*

---

## 4. Reference Native `200 Hz` Results & Tuning Note
- Using `ema_beta_hand=0.060` (`τ ≈ 82 ms`, physics-equivalent to `28.57 Hz` `Arm E2`) with continuous trajectory interpolation (`95b862f`) and `phase_scale` dense reward scaling (`cd46e09`):
  - **Untouched `30201–30220` (`N=20`)**: `Run B best-466` reaches **`12/20 (60.0%)`**, `mean_J = 63.70`, `viol = 7/20`, `lat p50 = 1.28 ms` (vs `Arm E2 @ 28.57 Hz`: `8/20`, `48.62`, `viol = 10/20`).
  - **EMA bandwidth ablation (`30201–30220`)**: Overly fast `ema_beta_hand=0.15` (`τ ≈ 31 ms`, `Run A2`) collapses closed-loop eval to **`4/20 (20.0%)`**, `mean_J = 28.72`, `penetration_limit = 14/20` (`p = 0.0386` McNemar vs `Run B`) despite low training-noise force violations. Keep `ema_beta_hand=0.060` as the default baseline at `200 Hz`.
  - **40-seed combined (`30101–30120` + `30201–30220`, local `v1.3.2`)**: `Run B` **`23/40 (57.5%)`** (`J=62.03`, `right_force_limit=3/40`, median peak force `45.5 N`) vs `Arm E2` `20/40 (50.0%)` (`J=56.13`, `right_force_limit=9/40`, median peak force `77.6 N`; McNemar `p=0.6636`). See [docs/dex-system0-track.zh-CN.md](../../docs/dex-system0-track.zh-CN.md).

---

## 5. Roadmap
- `S1` public Train VecEnv is open now (MJWarp 2000 Hz physics, `28.57 / 100 / 200 Hz` control).
- `S2–S5` (MJWarp) and `S6–S7` (Newton VBD) public Train VecEnv wrappers follow the same train-vs-hidden seed firewall pattern.
