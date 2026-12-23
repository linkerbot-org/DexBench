# LinkerHand L20 Public RL Train VecEnvs (`S1` & `S5` · 46-DoF MJWarp · Residual PPO)

Public, sanitized **GPU-vectorized MJWarp training environments, nominal prior builders, and Asymmetric GRU Residual PPO trainers** for **LinkerBot DexGauge** on **ROKAE AR5-08 + LinkerHand L20 (`ar508_l20_bimanual.v1`, 46-DoF, `5 × 12 × 6` bilateral tactile arrays)**, running directly inside the public simulator image `ghcr.io/luban-arena/vtla-sim:v1.4.0` (`:latest`).

All shared L20 kinematics, tactile encoders, observation builders, and GRU Actor-Critic modules are imported directly from [`baselines/rua_rl/l20/`](../../baselines/rua_rl/l20/) (`l20_common.py`, `l20_kinematics.py`, `l20_ppo_model.py`) with zero code duplication, so trained checkpoints drop straight into [`baselines/rua_rl/l20/l20_server.py`](../../baselines/rua_rl/l20/l20_server.py) and [`baselines/rua_rl/l20/Dockerfile`](../../baselines/rua_rl/l20/Dockerfile).

---

## 1. Train vs. Eval Seed Firewall（严格种子防火墙）

| Seed Range | Purpose | Allowed in `L20S1VecResidualEnv` / `L20S5VecResidualEnv`? |
|---|---|---:|
| `1 .. 19999` | Public RL training (`assert_train_seed`) | **YES** |
| `20261 .. 20265` | Public local dev eval (`local_eval`) | **BLOCKED (`ValueError`)** |
| `30001+` | Held-out ablations & closed monthly hidden evaluation suites | **BLOCKED (`ValueError`)** |

- **Zero Privileged Leakage in Actor**:
  - `S1` (`23-DoF` right arm + right L20 hand): `149-D × hist_len` public Actor observation (`q_r`, `dq_r`, `u_prev - q_r`, `u_base_r`, `prev_res_r`, calibrated `5 × 12 × 6 -> 20-D` right-hand tactile features + temporal deltas + summary + normalized step).
  - `S5` (`46-DoF` bimanual arms + bilateral L20 hands): `297-D × hist_len` public Actor observation (46-DoF state/error/prior/residual + bilateral `2 × 20-D` L20 tactile features + temporal deltas + summaries + normalized step).
- **Privileged State Restricted to Critic**: Object poses, randomized mass/friction, load-impulse timing, and true sub-step contact margins are fed **only** to the asymmetric MLP Critic during training and are discarded at inference time.

---

## 2. Files

- `_bootstrap.py` — Zero-duplication path resolver (`baselines/rua_rl/l20`), asset-root JSON sanitizer, and `.zip` / extracted directory demo loader (`iter_public_demos`).
- `build_l20_s1_prior.py` — Pure-CPU nominal prior (`u_nom_s1_l20.pt`) & `7×7` visual IK delta grid (`vis_ik_grid_s1_l20.pt`) builder from public `DexGaugeDataset` (`s1_grasp_slip_recovery`).
- `build_l20_s5_prior.py` — Pure-CPU 46-DoF bimanual nominal prior (`u_nom_s5_l20.pt`) & dual-arm `7×7` visual IK grids (`vis_ik_grid_s5_l20.pt`) builder from public `DexGaugeDataset` (`s5_tactile_handover`).
- `build_l20_s6_prior.py` — Pure-CPU 46-DoF bimanual nominal prior (`u_nom_s6_l20.pt`) & dual-arm `7×7` visual IK grids (`vis_ik_grid_s6_l20.pt`) builder from public `DexGaugeDataset` (`s6_vbd_cup_stack`) for [`l20_s6_skill.py`](../../baselines/rua_rl/l20/l20_s6_skill.py).
- `l20_s1_vec_env.py` — 128-env GPU-vectorized MJWarp `L20S1VecResidualEnv` (`2000 Hz` physics, `28.57 Hz` `decimation=70` linear joint interpolation, curriculum XY span & mass/friction randomization).
- `l20_s5_vec_env.py` — 128-env GPU-vectorized MJWarp `L20S5VecResidualEnv` (`46-DoF` bimanual airborne tactile handover with bilateral L20 fingertip contact kernels & item mass/friction randomization).
- `train_l20_s1_ppo.py` — Asymmetric GRU Residual PPO trainer for L20 `S1` (outputs `s1_l20_best.pt`).
- `train_l20_s5_ppo.py` — Asymmetric GRU Residual PPO trainer for L20 `S5` (outputs `s5_l20_best.pt`).

---

## 3. End-to-End Reproduction Quickstart

### Step A: Build `S1`, `S5`, and `S6` Nominal Priors & Visual IK Grids (CPU Only)

Download `luban-arena/DexGaugeDataset` (from [Hugging Face](https://huggingface.co/datasets/luban-arena/DexGaugeDataset) or [ModelScope](https://modelscope.cn/datasets/luban-arena/DexGaugeDataset)). All three builders accept either extracted task directories or raw `.zip` archives directly:

```bash
mkdir -p ./checkpoints/rua_rl_l20

python3 envs/l20_dex_s0_vec/build_l20_s1_prior.py \
  --demo-root ./DexGaugeDataset/s1_grasp_slip_recovery.zip \
  --out-dir ./checkpoints/rua_rl_l20

python3 envs/l20_dex_s0_vec/build_l20_s5_prior.py \
  --demo-root ./DexGaugeDataset/s5_tactile_handover.zip \
  --out-dir ./checkpoints/rua_rl_l20

python3 envs/l20_dex_s0_vec/build_l20_s6_prior.py \
  --demo-root ./DexGaugeDataset/s6_vbd_cup_stack.zip \
  --out-dir ./checkpoints/rua_rl_l20
```

### Step B: Train L20 `S1` & `S5` Asymmetric GRU Residual PPO Inside `vtla-sim:v1.4.0`

Mount the full `DexGauge` repository root (`/dexgauge`) so `envs/l20_dex_s0_vec/` directly shares `baselines/rua_rl/l20/`:

```bash
# 1. Train 23-DoF L20 S1 slip-recovery Residual PPO (-> s1_l20_best.pt)
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD:/dexgauge" -w /dexgauge \
  --entrypoint /isaac-sim/python.sh ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  envs/l20_dex_s0_vec/train_l20_s1_ppo.py \
    --u-nom checkpoints/rua_rl_l20/u_nom_s1_l20.pt \
    --vis-grid checkpoints/rua_rl_l20/vis_ik_grid_s1_l20.pt \
    --out-dir checkpoints/rua_rl_l20 \
    --num-envs 128 --iterations 300 --phase-clean-prior --seed 42

# 2. Train 46-DoF L20 S5 bimanual tactile handover Residual PPO (-> s5_l20_best.pt)
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD:/dexgauge" -w /dexgauge \
  --entrypoint /isaac-sim/python.sh ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  envs/l20_dex_s0_vec/train_l20_s5_ppo.py \
    --u-nom checkpoints/rua_rl_l20/u_nom_s5_l20.pt \
    --vis-grid checkpoints/rua_rl_l20/vis_ik_grid_s5_l20.pt \
    --out-dir checkpoints/rua_rl_l20 \
    --num-envs 128 --iters 300 --seed 42
```
*(Pass `--smoke-only` to either trainer for a fast zero-residual GPU throughput & physics sanity check.)*

### Step C: Package & Blind-Evaluate with `baselines/rua_rl/l20`

```bash
# Build air-gapped L20 RUA + RL submission image
docker build -f baselines/rua_rl/l20/Dockerfile \
  --build-arg L20_CKPT_DIR=checkpoints/rua_rl_l20 \
  -t my-rua-rl-l20:v1 .

# Verify OCI labels, non-root sandbox & 46-DoF protocol compliance
vtla-policy-check my-rua-rl-l20:v1 --contract ar508_l20_bimanual.v1 --steps 20 --gpus '"device=0"'

# Local closed-loop S1–S7 evaluation on public dev seeds (20261..20265)
docker run --rm -d --name rua-rl-l20-local --gpus all --network none --read-only --tmpfs /tmp:size=1g \
  --user 65532:65532 -p 127.0.0.1:8000:8000 my-rua-rl-l20:v1

docker run --rm --gpus all --network host \
  -v "$PWD/vtla_eval_l20_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_l20_bimanual.v1 \
  --tasks all --episodes 5 --out /out

docker rm -f rua-rl-l20-local
```
