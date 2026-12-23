# LinkerBot DexGauge Modular RUA + RL Reference Controllers (`O6 · 26-DoF` & `L20 · 46-DoF`)

This directory provides the open-source reference architectures for modular **RUA + Residual PPO / Contact-Skill** controllers across both hands:
- **LinkerHand O6 (`ar508_o6_bimanual.v1`, 26-DoF, `o6-v5.0`)**: top two live submissions on `l20-bimanual-v1.1-hidden@2026-12` (`seven-scene-0.3.2`, `judge_hash = 2fa1eb0eba036454`) at [bench.luban.tech](https://bench.luban.tech).
- **LinkerHand L20 (`ar508_l20_bimanual.v1`, 46-DoF, `5×12×6` tactile, `l20-v1.0`)**: standalone offline `28.57 Hz` Residual PPO + contact-skill server under [`l20/`](l20/).

| Controller | Arch Layer | Mode | Overall `J` | Passed (`35` eps) | S6 (`VBD Cup`) | S7 (`Blind Ball`) | Avg Latency |
|---|---|---|---:|---:|---:|---:|---:|
| **`rua-rl-online-gemini4neon`** | `S2+S1+S0 · RL` | `Online / API` | **22.042** | **7/35** | **46.75** *(2/5)* | **97.57** *(5/5)* | `4.8 ms` |
| **`rua-rl-offline`** | `S1+S0 · RL` | `Offline` | **20.736** | **6/35** | **46.82** *(2/5)* | **80.93** *(4/5)* | `4.8 ms` |

Both controllers share the exact same **`server.py` (`evolabs.vtla.policy.v1`, `28.57 Hz`)** and hot-pluggable task-skill router, reusing the shared modules already in this repository (`baselines/rua/` for RUA FK/IK + cerebellum + VLM planner, `envs/s1_dex_s0_vec/` for Residual PPO model & tactile feature primitives, and `baselines/act/act_policy_server.py` for frozen `ACT-Touch`) with zero code duplication and zero privileged simulator state.

---

## Architecture & Module Layout

```text
baselines/rua_rl/
├── server.py          # Unified evolabs.vtla.policy.v1 WebSocket server + public-prompt task router (S1–S7)
├── rl_controllers.py  # Generic 28.57 Hz SingleArmResidualBackend (S2/S3) & BimanualResidualBackend (S4/S5)
├── s1_controller.py   # S1 step-0 RGB can/pad localizer + Arm E2 Residual PPO inference backend
├── s2_vis.py          # S2 step-0 public head_left RGB localizer (cyan prism + return_tray)
├── s3_vis.py          # S3 step-0 public head_left RGB localizer (socket + peg_tray, pre-blackout)
├── s4_vis.py          # S4 step-0 public head_left RGB localizer (bottle cap)
├── s4_controller.py   # S4 visual-aligned bimanual unscrewing fallback skill with tactile force-cap guard
├── s5_vis.py          # S5 step-0 public head_left RGB localizer (cracker box + place_bin)
├── s6_vis.py          # S6 step-0 public head_left RGB localizer (teal cup_a + terracotta cup_b)
├── s6_controller.py   # S6 bimanual VBD deformable cup-nesting skill with 16.5 N tactile backoff guard
├── Dockerfile         # Unified O6 build (from repo root) for both offline (S1+S0 · RL) and online (S2+S1+S0 · RL)
├── l20/               # Standalone L20 (ar508_l20_bimanual.v1, 46-DoF, 5x12x6 tactile) RUA + RL offline server
│   ├── l20_server.py      # Unified L20 28.57 Hz WebSocket server (S1/S5 GRU Residual PPO + S6/S7 skills)
│   ├── l20_common.py      # 46-DoF joint bounds, L20 5x12x6 tactile features & 149-D / 297-D Actor obs builders
│   ├── l20_kinematics.py  # AR5-08 + LinkerHand L20 wrist FK/IK chains (reuses baselines/rua/kinematics.py)
│   ├── l20_ppo_model.py   # Asymmetric GRU ResidualActorCritic + RunningMeanStd for 23-DoF / 46-DoF control
│   ├── l20_s1_vis.py      # Step-0 public head_left RGB localizer for S1 (can + landing pad)
│   ├── l20_s6_skill.py    # 46-DoF visual-aligned VBD cup-nesting skill with 14 N flexion tactile backoff
│   ├── l20_s7_skill.py    # 46-DoF zero-leakage blind soft-ball tactile sweep-and-grasp skill (reuses L20 FK/IK)
│   └── Dockerfile         # Offline L20 container build from repo root (ar508_l20_bimanual.v1)
└── README.md
```

### Hot-Pluggable Task Routing (`route_task(prompt)`)

On step 0 of every episode, `server.py` inspects only the public natural-language `prompt` and dispatches to the matching backend if its checkpoint files are present, falling back transparently to Hybrid RUA (`no_llm_ablation` in `--mode offline`, VLM planner in `--mode online`) for any task without mounted weights:

| Task | Direct Backend (when checkpoints mounted) | Expected Checkpoint Files (`VTLA_RUA_RL_CKPT_ROOT`) |
|---|---|---|
| **S1** `s1_grasp_slip_recovery` | `S1ArmE2Backend` (`s1_controller.py`) | `s1/bc_base_heavy.pt`, `s1/vis_ik_grid_s1.pt`, `s1/armE2_vis_tactile/s1_residual_ppo_best.pt` |
| **S2** `s2_inhand_reorient` | `SingleArmResidualBackend` (`rl_controllers.py` + `s2_vis.py`) | `s2/u_nom_s2.pt`, `s2/vis_ik_grid_s2.pt`, `s2/s2_residual_ppo_best.pt` |
| **S3** `s3_blind_insertion` | `SingleArmResidualBackend` (`rl_controllers.py` + `s3_vis.py`) | `s3/u_nom_s3.pt`, `s3/vis_ik_grid_s3.pt`, `s3/s3_residual_ppo_best.pt` |
| **S4** `s4_bimanual_screw` | `BimanualResidualBackend` or `S4BimanualSkillBackend` | `s4/u_nom_s4.pt`, `s4/vis_ik_grid_s4.pt`, `[s4/s4_residual_ppo_best.pt]` |
| **S5** `s5_tactile_handover` | `BimanualResidualBackend` (`s5_tactile_guard=True`) | `s5/u_nom_s5.pt`, `s5/vis_ik_grid_s5.pt`, `s5/s5_residual_ppo_best.pt` |
| **S6** `s6_vbd_cup_stack` | `S6BimanualSkillBackend` (`s6_controller.py` + `s6_vis.py`) | `s6/u_nom_s6.pt`, `s6/vis_ik_grid_s6.pt`, `[s6/dq_l_bias_s6.pt]` |
| **S7** `s7_vbd_blind_ball_grasp` | Hybrid RUA (`baselines/rua/skills.py` + `gemini_brain.py`) | Frozen O6 `ACT-Touch` checkpoint (`CHECKPOINT_PATH=/opt/models/best.pt`) |

> **Training your own S1 Residual PPO checkpoint**: Use the public 64-env GPU training environment in [envs/s1_dex_s0_vec/](../../envs/s1_dex_s0_vec/README.md) (strictly isolated to public training seeds `[1, 19999]`).

---

## Build, Self-Check & Local Closed-Loop Evaluation

Run `docker build` from the **repository root** (`.`):

```bash
# 1. Build Offline RUA+RL (S1+S0 · RL, air-gapped)
docker build -f baselines/rua_rl/Dockerfile \
  --build-arg CHECKPOINT_FILE=checkpoints/act_touch_o6/best.pt \
  --build-arg RL_CKPT_DIR=checkpoints/rua_rl_o6 \
  --build-arg RUA_RL_MODE=offline \
  --build-arg VTLA_NETWORK=offline \
  --build-arg RUA_MAX_LLM_CALLS=0 \
  --build-arg MODEL_NAME=rua-rl-offline \
  -t my-rua-rl-offline:v5 .

# 2. Build Online RUA+RL (S2+S1+S0 · RL, external VLM planner on RUA tasks)
docker build -f baselines/rua_rl/Dockerfile \
  --build-arg CHECKPOINT_FILE=checkpoints/act_touch_o6/best.pt \
  --build-arg RL_CKPT_DIR=checkpoints/rua_rl_o6 \
  --build-arg RUA_RL_MODE=online \
  --build-arg VTLA_NETWORK=internet \
  --build-arg RUA_MAX_LLM_CALLS=10 \
  --build-arg MODEL_NAME=rua-rl-online-vlm \
  -t my-rua-rl-online:v5 .

# 3. Verify OCI labels, non-root sandbox & WebSocket handshake
vtla-policy-check my-rua-rl-offline:v5 --contract ar508_o6_bimanual.v1 --steps 20 --gpus '"device=0"'

# 4. Local closed-loop O6 S1–S7 evaluation (public dev seeds, no login required)
docker run --rm -d --name rua-rl-local --gpus all --network none --read-only --tmpfs /tmp:size=1g \
  --user 65532:65532 -p 127.0.0.1:8000:8000 my-rua-rl-offline:v5

docker run --rm --gpus all --network host \
  -v "$PWD/vtla_eval_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_o6_bimanual.v1 \
  --tasks all --episodes 5 --out /out

docker rm -f rua-rl-local
```

> **Security Note**: Never bake API keys or private gateway URLs into a container image. For `--mode online`, inject `RUA_API_KEY` and `RUA_API_BASE` via a scoped, revocable gateway token (see [docs/agent-api-guide.zh-CN.md](../../docs/agent-api-guide.zh-CN.md)).

---

## LinkerHand L20 (`ar508_l20_bimanual.v1`, 46-DoF) Offline RUA + RL (`l20/`)

The `l20/` subdirectory extends the same modular paradigm to **46-DoF LinkerHand L20** (`5×12×6` bilateral tactile arrays, `28.57 Hz`), reusing `baselines/rua/kinematics.py` (with the L20 `z = 0.096 m` wrist flange) and `baselines/rua_rl/{s5_vis,s6_vis}.py`:

| Task | L20 Backend (`l20/l20_server.py`) | Expected Checkpoint Files (`L20_CKPT_DIR`) |
|---|---|---|
| **S1** `s1_grasp_slip_recovery` | `L20S1ResidualBackend` (23-DoF right arm+hand GRU Residual PPO) | `u_nom_s1_l20.pt`, `vis_ik_grid_s1_l20.pt`, `[s1_l20_best.pt]` |
| **S5** `s5_tactile_handover` | `L20S5ResidualBackend` (46-DoF bimanual tactile GRU Residual PPO) | `u_nom_s5_l20.pt`, `vis_ik_grid_s5_l20.pt`, `[s5_l20_best.pt]` |
| **S6** `s6_vbd_cup_stack` | `L20S6BimanualSkillBackend` (46-DoF visual-aligned VBD cup skill) | `u_nom_s6_l20.pt`, `vis_ik_grid_s6_l20.pt` |
| **S7** `s7_vbd_blind_ball_grasp` | `L20S7BlindBallBackend` (pure-NumPy FK/IK blind tactile sweep & cage) | None (zero checkpoint files required) |

> **Building L20 priors & training L20 `S1` / `S5` Residual PPO from scratch**: Use the public CPU prior builders (`build_l20_s{1,5,6}_prior.py`) and 128-env GPU MJWarp trainers (`train_l20_s{1,5}_ppo.py`) in [envs/l20_dex_s0_vec/](../../envs/l20_dex_s0_vec/README.md) (strictly isolated to public training seeds `[1, 19999]`).

```bash
# 1. Build Offline L20 RUA+RL container from repository root
docker build -f baselines/rua_rl/l20/Dockerfile \
  --build-arg L20_CKPT_DIR=checkpoints/rua_rl_l20 \
  --build-arg MODEL_NAME=rua-rl-offline-l20 \
  --build-arg MODEL_VERSION=l20-v1.0 \
  -t my-rua-rl-l20:v1 .

# 2. Verify OCI labels, non-root read-only sandbox & 46-DoF handshake
vtla-policy-check my-rua-rl-l20:v1 --contract ar508_l20_bimanual.v1 --steps 20 --gpus '"device=0"'

# 3. Local closed-loop L20 S1–S7 evaluation (public dev seeds)
docker run --rm -d --name rua-rl-l20-local --gpus all --network none --read-only --tmpfs /tmp:size=1g \
  --user 65532:65532 -p 127.0.0.1:8000:8000 my-rua-rl-l20:v1

docker run --rm --gpus all --network host \
  -v "$PWD/vtla_eval_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_l20_bimanual.v1 \
  --tasks all --episodes 5 --out /out

docker rm -f rua-rl-l20-local
```
