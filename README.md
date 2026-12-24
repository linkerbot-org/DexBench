# LinkerBot DexGauge

> **Suite Positioning (`v1.1`)**: **LinkerBot DexGauge** evaluates contact-rich multi-finger dexterous manipulation across **all three hierarchy layers — S2 Agents, S1 Visuomotor Policies, and the new 100 / 200 Hz Dex System 0 Reflex Track** — keeping 100% backward compatibility with `evolabs.vtla.policy.v1`, `ghcr.io/luban-arena/vtla-sim:v1.4.0`, and all historical leaderboard scores.
> **Scope Note**: Tabletop bimanual/single-arm dexterous contact layer (**LinkerHand L20 / O6**), not bipedal whole-body locomotion. See [docs/dex-system0-track.zh-CN.md](docs/dex-system0-track.zh-CN.md) for the **100 / 200 Hz camera-free Dex System 0 track** (`--track s0 --control-hz 200`).

[![arXiv](https://img.shields.io/badge/arXiv-2612.38303-b31b1b.svg)](https://arxiv.org/abs/2612.38303?context=cs.RO)
[![CI](https://github.com/linkerbot-org/DexGauge/actions/workflows/ci.yml/badge.svg)](https://github.com/linkerbot-org/DexGauge/actions/workflows/ci.yml)
[![Live Leaderboard](https://img.shields.io/badge/Leaderboard-bench.luban.tech-0f766e)](https://bench.luban.tech)
[![Local Eval Image](https://img.shields.io/badge/GHCR-vtla--sim%3Av1.4.0-14b8a6)](https://github.com/orgs/luban-arena/packages/container/package/vtla-sim)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-DexGaugeDataset-f59e0b)](https://huggingface.co/datasets/luban-arena/DexGaugeDataset)
[![HF Assets](https://img.shields.io/badge/%F0%9F%A4%97%20Assets-DexGaugeAsset-d97706)](https://huggingface.co/datasets/luban-arena/DexGaugeAsset)
[![ModelScope](https://img.shields.io/badge/ModelScope-DexGaugeDataset-6366f1)](https://modelscope.cn/datasets/luban-arena/DexGaugeDataset)
[![License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![Docs: CC-BY-4.0](https://img.shields.io/badge/Docs%20License-CC--BY--4.0-lightgrey.svg)](docs/LICENSE.md)

<p align="center">
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="assets/vtla_bench_7scenes.jpg" alt="LinkerBot DexGauge Seven-Scene Manipulation Suite (S1–S7)" width="100%">
</p>

**LinkerBot DexGauge** is a standardized benchmark and blind-evaluation arena for bimanual dexterous manipulation with high-resolution piezoresistive tactile sensing across **ROKAE AR5-08** dual 7-DoF arms paired with **LinkerHand L20** dual 16-DoF hands (**`ar508_l20_bimanual.v1`**, **46-DoF**, `5 × 12 × 6` fingertip tactile arrays) and **LinkerHand O6** dual 6-DoF hands (**`ar508_o6_bimanual.v1`**, **26-DoF**, `5 × 10 × 4` fingertip tactile arrays center-padded to canonical `12 × 6`), with **3** RGB cameras.

- **Paper**: [arXiv:2612.38303](https://arxiv.org/abs/2612.38303?context=cs.RO) · [PDF](https://arxiv.org/pdf/2612.38303)
- **Live Blind-Evaluation Arena**: https://bench.luban.tech
- **Public Local Closed-Loop Simulator Image (No Login Required, Dev Seeds)**: `docker pull ghcr.io/luban-arena/vtla-sim:v1.4.0` (`:latest`)
- **Public RL Train VecEnvs (GPU MJWarp, Hidden Eval Isolated)**: [envs/s1_dex_s0_vec/](envs/s1_dex_s0_vec/README.md) (`O6 · 26-DoF`, `S1`, `28.57 / 100 / 200 Hz`) · [envs/l20_dex_s0_vec/](envs/l20_dex_s0_vec/README.md) (`L20 · 46-DoF`, `S1` & `S5` Residual PPO + `S1/S5/S6` prior builders)
- **Official Training Datasets (L20 46-DoF & O6 26-DoF, 350 + 350 demos, S1–S7)**: [Hugging Face (`DexGaugeDataset`)](https://huggingface.co/datasets/luban-arena/DexGaugeDataset) · [ModelScope (`DexGaugeDataset`)](https://modelscope.cn/datasets/luban-arena/DexGaugeDataset)
- **Public Simulation & VBD Tactile Assets (OpenUSD Robots/Parts + 10-Finger VBD Elastomer Mesh)**: [Hugging Face (`DexGaugeAsset`)](https://huggingface.co/datasets/luban-arena/DexGaugeAsset) · [Isaac Lab-Arena Plugin (`DexGauge-Arena`)](https://github.com/linkerbot-org/DexGauge-Arena)
- **中文参赛与协议文档**: [Dex System 0 高频赛道规格](docs/dex-system0-track.zh-CN.md) · [docs/quickstart.zh-CN.md](docs/quickstart.zh-CN.md) · [docs/spec.zh-CN.md](docs/spec.zh-CN.md) · [docs/agent-api-guide.zh-CN.md](docs/agent-api-guide.zh-CN.md) · [docs/agentic-policy-guide.zh-CN.md](docs/agentic-policy-guide.zh-CN.md)

---

## Seven-Scene Benchmark Suite (`S1–S7`)

Every submission is blindly evaluated across **35 hidden episodes** (5 randomized seeds per task) in an offline, read-only container sandbox with zero privileged truth exposed at inference time.

| ID | Task | Core Challenge | Primary Modality Dependency |
|---|---|---|---|
| **S1** | `s1_grasp_slip_recovery` | Gentle can grasp + arrest sudden downward load impulse | Slip detection & force regulation |
| **S2** | `s2_inhand_reorient` | In-hand `+90°` cylindrical reorientation without drop | Multi-finger contact gaiting |
| **S3** | `s3_blind_insertion` | Peg-in-hole insertion under full camera blackout | Pure tactile + proprioceptive localization |
| **S4** | `s4_bimanual_screw` | Bimanual bottle-cap unscrewing with coordinated torque | Bilateral shear & wrist-finger coordination |
| **S5** | `s5_tactile_handover` | Mid-air bimanual baton handover triggered by contact | Load-transfer tactile timing |
| **S6** | `s6_vbd_cup_stack` | Bimanual mid-air nesting of deformable thin-shell craft cups (Newton VBD) | Bilateral delicate grasp force without crushing |
| **S7** | `s7_vbd_blind_ball_grasp` | Blind grasping a soft therapy ball through a 3-layer real-physics bristle mystery-box curtain (Newton 1.5.1 VBD, `<=0.05%` pre-lift ball RGB visibility) | True blind tactile search & compliance |

### Scoring Rule (`seven-scene-0.3.2`, `judge_hash = 2fa1eb0eba036454`)
Each episode is scored on `[0, 100]`:
- **Base Progress (`0–30`)**: Continuous stage progress `30 × P`.
- **Completion (`+60`)**: Awarded when all task success predicates hold without safety or protocol violations.
- **Quality (`+10`)**: Smoothness, force margin, and compliance quality on passing episodes.
- **Violation Grading**: Any sustained safety (`>50ms` force/penetration/crush limit) or protocol violation forfeits completion & quality points and applies a `0.5×` (single category) or `0.25×` (both) multiplier to progress. `policy_fault` scores `0.0` and remains in the evaluated denominator.

---

## Official Baselines & Live Standings (`bench.luban.tech`)

All 12 official BC/VLA baselines are trained strictly offline on the public 350-episode dataset (50 demos/task) with matched architectures and regularization for Vision vs. Vision+Touch ablations, running in air-gapped **`Offline`** mode (the default unless `LABEL org.evolabs.vtla.network="internet"` is explicitly declared). Five additional O6 **Robot-Use Agent (`RUA` & `RUA + RL`)** submissions (`Offline` rule-scheduled / Residual-PPO hybrids and `Online / API` VLM-guided controllers) are evaluated on the same hidden suite (`seven-scene-0.3.2`, `judge_hash = 2fa1eb0eba036454`). Live standings (17 entries) are tracked at https://bench.luban.tech.

### Active Unified Multi-Hand Suite: `l20-bimanual-v1.1-hidden@2026-12` (`L20 · 46-DoF` & `O6 · 26-DoF`)

`v1.1` unifies **LinkerHand L20 (`ar508_l20_bimanual.v1`, 46-DoF)** and **LinkerHand O6 (`ar508_o6_bimanual.v1`, 26-DoF)** evaluation under a single active suite (`seven-scene-0.3.2`, `judge_hash = 2fa1eb0eba036454`), aligns bimanual airborne cup-nesting (`S6`), dynamic any-can target binding (`S1`), `TabletopAuthority` collision hygiene, and upgrades `S7` to a **zero-clipping 90-bristle dynamic spring-hinge silicone mystery-box curtain** (`Newton 1.5.1 SolverVBD`, audited `<= 0.024%` pre-lift ball RGB visibility across all 3 cameras):

| Model | Arch Layer | Embodiment | Mode | Modalities / Type | Overall `J` | S1 | S2 | S3 | S4 | S5 | S6 | S7 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Scripted Oracle Ref* | *Oracle* | *L20 / O6* | *Ref* | *Privileged Simulation* | *95.0* | — | — | — | — | — | — | *95.00* |
| **rua-rl-online-gemini4neon** | `S2+S1+S0 · RL` | O6 (`26-DoF`) | `Online / API` | RUA+RL (VLM + Step-0 RGB/ACT + Tactile PPO & Skills) | **22.042** | 2.25 | **3.00** | 1.57 | **2.70** | 0.45 | 46.75 *(2/5)* | **97.57** *(5/5)* |
| **rua-rl-offline** | `S1+S0 · RL` | O6 (`26-DoF`) | `Offline` | RUA+RL (Step-0 RGB/ACT + Tactile PPO & Skills) | **20.736** | **3.38** | **3.00** | **7.65** | 2.48 | 0.90 | **46.82** *(2/5)* | 80.93 *(4/5)* |
| **hybrid-rua-no-llm** | `S1+S0` | O6 (`26-DoF`) | `Offline` | Hybrid RUA (Rules + ACT-Touch + Skills) | **15.575** | 3.00 | 1.80 | 1.35 | 1.57 | 1.50 | 2.25 | 97.55 *(5/5)* |
| **hybrid-rua-gemini4neon** | `S2+S1+S0` | O6 (`26-DoF`) | `Online / API` | Hybrid RUA (VLM + ACT-Touch + Skills) | **14.301** | 0.00 | 0.00 | 0.45 | 0.00 | 0.00 | 2.25 | 97.40 *(5/5)* |
| **pure-rua-direct-gemini4neon** | `S2 · Agent` | O6 (`26-DoF`) | `Online / API` | Pure RUA (0-GPU VLM + Skills) | **9.314** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.12 | 64.07 *(3/5)* |
| **ACT-Vision** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | Vision + Proprio | **5.578** | 3.15 | 1.50 | 1.80 | 1.35 | 1.88 | 2.25 | 27.12 *(1/5)* |
| **ACT-Touch** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | Vision + Proprio + Tactile | **3.664** | 2.55 | 0.90 | 0.90 | 2.25 | **11.85** | 2.25 | 4.95 |
| **ACT-Touch** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | Vision + Proprio + Tactile | **3.279** | 2.77 | 1.80 | 0.90 | 1.12 | 1.35 | 2.25 | 12.75 |
| **ACT-Vision** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | Vision + Proprio | **2.046** | 3.30 | 1.80 | 0.90 | 0.90 | 1.20 | 1.57 | 4.65 |
| **DiffPol-Vision** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | Vision + Proprio | **2.046** | 0.60 | 1.80 | 0.00 | 0.00 | 0.82 | 1.80 | 9.30 |
| **SmolVLA-Touch** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | Vision + Proprio + Tactile | **1.671** | 1.12 | 1.20 | 1.35 | 0.68 | 1.50 | 1.35 | 4.50 |
| **SmolVLA-Vision** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | Vision + Proprio | **1.521** | 0.75 | 1.80 | 0.90 | 0.45 | 1.12 | 1.12 | 4.50 |
| **SmolVLA-Vision** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | Vision + Proprio | **1.446** | 0.90 | 1.20 | 0.45 | 0.00 | 0.23 | 1.95 | 5.40 |
| **DiffPol-Touch** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | Vision + Proprio + Tactile | **1.018** | 0.30 | 0.00 | 0.45 | 0.00 | 0.90 | 0.23 | 5.25 |
| **SmolVLA-Touch** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | Vision + Proprio + Tactile | **0.782** | 0.00 | 0.90 | 0.00 | 0.90 | 0.23 | 0.45 | 3.00 |
| **DiffPol-Vision** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | Vision + Proprio | **0.632** | 0.00 | 1.20 | 0.45 | 0.00 | 0.00 | 0.00 | 2.77 |
| **DiffPol-Touch** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | Vision + Proprio + Tactile | **0.536** | 0.00 | 0.30 | 0.00 | 0.45 | 0.00 | 0.00 | 3.00 |

### Dex System 0 Reference Ablation (`S1` · 140 Untouched Held-Out Episodes `30101–30120`)
*(Separate controlled reference study — not mixed into the 35-episode `G=verified` arena table above)*

On `s1_grasp_slip_recovery` (AR5-08 + O6, unmodified `seven-scene-0.3.2`, zero privileged leakage), decoupling **S1 visual localization** from **tactile System 0 Residual PPO** drives completion from `5%` to **`60%`** (`0/20` pre-load overgrip, `0/20` drop, `10×` literal `100.00` scores):
- **A · Phase-clean Prior (0-RL)**: `1/20 (5%)`, `mean_J = 10.85` · **E0 · Vision + Prior (0-RL)**: `2/20 (10%)`, `mean_J = 15.94`
- **B · Residual PPO-Proprio**: `4/20 (20%)`, `mean_J = 27.33` · **C · Run 12b Tactile Masked**: `0/20 (0%)`, `mean_J = 7.71` (`20/20` overgrip, `p=0.031` vs D)
- **D · Run 12b Blind Tactile**: `6/20 (30%)`, `mean_J = 37.97` (`Near 5/9 · Shifted 1/11`) · **E1 · Vision + Frozen Run 12b**: `4/20 (20%)`, `mean_J = 30.89`
- **E2 · Vision (S1) + Tactile Residual PPO (S0)**: **`12/20 (60%)`**, **`mean_J = 63.63`** (`Near 7/9 · Shifted 5/11`, `0/20` overgrip, `0/20` drop)
- **Native `200 Hz` `--track s0` (`40` paired seeds `30101–30120` + `30201–30220`, `v1.3.2`)**: Keeping a physics-equivalent hand EMA (`Run B`, `ema_hand=0.060`, `τ≈82 ms`) yields **`23/40 (57.5%)`**, `mean_J = 62.03`, `viol = 14/40`, `right_force_limit = 3/40` (vs `Arm E2 @ 28.57 Hz`: `20/40 (50.0%)`, `mean_J = 56.13`, `viol = 18/40`, `right_force_limit = 9/40`; median peak force `77.6→45.5 N`, `lat p50 = 1.30 ms`; `+7.5 pp`, McNemar `p=0.6636` not yet significant at `N=40`). On untouched `30201–30220` (`N=20`), `Run B` (`12/20`, `60%`) significantly outperforms an aggressive hand filter `Run A2` (`ema_hand=0.15`, `τ≈31 ms`, `4/20`, `20%`, McNemar `p=0.0386`, `ΔJ=+34.98`, perm `p=0.0274`). Full tables & trade-offs: [docs/dex-system0-track.zh-CN.md](docs/dex-system0-track.zh-CN.md).

> **Key Takeaways & Arena Telemetry**:
> - On the unified `v1.1` suite (`l20-bimanual-v1.1-hidden@2026-12`, `seven-scene-0.3.2`), the new modular **`RUA + RL` controllers** (`baselines/rua_rl/`) achieve the **first-ever blind completions on deformable bimanual cup-nesting (`S6`: `2/5` each, `46.75` / `46.82`)**, pushing **`rua-rl-online-gemini4neon`** (`S2+S1+S0 · RL`, `4.8 ms` avg latency) to **`J = 22.042` (`7/35` passed: `S6 2/5`, `S7 5/5`)** and air-gapped **`rua-rl-offline`** (`S1+S0 · RL`, `4.8 ms`) to **`J = 20.736` (`6/35` passed: `S6 2/5`, `S7 4/5`)**. Across all 5 RUA / RUA+RL controllers, `S7` reaches **22/25 completions**, while `S1–S5` still have `0` full passes on the hidden suite, leaving substantial headroom on contact-rich rigid/bimanual tasks.
> - Among pure offline imitation baselines, **`ACT-Touch (L20)` (`3.664`) outperforms `ACT-Vision (L20)` (`2.046`) by +79% overall** (`S5: 11.85 vs. 1.20`, `S4: 2.25 vs. 0.90`, `S6: 2.25 vs. 1.57`, `S7: 4.95 vs. 4.65`), **`SmolVLA-Touch (O6)` (`1.671`) exceeds `SmolVLA-Vision (O6)` (`1.521`) by +10%**, and **`ACT-Vision (O6)` (`5.578`)** achieves `1/5` completion on `S7` (`27.12`).
> - Closed-loop VBD deformable tasks (`S6`, `S7`) run with `vbd_soft_contact=True` tactile parity, `0.2 N` tactile deadband, `50 ms` crush debounce, and captured Warp CUDA Graphs (`6.7×–11.1×` substep speedup with `<0.04 mm` physical parity), reporting completed task counts (`passed`), episode simulation duration (`sim_s`), policy round-trip inference latency (`lat_ms`), embodiment badge (`L20` vs. `O6`), and network mode (`Offline` by default, or `Online / API` via explicit `org.evolabs.vtla.network="internet"` opt-in).

---

## Repository Structure

```text
├── envs/                      # Public sanitized GPU-vectorized RL Train VecEnvs (train-vs-hidden seed firewall)
│   ├── s1_dex_s0_vec/         # O6 (26-DoF) S1 64-env MJWarp Residual PPO env (28.57 / 100 / 200 Hz) + trainer + S0 server
│   └── l20_dex_s0_vec/        # L20 (46-DoF) S1 & S5 128-env MJWarp Residual PPO envs + trainers + S1/S5/S6 prior builders
├── assets/                    # Benchmark visual overview
├── starter/                   # Minimal evolabs.vtla.policy.v1 WebSocket starter & Agent API adapter
│   ├── Dockerfile
│   ├── server.py
│   ├── s0_reflex_server.py    # Dex System 0 camera-free 100/200 Hz proprio+tactile reflex starter
│   ├── agent_api/             # Zero-GPU async HTTP(S) VLM/Agent API adapter (Online / API mode)
│   ├── ar508_l20_bimanual.v1.json
│   ├── ar508_o6_bimanual.v1.json
│   └── verify_policy_protocol.py
├── baselines/                 # Official 3×2 BC/VLA baselines & RUA / RUA+RL reference controllers
│   ├── README.md
│   ├── act/                   # train_act_touch.py, act_policy_server.py, Dockerfile.act
│   ├── diffusion/             # train_diffusion_policy.py, diffusion_policy_server.py, Dockerfile.diffusion
│   ├── smolvla/               # train_smolvla_touch.py, smolvla_policy_server.py, Dockerfile.smolvla
│   ├── rua/                   # Hybrid RUA (Offline/Online) & 0-GPU Pure Direct RUA reference controllers
│   └── rua_rl/                # Modular RUA + RL S1–S7 controllers for O6 (26-DoF) and L20 (46-DoF, l20/)
├── scripts/                   # Dataset verification, stage segmentation, JPEG cache & tactile proxy
│   ├── verify_dataset.py
│   ├── generate_stages_json.py
│   ├── build_jpeg_cache.py
│   └── tactile_perturb_proxy.py
├── tools/vtla-policy-check/   # Static OCI + Docker sandbox security checker CLI (offline & internet)
├── src/vtla_bench/benchmark/  # Public scoring rules, S1–S7 YAML specs, judge & evidence modules
├── tests/                     # Pytest suite for public scoring rules & golden fixtures
├── docs/                      # Public Chinese spec, quickstart, Agent API & agentic policy guides
├── LICENSE                    # Apache License 2.0
└── NOTICE                     # Copyright & third-party attributions (OpenPI, msgpack-numpy, LeRobot, SmolVLM2)
```

---

## Quickstart

### 1. Install `vtla-bench` Scoring Library
```bash
pip install -e ".[test,protocol]"
pytest
```

### 2. Download & Verify Official Datasets & Simulation Assets (`v0.3.1-beta`, 700 Demos + OpenUSD/VBD Assets)
```bash
# Option A: Hugging Face CLI (Global — Datasets & OpenUSD/VBD Tactile Assets)
pip install -U "huggingface_hub[cli]"
huggingface-cli download --repo-type dataset luban-arena/DexGaugeDataset --exclude "o6/*" --local-dir ./vtla_data
huggingface-cli download --repo-type dataset luban-arena/DexGaugeDataset --include "o6/*" --local-dir ./vtla_data_o6
huggingface-cli download --repo-type dataset luban-arena/DexGaugeAsset --local-dir ./vtla_assets

# Option B: ModelScope CLI (China Mirror — L20 31.85 GiB & O6 21.87 GiB Datasets)
pip install -U modelscope
modelscope download --dataset luban-arena/DexGaugeDataset --exclude "o6/*" --local_dir ./vtla_data
modelscope download --dataset luban-arena/DexGaugeDataset --include "o6/*" --local_dir ./vtla_data_o6

# Unzip S1–S7 archives into ./vtla_data/<task_slug>/ (and ./vtla_data_o6/o6/<task_slug>/), then verify:
python3 scripts/verify_dataset.py --data-root ./vtla_data --expected-dof 46
python3 scripts/generate_stages_json.py ./vtla_data
python3 scripts/verify_dataset.py --data-root ./vtla_data_o6 --expected-dof 26
```

### 3. Run & Verify Starter Policy Containers (Offline or Online / Agent API)
```bash
# Option A: Minimal local policy container (offline sandbox)
docker build -t vtla-starter:v1 -f starter/Dockerfile starter/
docker run --rm -d --name vtla-starter --network none --read-only --tmpfs /tmp \
  -p 8000:8000 vtla-starter:v1
python3 starter/verify_policy_protocol.py --url ws://127.0.0.1:8000 --expect-tactile
docker rm -f vtla-starter

# Option B: Zero-GPU external VLM / LLM / Agent HTTP(S) API adapter (Online / API mode, 120s step budget)
docker build -t vtla-agent-api:v1 -f starter/agent_api/Dockerfile starter/agent_api/

# Full static OCI label, non-root UID, 30GB limit & sandbox protocol check
pip install -e ./tools/vtla-policy-check
vtla-policy-check vtla-starter:v1 --contract ar508_l20_bimanual.v1 --steps 10 --gpus none
```

### 4. Local Closed-Loop Evaluation (Public Dev Seeds — No Account or Submission Required)

Want to evaluate your policy or research prototype locally on your own GPU **without registering or submitting to the official leaderboard**? Pull our public GHCR simulator image (`ghcr.io/luban-arena/vtla-sim:v1.4.0` / `:latest`), which ships the full MJWarp + Newton 1.5.1 VBD physics stack, `seven-scene-0.3.2` judge, and `vtla_s1_s7_eval.local_eval` runner for both **L20 (`46-DoF`)** and **O6 (`26-DoF`)** (plus `--track s0 --control-hz 100|200` for Dex System 0):

```bash
# 1. Pull the public S1–S7 simulator image (no authentication required)
docker pull ghcr.io/luban-arena/vtla-sim:v1.4.0

# 2. Start your evolabs.vtla.policy.v1 WebSocket server on ws://127.0.0.1:8000,
#    then run full S1–S7 closed-loop evaluation on public dev seeds (20261..20265):
docker run --rm --gpus all --network host \
  -v "$PWD/vtla_eval_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_l20_bimanual.v1 \
  --tasks all --episodes 5 --out /out
```

- **Switch hand embodiment**: pass `--embodiment ar508_o6_bimanual.v1` for LinkerHand O6 (`26-DoF`).
- **Dex System 0 high-frequency track**: pass `--track s0 --control-hz 200 --tasks s1` (camera-free proprio + tactile reflex at 100 / 200 Hz; see [docs/dex-system0-track.zh-CN.md](docs/dex-system0-track.zh-CN.md)).
- **Quick single-task iteration / Agent APIs / RGB videos**: pass `--tasks s1,s6,s7 --episodes 2`, `--request-timeout-s 120` (for remote VLM/Agent APIs), and `--record-rgb` to save 3-view RGB frames under `./vtla_eval_out/`.
- **Anti-leakage guarantee**: local runs use public development seeds (`--seed-base 20261`, tagged `local_dev_eval`); official hidden leaderboard seeds remain strictly isolated on https://bench.luban.tech.

### 5. Train & Submit an Official Baseline, RUA / RUA+RL Controller, or Agent API Policy
See [baselines/README.md](baselines/README.md) for `ACT`, `Diffusion Policy`, and `SmolVLA` (`Touch` vs. `Vision` 3×2 matrix) training commands, [baselines/rua/README.md](baselines/rua/README.md) for the O6 **Robot-Use Agent (RUA)** controllers (`hybrid-rua-no-llm`, `hybrid-rua-gemini4neon`, and 0-GPU `pure-rua-direct-gemini4neon`), [baselines/rua_rl/README.md](baselines/rua_rl/README.md) for the modular **RUA + RL** controllers (O6 `rua-rl-online-gemini4neon` / `rua-rl-offline` and 46-DoF L20 `l20/`), and [docs/agent-api-guide.zh-CN.md](docs/agent-api-guide.zh-CN.md) for submitting external VLM/Agent API adapters (`Online / API` via explicit `LABEL org.evolabs.vtla.network="internet"`) to https://bench.luban.tech.

### 6. Paired Tactile Masking (`TRI`) & Perturbation Proxy
Use `scripts/tactile_perturb_proxy.py` to interpose zero-masking (`--mode masked`), 7-channel `L1`/`L2` tactile degradations (`noise`, `gain`, `bias`, `failure`, `delay`, `dropout`, `deadband`), or OOD shifts transparently on any `evolabs.vtla.policy.v1` WebSocket policy server:
```bash
python3 scripts/tactile_perturb_proxy.py \
  --port 8000 --upstream ws://127.0.0.1:8001 \
  --mode perturb --factor noise --level L2 --seeds 1,2,3,4,5
```

---

## Community

Scan the QR code to join the **DexGauge WeChat Community** for benchmark updates, local evaluation support, and leaderboard discussion:

<p align="center">
  <img src="assets/wechat-dexgauge-qr.png" alt="DexGauge WeChat Community QR Code" width="180">
</p>

## Citation

If you find LinkerBot DexGauge or its baselines useful in your research, please cite our paper ([arXiv Abstract](https://arxiv.org/abs/2612.38303?context=cs.RO) · [arXiv PDF](https://arxiv.org/pdf/2612.38303)):

**Authors:** Langyong Shi, Pengfei Wang, Runru Zhang, Chengjin Pi, Yulong Zhao, Zhengxu Hou, Shuo Gao, Wenli Li, Lingfei Liao, Qiangang Zhu, Wei Cheng, Chaojie Dong, Xinyi Quan, Zixin Ye, Yongchao Huang, Chunle Gao, Yi He, Yuhang Li, Tongyu Wei, Zhiyu Sun, Huaxia Xia, Xiaoxiao Hu*

```bibtex
@misc{shi2026dexgauge,
  title         = {DexGauge: Benchmarking Dexterous Manipulation Beyond Task Success},
  author        = {Shi, Langyong and Wang, Pengfei and Zhang, Runru and Pi, Chengjin and Zhao, Yulong and Hou, Zhengxu and Gao, Shuo and Li, Wenli and Liao, Lingfei and Zhu, Qiangang and Cheng, Wei and Dong, Chaojie and Quan, Xinyi and Ye, Zixin and Huang, Yongchao and Gao, Chunle and He, Yi and Li, Yuhang and Wei, Tongyu and Sun, Zhiyu and Xia, Huaxia and Hu, Xiaoxiao},
  year          = {2026},
  eprint        = {2612.38303},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.38303}
}
```

## License & Attribution

- **Code** (`starter/`, `baselines/`, `scripts/`, `src/`, `tests/`, `tools/vtla-policy-check/`): [Apache License 2.0](LICENSE) (`Copyright 2026 EvoLabs`).
- **Public Documentation** (`docs/`): [CC-BY-4.0](docs/LICENSE.md).
- **Third-Party Notices**: See [NOTICE](NOTICE) for attributions to OpenPI (Apache-2.0), `msgpack-numpy` (BSD-3-Clause), LeRobot (Apache-2.0), and SmolVLM2 (Apache-2.0).
