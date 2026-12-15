# VTLA-Bench: Bimanual Dexterous Visuo-Tactile-Language-Action Benchmark

[![CI](https://github.com/luban-arena/vtla-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/luban-arena/vtla-bench/actions/workflows/ci.yml)
[![Live Leaderboard](https://img.shields.io/badge/Leaderboard-bench.luban.tech-0f766e)](https://bench.luban.tech)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-vtla--bench--dataset-f59e0b)](https://huggingface.co/datasets/luban-arena/vtla-bench-dataset)
[![HF Assets](https://img.shields.io/badge/%F0%9F%A4%97%20Assets-vtla--bench--assets-d97706)](https://huggingface.co/datasets/luban-arena/vtla-bench-assets)
[![ModelScope](https://img.shields.io/badge/ModelScope-vtla--bench--dataset-6366f1)](https://modelscope.cn/datasets/luban-arena/vtla-bench-dataset)
[![License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![Docs: CC-BY-4.0](https://img.shields.io/badge/Docs%20License-CC--BY--4.0-lightgrey.svg)](docs/LICENSE.md)

<p align="center">
  <img src="assets/vtla_bench_7scenes.jpg" alt="VTLA-Bench Seven-Scene Manipulation Suite (S1–S7)" width="100%">
</p>

**VTLA-Bench** is a standardized benchmark and blind-evaluation arena for bimanual dexterous manipulation with high-resolution piezoresistive tactile sensing across **ROKAE AR5-08** dual 7-DoF arms paired with **LinkerHand L20** dual 16-DoF hands (**`ar508_l20_bimanual.v1`**, **46-DoF**, `5 × 12 × 6` fingertip tactile arrays) and **LinkerHand O6** dual 6-DoF hands (**`ar508_o6_bimanual.v1`**, **26-DoF**, `5 × 10 × 4` fingertip tactile arrays center-padded to canonical `12 × 6`), with **3** RGB cameras.

- **Live Blind-Evaluation Arena**: https://bench.luban.tech
- **Official Training Datasets (L20 46-DoF & O6 26-DoF, 350 + 350 demos, S1–S7)**: [Hugging Face](https://huggingface.co/datasets/luban-arena/vtla-bench-dataset) · [ModelScope](https://modelscope.cn/datasets/luban-arena/vtla-bench-dataset)
- **Public Simulation & VBD Tactile Assets (OpenUSD Robots/Parts + 10-Finger VBD Elastomer Mesh)**: [Hugging Face (`vtla-bench-assets`)](https://huggingface.co/datasets/luban-arena/vtla-bench-assets) · [Isaac Lab-Arena Plugin (`vtla-bench-arena`)](https://github.com/luban-arena/vtla-bench-arena)
- **中文参赛与协议文档**: [docs/quickstart.zh-CN.md](docs/quickstart.zh-CN.md) · [docs/spec.zh-CN.md](docs/spec.zh-CN.md) · [docs/agent-api-guide.zh-CN.md](docs/agent-api-guide.zh-CN.md) · [docs/agentic-policy-guide.zh-CN.md](docs/agentic-policy-guide.zh-CN.md)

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
| **S6** | `s6_vbd_cup_stack` | Nesting deformable thin-shell paper cups (Newton VBD) | Delicate grasp force without crushing |
| **S7** | `s7_vbd_blind_ball_grasp` | Blind grasping a soft therapy ball through a 3-layer real-physics bristle mystery-box curtain (Newton 1.5.1 VBD, `<=0.05%` pre-lift ball RGB visibility) | True blind tactile search & compliance |

### Scoring Rule (`seven-scene-0.3.1`)
Each episode is scored on `[0, 100]`:
- **Base Progress (`0–30`)**: Continuous stage progress `30 × P`.
- **Completion (`+60`)**: Awarded when all task success predicates hold without safety or protocol violations.
- **Quality (`+10`)**: Smoothness, force margin, and compliance quality on passing episodes.
- **Violation Grading**: Any sustained safety (`>50ms` force/penetration limit) or protocol violation forfeits completion & quality points and applies a `0.5×` (single category) or `0.25×` (both) multiplier to progress.

---

## Official Baselines (Live Blind Evaluation at `bench.luban.tech`)

All official baselines are trained strictly offline on the public 350-episode dataset (50 demos/task) with matched architectures and regularization for Vision vs. Vision+Touch ablations. Live scores are tracked at https://bench.luban.tech.

### Active Unified Multi-Hand Suite: `l20-bimanual-v1.1-hidden@2026-12` (`L20 · 46-DoF` & `O6 · 26-DoF`)

`v1.1` unifies **LinkerHand L20 (`ar508_l20_bimanual.v1`, 46-DoF)** and **LinkerHand O6 (`ar508_o6_bimanual.v1`, 26-DoF)** evaluation under a single active suite, adds dynamic target-can binding on `S1`, and upgrades `S7` to a **zero-clipping 90-bristle dynamic spring-hinge silicone mystery-box curtain** (`Newton 1.5.1 SolverVBD`, audited `<= 0.024%` pre-lift ball RGB visibility across all 3 cameras while keeping `judge_hash = 9b843cc44fdd0726` unchanged):

| Model | Embodiment | Modalities | Overall `J` | S1 | S2 | S3 | S4 | S5 | S6 | S7 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Scripted Oracle Ref* | *L20 / O6* | *Privileged Simulation* | *95.0* | — | — | — | — | — | — | *95.00* |
| **ACT-Touch** | L20 (`46-DoF`) | Vision + Proprio + Tactile | **6.317** | 1.95 | 0.90 | **0.90** | **4.12** | **26.14** | **6.15** | **4.05** |
| **ACT-Vision** | O6 (`26-DoF`) | Vision + Proprio | **4.039** | **2.17** | **1.80** | **1.80** | 1.35 | **3.90** | 2.25 | **15.00** |
| **ACT-Touch** | O6 (`26-DoF`) | Vision + Proprio + Tactile | **3.954** | 1.57 | **1.80** | **1.80** | **1.57** | 1.27 | **4.65** | **15.00** |
| **DiffPol-Touch** | O6 (`26-DoF`) | Vision + Proprio + Tactile | **2.936** | **0.60** | **1.20** | 0.45 | 0.23 | **0.82** | 2.25 | **15.00** |
| **SmolVLA-Touch** | O6 (`26-DoF`) | Vision + Proprio + Tactile | **2.646** | 1.12 | **1.80** | 0.90 | 0.90 | 1.27 | **4.65** | 7.88 |
| **DiffPol-Vision** | O6 (`26-DoF`) | Vision + Proprio | **2.368** | 0.00 | **1.20** | **0.90** | **1.12** | 0.45 | **2.55** | 10.35 |
| **ACT-Vision** | L20 (`46-DoF`) | Vision + Proprio | **1.982** | **3.30** | 1.50 | **0.90** | 0.45 | 1.20 | 3.00 | 3.52 |
| **SmolVLA-Vision** | L20 (`46-DoF`) | Vision + Proprio | **1.414** | 1.50 | **1.80** | 0.45 | 0.00 | 1.05 | 1.95 | 3.15 |
| **SmolVLA-Touch** | L20 (`46-DoF`) | Vision + Proprio + Tactile | **0.836** | 0.00 | 0.60 | 0.00 | 1.35 | 0.45 | 0.45 | 3.00 |
| **DiffPol-Touch** | L20 (`46-DoF`) | Vision + Proprio + Tactile | **0.686** | 0.00 | 0.00 | 0.00 | **0.45** | 0.00 | **1.35** | **3.00** |
| **DiffPol-Vision** | L20 (`46-DoF`) | Vision + Proprio | **0.579** | 0.30 | 0.90 | 0.00 | 0.00 | 0.00 | 0.00 | 2.85 |

### Archived `v1.0` Suite: `l20-bimanual-v1-hidden@2026-11` (`3×2` Matrix)

| Model | Modalities | Overall `J` | S1 | S2 | S3 | S4 | S5 | S6 | S7 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Scripted Oracle Ref* | *Privileged Simulation* | *95.3* | — | — | — | — | — | — | — |
| **ACT-Vision** | Vision + Proprio | **10.199** | 0.00 | 1.20 | **1.57** | 0.45 | 4.65 | 3.45 | **60.07** |
| **ACT-Touch** | Vision + Proprio + Tactile | **9.338** | **3.08** | **1.80** | 0.90 | **0.90** | **25.31** | **6.15** | 27.23 |
| **SmolVLA-Touch** | Vision + Proprio + Tactile | **1.575** | **0.90** | **1.50** | 0.00 | 0.68 | **0.60** | 1.35 | **6.00** |
| **SmolVLA-Vision** | Vision + Proprio | **1.543** | 0.00 | 0.60 | 0.00 | **1.12** | 0.00 | **5.33** | 3.75 |
| **DiffPol-Touch** | Vision + Proprio + Tactile | **0.857** | 0.00 | 0.00 | **0.45** | 0.00 | 0.00 | **2.25** | 3.30 |
| **DiffPol-Vision** | Vision + Proprio | **0.836** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **2.25** | **3.60** |

> **Key Takeaways & Arena Telemetry**:
> - On the unified `v1.1` suite (`l20-bimanual-v1.1-hidden@2026-12`), **`ACT-Touch (L20)` (`6.317`) outperforms `ACT-Vision (L20)` (`1.982`) by +219% overall** (`S5: 26.14 vs. 1.20`, `S4: 4.12 vs. 0.45`, `S6: 6.15 vs. 3.00`, `S7: 4.05 vs. 3.52`), **`DiffPol-Touch (O6)` (`2.936`) exceeds `DiffPol-Vision (O6)` (`2.368`) by +24%** (`S7: 15.00 vs. 10.35`), and `ACT-Touch (O6)` doubles `S6` deformable cup nesting (`4.65 vs. 2.25`).
> - Closed-loop VBD deformable tasks (`S6`, `S7`) run with `vbd_soft_contact=True` tactile parity and captured Warp CUDA Graphs (`6.7×–11.1×` substep speedup with `<0.04 mm` physical parity), reporting completed task counts (`passed`), episode simulation duration (`sim_s`), policy round-trip inference latency (`lat_ms`), embodiment badge (`L20` vs. `O6`), and network mode (`Offline` vs. `Online / API`).

---

## Repository Structure

```text
├── assets/                    # Benchmark visual overview
├── starter/                   # Minimal evolabs.vtla.policy.v1 WebSocket starter & Agent API adapter
│   ├── Dockerfile
│   ├── server.py
│   ├── agent_api/             # Zero-GPU async HTTP(S) VLM/Agent API adapter (Online / API mode)
│   ├── ar508_l20_bimanual.v1.json
│   ├── ar508_o6_bimanual.v1.json
│   └── verify_policy_protocol.py
├── baselines/                 # Official 3×2 baseline models (ACT, Diffusion Policy & SmolVLA)
│   ├── README.md
│   ├── act/                   # train_act_touch.py, act_policy_server.py, Dockerfile.act
│   ├── diffusion/             # train_diffusion_policy.py, diffusion_policy_server.py, Dockerfile.diffusion
│   └── smolvla/               # train_smolvla_touch.py, smolvla_policy_server.py, Dockerfile.smolvla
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
huggingface-cli download --repo-type dataset luban-arena/vtla-bench-dataset --exclude "o6/*" --local-dir ./vtla_data
huggingface-cli download --repo-type dataset luban-arena/vtla-bench-dataset --include "o6/*" --local-dir ./vtla_data_o6
huggingface-cli download --repo-type dataset luban-arena/vtla-bench-assets --local-dir ./vtla_assets

# Option B: ModelScope CLI (China Mirror — L20 31.57 GiB & O6 21.96 GiB Datasets)
pip install -U modelscope
modelscope download --dataset luban-arena/vtla-bench-dataset --exclude "o6/*" --local_dir ./vtla_data
modelscope download --dataset luban-arena/vtla-bench-dataset --include "o6/*" --local_dir ./vtla_data_o6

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

### 4. Train & Submit an Official Baseline or Agent API Policy
See [baselines/README.md](baselines/README.md) for `ACT`, `Diffusion Policy`, and `SmolVLA` (`Touch` vs. `Vision` 3×2 matrix) training commands, and [docs/agent-api-guide.zh-CN.md](docs/agent-api-guide.zh-CN.md) for submitting external VLM/Agent API adapters (`Online / API`) to https://bench.luban.tech.

### 5. Paired Tactile Masking (`TRI`) & Perturbation Proxy
Use `scripts/tactile_perturb_proxy.py` to interpose zero-masking (`--mode masked`), 7-channel `L1`/`L2` tactile degradations (`noise`, `gain`, `bias`, `failure`, `delay`, `dropout`, `deadband`), or OOD shifts transparently on any `evolabs.vtla.policy.v1` WebSocket policy server:
```bash
python3 scripts/tactile_perturb_proxy.py \
  --port 8000 --upstream ws://127.0.0.1:8001 \
  --mode perturb --factor noise --level L2 --seeds 1,2,3,4,5
```

---

## Citation

If you find VTLA-Bench or its baselines useful in your research, please cite:

```bibtex
@misc{vtlabench2026evolabs,
  title        = {VTLA-Bench: A Bimanual Dexterous Manipulation Benchmark with Piezoresistive Tactile Sensing},
  author       = {EvoLabs Team},
  year         = {2026},
  howpublished = {\url{https://bench.luban.tech}},
  note         = {GitHub: \url{https://github.com/luban-arena/vtla-bench}}
}
```

## License & Attribution

- **Code** (`starter/`, `baselines/`, `scripts/`, `src/`, `tests/`): [Apache License 2.0](LICENSE) (`Copyright 2026 EvoLabs`).
- **Public Documentation** (`docs/`): [CC-BY-4.0](docs/LICENSE.md).
- **Third-Party Notices**: See [NOTICE](NOTICE) for attributions to OpenPI (Apache-2.0), `msgpack-numpy` (BSD-3-Clause), LeRobot (Apache-2.0), and SmolVLM2 (Apache-2.0).
