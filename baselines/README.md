# LinkerBot DexGauge Official Baselines & Reference Controllers

This directory contains the complete training and `evolabs.vtla.policy.v1` inference server code for **LinkerBot DexGauge** across all three architectural tiers (**S1** visuomotor imitation, **S2 / Hybrid RUA** skill agents, and **RUA + RL** residual tactile control) on both **LinkerHand L20 (`ar508_l20_bimanual.v1`, 46-DoF, `5×12×6` tactile)** and **LinkerHand O6 (`ar508_o6_bimanual.v1`, 26-DoF, `5×10×4` tactile)**.

## Directory & Architecture Overview

| Directory | Reference Controllers | Arch Layer | Adaptation | Network Mode | Embodiments | Docs |
|---|---|---|---|---|---|---|
| [`act/`](act/) | `ACT-Touch` / `ACT-Vision` | `S1 · 28.6Hz` | `finetuned` | `Offline` | `L20 (46-DoF)`, `O6 (26-DoF)` | Below (§1–§3) |
| [`diffusion/`](diffusion/) | `DiffPol-Touch` / `DiffPol-Vision` | `S1 · 28.6Hz` | `finetuned` | `Offline` | `L20 (46-DoF)`, `O6 (26-DoF)` | Below (§1–§3) |
| [`smolvla/`](smolvla/) | `SmolVLA-Touch` / `SmolVLA-Vision` | `S1 · 28.6Hz` | `finetuned` | `Offline` | `L20 (46-DoF)`, `O6 (26-DoF)` | Below (§1–§3) |
| [`rua/`](rua/) | `hybrid-rua-no-llm`, `hybrid-rua-gemini4neon`, `pure-rua-direct-gemini4neon` (0-GPU) | `S1+S0` / `S2+S1+S0` / `S2 · Agent` | `finetuned` / `zero-shot` | `Offline` / `Online / API` | `O6 (26-DoF)` | [rua/README.md](rua/README.md) |
| [`rua_rl/`](rua_rl/) | `rua-rl-online-gemini4neon` (`J=22.042`), `rua-rl-offline` (`J=20.736`) | `S2+S1+S0 · RL` / `S1+S0 · RL` | `rl` | `Online / API` / `Offline` | `O6 (26-DoF)` | [rua_rl/README.md](rua_rl/README.md) |
| [`rua_rl/l20/`](rua_rl/l20/) | `rua-rl-offline-l20` (`S1/S5` GRU Residual PPO + `S6/S7` contact skills) | `S1+S0 · RL` | `rl` | `Offline` | `L20 (46-DoF)` | [rua_rl/README.md](rua_rl/README.md#linkerhand-l20-ar508_l20_bimanualv1-46-dof-offline-rua--rl-l20) |

### S1 Offline Imitation Matrix (`3×2` Vision vs. Touch)

All six S1 baseline policies are trained strictly offline on the **public 350-episode DexGauge dataset** (tasks `S1–S7`, 50 demos/task). Both **46-DoF `ar508_l20_bimanual.v1`** (`5×12×6` tactile) and **26-DoF `ar508_o6_bimanual.v1`** (`5×10×4` tactile, automatically center-padded to `12×6`) datasets and checkpoints are detected automatically from `traj.npz` / checkpoint `stats`:

| Baseline | Architecture | Modalities | Tactile Fusion Modes |
|---|---|---|---|
| **ACT-Touch** | ResNet18 + Tactile Encoder (32-dim) + CVAE Action Chunking | 46/26-DoF proprio + 3× RGB + Bilateral `5×12×6` Tactile | `concat` (contact-gated) or `token` (zero-anchored independent Transformer token) |
| **ACT-Vision** | ResNet18 + CVAE Action Chunking | 46/26-DoF proprio + 3× RGB | `--no-tactile` |
| **DiffPol-Touch** | 3× ResNet18 SpatialSoftmax + Tactile Encoder (32-dim) + 1D Conditional U-Net (DDIM) | 46/26-DoF proprio + 3× RGB + Bilateral `5×12×6` Tactile | `token` (zero-anchored FiLM `environment_state` conditioning) |
| **DiffPol-Vision** | 3× ResNet18 SpatialSoftmax + 1D Conditional U-Net (DDIM) | 46/26-DoF proprio + 3× RGB | `--no-tactile` |
| **SmolVLA-Touch** | SmolVLM2-500M + Tactile Encoder + Flow Matching Action Expert | 46/26-DoF proprio + 3× RGB + Bilateral `5×12×6` Tactile | `deep_expert` (33-site 16-layer Action-Expert adaLN FiLM), `expert`, `token`, or `concat` |
| **SmolVLA-Vision** | SmolVLM2-500M + Flow Matching | 46/26-DoF proprio + 3× RGB | `--no-tactile` |

---

## 1. Download & Verify the Official Dataset (L20 46-DoF & O6 26-DoF Cohorts, 350 + 350 = 700 Episodes)

The official dataset `luban-arena/DexGaugeDataset` (`v0.3.1-beta`, featuring the zero-clipping S7 P2 real-physics 90-bristle blind mystery-box curtain and subtask `stages.json` annotations) is publicly hosted on both **[Hugging Face](https://huggingface.co/datasets/luban-arena/DexGaugeDataset)** and **[ModelScope](https://modelscope.cn/datasets/luban-arena/DexGaugeDataset)** (public OpenUSD robot & 10-finger VBD elastomer tactile assets are also available at **[Hugging Face `DexGaugeAsset`](https://huggingface.co/datasets/luban-arena/DexGaugeAsset)**):

```bash
# Option A: Download via Hugging Face CLI (Global)
pip install -U "huggingface_hub[cli]"
huggingface-cli download --repo-type dataset luban-arena/DexGaugeDataset \
  --exclude "o6/*" --local-dir ./vtla_data
huggingface-cli download --repo-type dataset luban-arena/DexGaugeDataset \
  --include "o6/*" --local-dir ./vtla_data_o6
huggingface-cli download --repo-type dataset luban-arena/DexGaugeAsset \
  --local-dir ./vtla_assets

# Option B: Download via ModelScope CLI (China Mirror)
pip install -U modelscope
modelscope download --dataset luban-arena/DexGaugeDataset \
  --exclude "o6/*" --local_dir ./vtla_data
modelscope download --dataset luban-arena/DexGaugeDataset \
  --include "o6/*" --local_dir ./vtla_data_o6

# Unzip S1–S7 archives under ./vtla_data/ (L20, 31.85 GiB) and ./vtla_data_o6/o6/ (O6, 21.87 GiB), then verify:
python3 scripts/verify_dataset.py --data-root ./vtla_data --expected-dof 46
python3 scripts/verify_dataset.py --data-root ./vtla_data_o6 --expected-dof 26

# Optional: pre-extract JPEG frame packs (frames.jpack + offsets.npy) for fast DataLoader throughput
python3 scripts/build_jpeg_cache.py --data-root ./vtla_data --cache-dir ./vtla_data/.jpeg_cache --workers 8
```

---

## 2. Train Fair Public-350 Baselines

### Option A: Zero-Anchored Independent Tactile Conditioning (`deep_expert` / `token`, Recommended)
Zero-anchored tactile encoders (`TactileTokenEncoder` & `DeepTactileEncoder`) encode bilateral `5×12×6` strided tactile history (`H=4, stride=10`) with zero-anchoring (`tanh(z - z0) * has_contact` so zero contact maps strictly to the zero vector), feeding tactile conditioning as an independent Transformer token (`ACT`), U-Net FiLM state (`Diffusion Policy`), or 33-site 16-layer Action-Expert adaLN FiLM (`SmolVLA --tactile-fusion deep_expert`, bypassing frozen VLM prefix layers directly into the Flow-Matching Action Expert) without perturbing free-space reaching:

```bash
# ACT-Touch (v4 zero-anchored tactile token + strided history H=4x10 + finger/token dropout)
python3 baselines/act/train_act_touch.py \
  --data-root ./vtla_data \
  --out-dir ./checkpoints/act_touch_pub350 \
  --steps 45000 --batch-size 24 --workers 8 \
  --lr 1e-4 --lr-backbone 2e-5 \
  --state-noise-std 0.015 \
  --tactile-fusion token --tactile-history 4 --tactile-stride 10 \
  --tactile-finger-dropout 0.25 --tactile-dropout 0.15 --tactile-scale-jitter 0.15

# DiffPol-Touch (1D Conditional U-Net + DDIM + zero-anchored tactile FiLM conditioning + EMA)
python3 baselines/diffusion/train_diffusion_policy.py \
  --data-root ./vtla_data \
  --out-dir ./checkpoints/diffpol_touch_pub350 \
  --steps 25000 --batch-size 32 --horizon 48 \
  --lr 1e-4 --lr-backbone 2e-5 --ema-decay 0.995

# SmolVLA-Touch (33-site 16-layer Action-Expert adaLN FiLM + DeepTactileEncoder; also supports token/expert)
python3 baselines/smolvla/train_smolvla_touch.py \
  --data-root ./vtla_data \
  --pretrained-dir ./pretrained/smolvla_base \
  --out-dir ./checkpoints/smolvla_touch_pub350 \
  --steps 30000 --batch-size 16 --grad-accum 3 --workers 6 \
  --lr 1e-4 --min-lr 1e-5 --warmup-steps 500 --tactile-lr-mult 3.0 \
  --state-noise-std 0.015 \
  --tactile-fusion deep_expert --tactile-history 4 --tactile-stride 10 \
  --tactile-dropout 0.10 --tactile-scale-jitter 0.15
```

### Option B: Contact-Gated State Concatenation (`v3-pub350`) & Matched Vision Ablations
```bash
# ACT-Touch (v3 contact-gated state concatenation)
python3 baselines/act/train_act_touch.py \
  --data-root ./vtla_data \
  --out-dir ./checkpoints/act_touch_pub350_v3 \
  --steps 45000 --batch-size 24 --workers 8 \
  --lr 1e-4 --lr-backbone 2e-5 \
  --state-noise-std 0.015 --contact-gated --tactile-dropout 0.15

# ACT-Vision (strictly matched vision+proprio ablation)
python3 baselines/act/train_act_touch.py \
  --no-tactile \
  --data-root ./vtla_data \
  --out-dir ./checkpoints/act_vision_pub350 \
  --steps 45000 --batch-size 24 --workers 8 \
  --lr 1e-4 --lr-backbone 2e-5 \
  --state-noise-std 0.015

# DiffPol-Vision (strictly matched vision+proprio ablation)
python3 baselines/diffusion/train_diffusion_policy.py \
  --no-tactile \
  --data-root ./vtla_data \
  --out-dir ./checkpoints/diffpol_vision_pub350 \
  --steps 25000 --batch-size 32 --horizon 48 \
  --lr 1e-4 --lr-backbone 2e-5 --ema-decay 0.995

# SmolVLA-Vision (strictly matched vision+proprio ablation)
python3 baselines/smolvla/train_smolvla_touch.py \
  --no-tactile \
  --data-root ./vtla_data \
  --pretrained-dir ./pretrained/smolvla_base \
  --out-dir ./checkpoints/smolvla_vision_pub350 \
  --steps 30000 --batch-size 16 --grad-accum 3 --workers 4 \
  --lr 1e-4 --min-lr 1e-5 --warmup-steps 500 \
  --state-noise-std 0.015
```

*(Single-task specialist ablations are also supported in ACT & SmolVLA via `--tasks S7 --recompute-stats`, and pre-extracted JPEG packs from `scripts/build_jpeg_cache.py` can be enabled via `--jpeg-cache-dir ./vtla_data/.jpeg_cache`.)*

---

## 3. Build, Self-Test, and Submit Container

All three inference servers (`act_policy_server.py`, `diffusion_policy_server.py`, and `smolvla_policy_server.py`) automatically inspect checkpoint metadata (`no_tactile`, `tactile_fusion`, `contact_gated`, `tactile_history`, `tactile_stride`, `stats`) and build atop the prebuilt CUDA 12.8 base image `registry.sim.luban.tech/public/vtla-policy-base:cu128`:

```bash
# Build ACT-Touch / ACT-Vision container from repo root (~5s incremental layer on public base)
docker build -f baselines/act/Dockerfile.act \
  --build-arg CHECKPOINT_FILE=checkpoints/act_touch_pub350/best.pt \
  --build-arg EMBODIMENT=ar508_l20_bimanual.v1 \
  --build-arg MODEL_NAME=act-touch \
  --build-arg MODEL_VERSION=v4-pub350-s1-s7 \
  -t my-act-touch:v4 .

# Build DiffPol-Touch / DiffPol-Vision container from repo root
docker build -f baselines/diffusion/Dockerfile.diffusion \
  --build-arg CHECKPOINT_FILE=checkpoints/diffpol_touch_pub350/best.pt \
  --build-arg EMBODIMENT=ar508_l20_bimanual.v1 \
  --build-arg MODEL_NAME=diffpol-touch \
  --build-arg MODEL_VERSION=v4-pub350-s1-s7 \
  -t my-diffpol-touch:v4 .

# Build SmolVLA-Touch / SmolVLA-Vision container from repo root (pass EMBODIMENT=ar508_o6_bimanual.v1 for O6 checkpoints)
docker build -f baselines/smolvla/Dockerfile.smolvla \
  --build-arg CHECKPOINT_FILE=checkpoints/smolvla_touch_pub350/best.pt \
  --build-arg PRETRAINED_DIR=pretrained/smolvla_base \
  --build-arg HF_CACHE_DIR=pretrained/hf_cache \
  --build-arg EMBODIMENT=ar508_l20_bimanual.v1 \
  --build-arg MODEL_NAME=smolvla-touch \
  --build-arg MODEL_VERSION=v4-pub350-s1-s7 \
  -t my-smolvla-touch:v4 .

# Offline read-only sandbox verification (protocol + full OCI / sandbox check)
vtla-policy-check my-act-touch:v4 --contract ar508_l20_bimanual.v1 --steps 20 --gpus '"device=0"'

docker run --rm -d --name vtla-test --gpus all --network none --read-only --tmpfs /tmp \
  -p 8000:8000 my-act-touch:v4
python3 starter/verify_policy_protocol.py --url ws://127.0.0.1:8000 --expect-tactile

# Optional: run full local S1–S7 closed-loop evaluation on public dev seeds (no leaderboard upload needed)
docker run --rm --gpus all --network host \
  -v "$PWD/vtla_eval_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_l20_bimanual.v1 \
  --tasks all --episodes 5 --out /out

docker rm -f vtla-test
```

> **Tip**: You can optionally tag submissions with `LABEL org.evolabs.vtla.adaptation="finetuned"` (or `"zero-shot"` / `"rl"`) so the leaderboard displays and filters your training regime accurately (see [docs/spec.zh-CN.md](../docs/spec.zh-CN.md)).

---

## 4. RUA & Modular RUA + RL Reference Controllers

- **O6 Robot-Use Agents ([`rua/README.md`](rua/README.md))**: Pure-NumPy analytical FK/IK + 30 Hz tactile cerebellum for `hybrid-rua-no-llm` (`Offline`), `hybrid-rua-gemini4neon` (`Online / API`), and 0-GPU `pure-rua-direct-gemini4neon` (`zero-shot`, `Online / API`).
- **O6 & L20 Modular RUA + RL ([`rua_rl/README.md`](rua_rl/README.md))**: Hot-pluggable S1–S7 router combining Residual PPO tactile controllers and VBD contact skills across both **`ar508_o6_bimanual.v1`** (`rua-rl-online-gemini4neon`, `rua-rl-offline`) and **`ar508_l20_bimanual.v1`** ([`rua_rl/l20/`](rua_rl/l20/)).
- **Public O6 S1 RL Training Env ([`envs/s1_dex_s0_vec/README.md`](../envs/s1_dex_s0_vec/README.md))**: Sanitized 64-env GPU MJWarp training environment (`28.57 / 100 / 200 Hz`, train-seed firewall `[1, 19999]`) for training custom O6 Residual PPO checkpoints.
- **Public L20 `S1` & `S5` RL Training Envs & Prior Builders ([`envs/l20_dex_s0_vec/README.md`](../envs/l20_dex_s0_vec/README.md))**: Sanitized 128-env GPU MJWarp training environments (`train_l20_s1_ppo.py`, `train_l20_s5_ppo.py`) and pure-CPU `S1/S5/S6` nominal prior builders (`build_l20_s{1,5,6}_prior.py`) with strict `[1, 19999]` train-seed isolation.
