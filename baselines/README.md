# VTLA-Bench Official Baselines (2×2 Vision vs. Touch Matrix)

This directory contains the full training and Luban Arena inference server code for all four official baseline policies evaluated on **VTLA-Bench** (`ar508_l20_bimanual.v1`, tasks `S1–S7`):

| Baseline | Architecture | Modalities | Training Flag |
|---|---|---|---|
| **ACT-Touch** | ResNet18 + TactileEncoder (32-dim) + CVAE Action Chunking (51.8M) | 46-DoF proprio + 3× RGB + Bilateral 12×6 Tactile (H=8) | *(default)* |
| **ACT-Vision** | ResNet18 + CVAE Action Chunking (51.7M) | 46-DoF proprio + 3× RGB | `--no-tactile` |
| **SmolVLA-Touch** | SmolVLM2-500M + TactileEncoder + Flow Matching | 46-DoF proprio + 3× RGB + Bilateral 12×6 Tactile (H=8) | *(default)* |
| **SmolVLA-Vision** | SmolVLM2-500M + Flow Matching | 46-DoF proprio + 3× RGB | `--no-tactile` |

## 1. Download the Official Dataset (350 Episodes, S1–S7)

```bash
pip install -U modelscope
modelscope download --dataset luban-arena/vtla-bench-dataset --local_dir ./vtla_data
```

## 2. Train Baselines

### ACT-Touch / ACT-Vision (single 24 GB GPU, 45k steps with contact-gated tactile & regularization)
```bash
# ACT-Touch (Contact-gated tactile fusion + tactile dropout + proprio state noise)
python3 baselines/act/train_act_touch.py \
  --data-root ./vtla_data \
  --out-dir ./checkpoints/act_touch_v2 \
  --steps 45000 --batch-size 24 --lr 1e-4 --lr-backbone 2e-5 \
  --state-noise-std 0.015 --tactile-dropout 0.15 --contact-gated

# ACT-Vision (Vision + Proprio ablation under matched regularization)
python3 baselines/act/train_act_touch.py \
  --no-tactile \
  --data-root ./vtla_data \
  --out-dir ./checkpoints/act_vision_v2 \
  --steps 45000 --batch-size 24 --lr 1e-4 --lr-backbone 2e-5 \
  --state-noise-std 0.015
```

### SmolVLA-Touch / SmolVLA-Vision
```bash
# SmolVLA-Touch
python3 baselines/smolvla/train_smolvla_touch.py \
  --data-root ./vtla_data \
  --pretrained-dir ./pretrained/smolvla_base \
  --out-dir ./checkpoints/smolvla_touch_v1

# SmolVLA-Vision
python3 baselines/smolvla/train_smolvla_touch.py \
  --no-tactile \
  --data-root ./vtla_data \
  --pretrained-dir ./pretrained/smolvla_base \
  --out-dir ./checkpoints/smolvla_vision_v1
```

## 3. Build, Self-Test, and Submit Container

```bash
# Build ACT-Touch container
docker build -f baselines/act/Dockerfile.act \
  --build-arg CHECKPOINT_FILE=checkpoints/act_touch_v1/best.pt \
  --build-arg MODEL_NAME=act-touch \
  --build-arg MODEL_VERSION=v1-s1-s7 \
  -t my-act-touch:v1 baselines/act/

# Run offline read-only sandbox test
docker run --rm -d --name vtla-test --gpus all --network none --read-only --tmpfs /tmp \
  -p 8000:8000 my-act-touch:v1
python3 starter/verify_policy_protocol.py --url ws://127.0.0.1:8000 --expect-tactile
docker rm -f vtla-test
```
