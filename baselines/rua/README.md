# LinkerBot DexGauge Robot-Use Agent (RUA) Reference Controllers (`ar508_o6_bimanual.v1`)

This directory provides the complete open-source reference code for the three O6 (`26-DoF`) **Robot-Use Agent (RUA)** submissions evaluated on the live `l20-bimanual-v1.1-hidden@2026-12` (`seven-scene-0.3.2`) leaderboard at [bench.luban.tech](https://bench.luban.tech):

| Controller | Entrypoint | Network Mode | GPU | Architecture | Live `J` (`S7` Pass) |
|---|---|---|---:|---|---:|
| **`hybrid-rua-no-llm`** | `server.py --mode no_llm_ablation` | `Offline` | 1 | Deterministic skill scheduler + 30 Hz pure-NumPy FK/IK + frozen `ACT-Touch` + 6 skills | **15.575** (`5/5`, `97.55`) |
| **`hybrid-rua-gemini4neon`** | `server.py --mode hybrid_rua` | `Online / API` | 1 | Event-driven async VLM planner + 30 Hz pure-NumPy FK/IK + frozen `ACT-Touch` + 6 skills | **14.301** (`5/5`, `97.40`) |
| **`pure-rua-direct-gemini4neon`** | `server_direct.py` | `Online / API` | 0 | Zero-GPU async VLM planner + calibrated 3D multi-view vision + compliant O6 hand controller + 8 skills (no imitation weights) | **9.314** (`3/5`, `64.07`) |

> **Looking for the modular `RUA + RL` controllers (`rua-rl-online-gemini4neon` `J=22.042` & `rua-rl-offline` `J=20.736`, with `S6` cup-nesting completions)?** See **[baselines/rua_rl/README.md](../rua_rl/README.md)**, which directly reuses this directory's `kinematics.py`, `skills.py`, `gemini_brain.py`, and `viz.py`.

---

## Module Layout

```text
baselines/rua/
├── kinematics.py        # Pure-NumPy dual ROKAE AR5-08 + LinkerHand O6 analytical FK & damped-LS IK
├── gemini_brain.py      # Async VLM planner (gemini_native & openai_compat) + no-LLM ablation scheduler
├── skills.py            # 30 Hz local cerebellum, tactile monitor & 6 task-agnostic skills (Hybrid RUA)
├── server.py            # evolabs.vtla.policy.v1 WebSocket server for Hybrid RUA & No-LLM ablation
├── vision_3d.py         # Calibrated head/wrist 3D visual localization & grid-annotated visual prompting
├── hand_controller.py   # 30 Hz per-finger tactile force-compliant LinkerHand O6 controller
├── direct_skills.py     # 8 task-agnostic programmed skills (Zero-GPU Pure Direct RUA)
├── direct_brain.py      # Multi-model Direct RUA planner with structured episode audit telemetry
├── server_direct.py     # Zero-GPU evolabs.vtla.policy.v1 WebSocket server for Pure Direct RUA
├── viz.py               # Optional trajectory & 4-panel episode timeline visualizers (RUA_SAVE_VIZ=1)
├── requirements.txt     # Minimal CPU dependencies for Pure Direct RUA
├── Dockerfile.hybrid    # Builds Hybrid RUA (Online / API) or No-LLM Ablation (Offline) from repo root
└── Dockerfile.direct    # Builds 0-GPU Pure Direct RUA (Online / API) from repo root
```

---

## Configuration (Environment Variables)

No API keys or private gateway endpoints are bundled in this repository. Configure your VLM endpoint via environment variables:

| Variable | Default | Description |
|---|---|---|
| `RUA_API_FORMAT` | `gemini_native` | `gemini_native` (Google Gemini `generateContent`) or `openai_compat` (`/chat/completions` OpenAI-compatible gateways) |
| `RUA_API_BASE` | `https://generativelanguage.googleapis.com/v1beta` | Base API URL (`GEMINI_API_BASE` also accepted) |
| `RUA_API_KEY` | `""` | Scoped API key or gateway token (`GEMINI_API_KEY` also accepted; not needed for `no_llm_ablation`) |
| `RUA_MODEL` | `gemini-4-neon` | Remote VLM model identifier (`GEMINI_MODEL` also accepted) |
| `RUA_MODE` | `hybrid_rua` | `server.py` only: `hybrid_rua`, `pure_rua`, or `no_llm_ablation` |
| `RUA_MAX_LLM_CALLS` | `10` (`14` in direct) | Maximum VLM planning turns per episode |
| `RUA_HTTP_TIMEOUT_S` | `45` | Per-request HTTP timeout in seconds |
| `CHECKPOINT_PATH` | `/opt/models/best.pt` | `server.py` only: path to frozen O6 `ACT-Touch` checkpoint |
| `RUA_TELEMETRY_DIR` | `/tmp/rua_telemetry` | Directory for per-episode JSON audit telemetry (must be under `/tmp` in read-only sandbox) |

> **Security Note**: Never bake a high-quota master API key directly into a pushed image. For `Online / API` submissions on `bench.luban.tech`, proxy requests through a scoped, revocable single-run gateway token (see [docs/agent-api-guide.zh-CN.md](../../docs/agent-api-guide.zh-CN.md)).

---

## Build, Self-Check & Local Closed-Loop Evaluation

Run all `docker build` commands from the **repository root** (`.`):

```bash
# 1. Build 0-GPU Pure Direct RUA (Online / API, no checkpoint required)
docker build -f baselines/rua/Dockerfile.direct \
  --build-arg RUA_API_FORMAT=openai_compat \
  --build-arg RUA_API_BASE=https://api.openai.com/v1 \
  --build-arg RUA_MODEL=gpt-4o \
  -t my-pure-rua:v1 .

# 2. Build Offline Hybrid RUA (No-LLM ablation, air-gapped, requires O6 ACT-Touch checkpoint)
docker build -f baselines/rua/Dockerfile.hybrid \
  --build-arg CHECKPOINT_FILE=checkpoints/act_touch_o6/best.pt \
  --build-arg RUA_MODE=no_llm_ablation \
  --build-arg VTLA_NETWORK=offline \
  --build-arg RUA_MAX_LLM_CALLS=0 \
  --build-arg MODEL_NAME=hybrid-rua-no-llm \
  -t my-hybrid-rua-nollm:v1 .

# 3. Verify OCI labels, read-only rootfs & handshake metadata with vtla-policy-check
vtla-policy-check my-pure-rua:v1 --contract ar508_o6_bimanual.v1 --steps 10 --gpus none

# 4. Run local O6 S1–S7 closed-loop evaluation via the public GHCR simulator image
docker run --rm -d --name rua-local --read-only --tmpfs /tmp:size=1g --user 65532:65532 \
  -e RUA_API_KEY="<YOUR_SCOPED_TOKEN>" -p 127.0.0.1:8000:8000 my-pure-rua:v1

docker run --rm --gpus all --network host \
  -v "$PWD/vtla_eval_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_o6_bimanual.v1 \
  --tasks s7 --episodes 5 --request-timeout-s 120 --out /out

docker rm -f rua-local
```
