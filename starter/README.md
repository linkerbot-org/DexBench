# LinkerBot DexGauge Policy Starters (`evolabs.vtla.policy.v1`)

Minimal reference servers, embodiment contracts, and protocol verification tools for building compliant **LinkerBot DexGauge** policy containers across **Offline**, **Online / API**, and **Dex System 0 (`100 / 200 Hz`)** tracks.

## Files

| Path | Purpose |
|---|---|
| [`server.py`](server.py) | Minimal offline WebSocket (`msgpack_numpy`) starter server for `ar508_l20_bimanual.v1` (46-DoF) and `ar508_o6_bimanual.v1` (26-DoF) |
| [`Dockerfile`](Dockerfile) | Minimal read-only, non-root (`65532:65532`) offline starter container built on `registry.sim.luban.tech/public/vtla-policy-base:cu128` |
| [`s0_reflex_server.py`](s0_reflex_server.py) | Camera-free **Dex System 0** starter (`100 / 200 Hz`, `action_horizon=1`, proprioception + tactile only) |
| [`agent_api/`](agent_api/) | Zero-GPU async HTTP(S) adapter for external VLM / LLM / Agent APIs (`LABEL org.evolabs.vtla.network="internet"`, 120 s step budget) |
| [`ar508_l20_bimanual.v1.json`](ar508_l20_bimanual.v1.json) | Public 46-DoF **ROKAE AR5-08 + LinkerHand L20** joint & `5×12×6` tactile observation contract |
| [`ar508_o6_bimanual.v1.json`](ar508_o6_bimanual.v1.json) | Public 26-DoF **ROKAE AR5-08 + LinkerHand O6** joint & `5×10×4` tactile observation contract |
| [`verify_policy_protocol.py`](verify_policy_protocol.py) | Lightweight protocol round-trip checker for local `ws://127.0.0.1:8000` policy servers |

## Quickstart

```bash
# 1. Build & test the minimal offline policy container
docker build -t dex-starter:v1 -f starter/Dockerfile starter/
docker run --rm -d --name dex-starter --network none --read-only --tmpfs /tmp \
  -p 127.0.0.1:8000:8000 dex-starter:v1
python3 starter/verify_policy_protocol.py --url ws://127.0.0.1:8000 --expect-tactile
docker rm -f dex-starter

# 2. Run full OCI static + sandbox security verification
vtla-policy-check dex-starter:v1 --contract ar508_l20_bimanual.v1 --steps 20 --gpus none

# 3. Build the zero-GPU Online / API adapter (see docs/agent-api-guide.zh-CN.md)
docker build -t dex-agent-api:v1 -f starter/agent_api/Dockerfile starter/agent_api/

# 4. Run camera-free 200 Hz Dex System 0 starter locally against vtla-sim:v1.4.0
python3 starter/s0_reflex_server.py &
docker run --rm --gpus all --network host -v "$PWD/dex_s0_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.4.0 -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_o6_bimanual.v1 \
  --track s0 --control-hz 200 --tasks s1 --episodes 1 --out /out
```

For full specification, OCI labels (`protocol`, `embodiment`, `gpu-count`, `network`, optional `adaptation`), and submission steps, see [docs/spec.zh-CN.md](../docs/spec.zh-CN.md) and [docs/quickstart.zh-CN.md](../docs/quickstart.zh-CN.md).
