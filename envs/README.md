# LinkerBot DexGauge Public RL Training Environments

Sanitized GPU-vectorized MJWarp training environments (`Train VecEnvs`) with a strict **train-vs-eval seed firewall**:
- Public training seeds: `[1, 19999]` (enforced via `assert_train_seed`)
- Public local dev eval seeds: `[20261, 20265]` (blocked in training)
- Held-out / monthly hidden evaluation suites: `30001+` & HMAC-derived seeds (strictly isolated)

## Available Environments

| Directory | Task | Embodiment | Control Rates | Documentation |
|---|---|---|---|---|
| [`s1_dex_s0_vec/`](s1_dex_s0_vec/) | `s1_grasp_slip_recovery` | `ar508_o6_bimanual.v1` (O6 · 26-DoF) | `28.57 Hz` / `100 Hz` / `200 Hz` (64-Env GPU MJWarp) | [s1_dex_s0_vec/README.md](s1_dex_s0_vec/README.md) |
| [`l20_dex_s0_vec/`](l20_dex_s0_vec/) | `s1_grasp_slip_recovery`, `s5_tactile_handover` (+ `S1/S5/S6` priors) | `ar508_l20_bimanual.v1` (L20 · 46-DoF) | `28.57 Hz` (128-Env GPU MJWarp + GRU Residual PPO) | [l20_dex_s0_vec/README.md](l20_dex_s0_vec/README.md) |

All environments run directly inside the public simulator image `ghcr.io/luban-arena/vtla-sim:v1.4.0` (`:latest`). For full Dex System 0 track details and 40-seed `200 Hz` reference results, see [docs/dex-system0-track.zh-CN.md](../docs/dex-system0-track.zh-CN.md).
