# LinkerBot DexGauge

> **赛道定位（`v1.1`）**：**LinkerBot DexGauge** 统一评测 **S2（VLM/Agent 规划）、S1（端到端视动策略）与新增 100 / 200 Hz Dex System 0 高频触觉反射赛道** 三层架构在灵巧手富接触物理任务上的表现，**100% 向后兼容** `evolabs.vtla.policy.v1` 协议、`ghcr.io/luban-arena/vtla-sim:v1.4.0` 镜像与全部历史榜单数据。
> **边界说明**：本基准专攻 **桌面双臂/单臂 + 多指灵巧手（LinkerHand L20 / O6）接触与操作**，不包含移动底盘或双足全身平衡。新增 **100 / 200 Hz 去视觉高频赛道（`--track s0 --control-hz 200`）** 见 [docs/dex-system0-track.zh-CN.md](docs/dex-system0-track.zh-CN.md)。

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
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <img src="assets/vtla_bench_7scenes.jpg" alt="LinkerBot DexGauge 七场景灵巧操作评测套件（S1–S7）" width="100%">
</p>

**LinkerBot DexGauge** 是一个面向双臂灵巧手与高分辨率压阻触觉感知的标准化评测基准与黑盒盲测竞技场，统一覆盖 **ROKAE AR5-08** 双 7 自由度机械臂搭配 **LinkerHand L20** 双 16 自由度灵巧手（**`ar508_l20_bimanual.v1`**，**46 自由度**，`5 × 12 × 6` 指腹触觉阵列）以及 **LinkerHand O6** 双 6 自由度灵巧手（**`ar508_o6_bimanual.v1`**，**26 自由度**，`5 × 10 × 4` 指腹触觉阵列，支持自动居中补零对齐至规范 `12 × 6` 网格），并配备 **3** 路多视角 RGB 相机。

- **研究论文**：[arXiv:2612.38303](https://arxiv.org/abs/2612.38303?context=cs.RO) · [PDF](https://arxiv.org/pdf/2612.38303)
- **在线盲测竞技场与实时榜单**：https://bench.luban.tech
- **公开本地闭环仿真评测镜像（免登录，公开开发集种子）**：`docker pull ghcr.io/luban-arena/vtla-sim:v1.4.0`（`:latest`）
- **公开并行 RL 训练环境（GPU MJWarp，隐藏评测分布严格隔离）**：[envs/s1_dex_s0_vec/](envs/s1_dex_s0_vec/README.md)（`O6 · 26-DoF`，`S1`，支持 `28.57 / 100 / 200 Hz`）· [envs/l20_dex_s0_vec/](envs/l20_dex_s0_vec/README.md)（`L20 · 46-DoF`，`S1` 与 `S5` 残差 PPO 训练 + `S1/S5/S6` 名义先验构建）
- **官方训练数据集（L20 46-DoF 与 O6 26-DoF，350 + 350 条演示，S1–S7）**：[Hugging Face (`DexGaugeDataset`)](https://huggingface.co/datasets/luban-arena/DexGaugeDataset) · [ModelScope（国内镜像 `DexGaugeDataset`）](https://modelscope.cn/datasets/luban-arena/DexGaugeDataset)
- **公开仿真与 VBD 触觉资产（OpenUSD 机器人/道具 + 10 指 VBD 弹性体网格）**：[Hugging Face (`DexGaugeAsset`)](https://huggingface.co/datasets/luban-arena/DexGaugeAsset) · [Isaac Lab-Arena 插件 (`DexGauge-Arena`)](https://github.com/linkerbot-org/DexGauge-Arena)
- **中文参赛与协议文档**：[Dex System 0 高频赛道规格](docs/dex-system0-track.zh-CN.md) · [快速上手与提交流程](docs/quickstart.zh-CN.md) · [技术规格与计分规则](docs/spec.zh-CN.md) · [Agent API 联网打榜指南](docs/agent-api-guide.zh-CN.md) · [Agentic 策略接入指南](docs/agentic-policy-guide.zh-CN.md)

---

## 七场景评测套件（`S1–S7`）

每次正式打榜提交均在严格隔离的只读容器沙箱中进行 **35 集隐藏盲测**（7 个场景 × 每场景 5 个随机隐藏种子），推理阶段零特权真值泄露。

| 编号 | 任务 ID | 核心挑战 | 关键模态依赖 |
|---|---|---|---|
| **S1** | `s1_grasp_slip_recovery` | 轻握易拉罐并抑制突发向下负载冲击造成的打滑 | 滑移检测与动态握力闭环 |
| **S2** | `s2_inhand_reorient` | 掌心朝下悬空手内绕 `+Z` 轴旋转 `+90°` 且不掉落 | 多指接触步态切换 |
| **S3** | `s3_blind_insertion` | 相机画面完全置黑条件下的精密轴孔盲插 | 纯触觉与本体位置定位 |
| **S4** | `s4_bimanual_screw` | 左手稳持未固定瓶身、右手协同旋拧并保留瓶盖 | 双手力矩耦合与腕指协同 |
| **S5** | `s5_tactile_handover` | 双手空中短棒触觉交接（严禁无支撑抛接） | 载荷转移与双掌触觉重叠时序 |
| **S6** | `s6_vbd_cup_stack` | 薄壳柔性纸杯双手空中套叠（Newton VBD 软体物理） | 双手轻柔控力，防止捏瘪杯壁 |
| **S7** | `s7_vbd_blind_ball_grasp` | 穿过三层 90 根真实物理弹簧硅胶刷毛盲盒帘幕盲抓软球（Newton 1.5.1 VBD，抓起前全视角球体可见像素 `<=0.05%`） | 真盲视触觉探索与柔顺抓取 |

### 计分规则（`seven-scene-0.3.2`，`judge_hash = 2fa1eb0eba036454`）
每集得分范围为 `[0, 100]`：
- **阶段进度基础分（`0–30`）**：按阶段权重累计连续进度 `30 × P`。
- **任务通关分（`+60`）**：所有任务成功条件成立且无任何安全或反捷径违规时获得。
- **过程质量分（`+10`）**：仅在通关集上按平稳度、控力裕度与柔顺形变质量线性计分。
- **违规分级折算**：一旦出现持续安全违规（`>= 50 ms` 力/穿模/捏压超限）或规则违规，直接取消 60 分通关分与 10 分质量分，仅对阶段进度分按 `0.5×`（单一类别违规）或 `0.25×`（同时触发两类违规）折算。协议故障 `policy_fault` 计 `0.0` 分并保留在有效分母中。

---

## 官方基线与实时盲测榜单（`bench.luban.tech`）

12 组官方 BC/VLA 基线均严格在公开 350 集训练数据（每任务 50 条演示）上离线训练，并在视觉 vs. 视触觉消融中保持架构与正则化完全对齐，运行于默认全断网 **`Offline`** 沙箱（仅在 Dockerfile 显式声明 `LABEL org.evolabs.vtla.network="internet"` 时启用联网模式）。另有 5 组 O6 **具身技能代理（`RUA` 与 `RUA + RL`）** 控制器（含离线规则/残差 PPO 混合架构与 `Online / API` 远程 VLM 调度架构）在同一隐藏评测集（`seven-scene-0.3.2`，`judge_hash = 2fa1eb0eba036454`）上同榜盲测（实时榜单共 17 条记录，见 https://bench.luban.tech）。

### 当前活跃统一多灵巧手赛道：`l20-bimanual-v1.1-hidden@2026-12`（`L20 · 46-DoF` & `O6 · 26-DoF`）

`v1.1` 在同一活跃赛道下统一评测 **LinkerHand L20（`ar508_l20_bimanual.v1`，46-DoF）** 与 **LinkerHand O6（`ar508_o6_bimanual.v1`，26-DoF）**（裁判版本 `seven-scene-0.3.2`，`judge_hash = 2fa1eb0eba036454`），同步了 `S6` 双手空中套杯规则、`S1` 动态双罐绑定、`TabletopAuthority` 防穿模桌面，并将 `S7` 升级为 **零穿模 90 根动态弹簧铰链硅胶刷毛盲盒帘幕**（`Newton 1.5.1 SolverVBD`，经审计抓起前 3 视角球体 RGB 可见像素占比 `<= 0.024%`）：

| 模型 | 架构分层 | 灵巧手构型 | 网络模式 | 输入模态 / 类型 | 综合得分 `J` | S1 | S2 | S3 | S4 | S5 | S6 | S7 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Scripted Oracle Ref* | *Oracle* | *L20 / O6* | *参考* | *仿真特权真值参考* | *95.0* | — | — | — | — | — | — | *95.00* |
| **rua-rl-online-gemini4neon** | `S2+S1+S0 · RL` | O6 (`26-DoF`) | `Online / API` | RUA+RL（VLM + 第 0 帧视觉/ACT + 触觉 PPO 与技能） | **22.042** | 2.25 | **3.00** | 1.57 | **2.70** | 0.45 | 46.75 *(2/5)* | **97.57** *(5/5)* |
| **rua-rl-offline** | `S1+S0 · RL` | O6 (`26-DoF`) | `Offline` | RUA+RL（第 0 帧视觉/ACT + 触觉 PPO 与技能） | **20.736** | **3.38** | **3.00** | **7.65** | 2.48 | 0.90 | **46.82** *(2/5)* | 80.93 *(4/5)* |
| **hybrid-rua-no-llm** | `S1+S0` | O6 (`26-DoF`) | `Offline` | 混合 RUA（规则调度 + ACT-Touch + 技能库） | **15.575** | 3.00 | 1.80 | 1.35 | 1.57 | 1.50 | 2.25 | 97.55 *(5/5)* |
| **hybrid-rua-gemini4neon** | `S2+S1+S0` | O6 (`26-DoF`) | `Online / API` | 混合 RUA（VLM + ACT-Touch + 技能库） | **14.301** | 0.00 | 0.00 | 0.45 | 0.00 | 0.00 | 2.25 | 97.40 *(5/5)* |
| **pure-rua-direct-gemini4neon** | `S2 · Agent` | O6 (`26-DoF`) | `Online / API` | 纯 RUA（零 GPU VLM + 技能库） | **9.314** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.12 | 64.07 *(3/5)* |
| **ACT-Vision** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | 视觉 + 本体 | **5.578** | 3.15 | 1.50 | 1.80 | 1.35 | 1.88 | 2.25 | 27.12 *(1/5)* |
| **ACT-Touch** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | 视觉 + 本体 + 触觉 | **3.664** | 2.55 | 0.90 | 0.90 | 2.25 | **11.85** | 2.25 | 4.95 |
| **ACT-Touch** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | 视觉 + 本体 + 触觉 | **3.279** | 2.77 | 1.80 | 0.90 | 1.12 | 1.35 | 2.25 | 12.75 |
| **ACT-Vision** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | 视觉 + 本体 | **2.046** | 3.30 | 1.80 | 0.90 | 0.90 | 1.20 | 1.57 | 4.65 |
| **DiffPol-Vision** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | 视觉 + 本体 | **2.046** | 0.60 | 1.80 | 0.00 | 0.00 | 0.82 | 1.80 | 9.30 |
| **SmolVLA-Touch** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | 视觉 + 本体 + 触觉 | **1.671** | 1.12 | 1.20 | 1.35 | 0.68 | 1.50 | 1.35 | 4.50 |
| **SmolVLA-Vision** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | 视觉 + 本体 | **1.521** | 0.75 | 1.80 | 0.90 | 0.45 | 1.12 | 1.12 | 4.50 |
| **SmolVLA-Vision** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | 视觉 + 本体 | **1.446** | 0.90 | 1.20 | 0.45 | 0.00 | 0.23 | 1.95 | 5.40 |
| **DiffPol-Touch** | `S1 · 28.6Hz` | O6 (`26-DoF`) | `Offline` | 视觉 + 本体 + 触觉 | **1.018** | 0.30 | 0.00 | 0.45 | 0.00 | 0.90 | 0.23 | 5.25 |
| **SmolVLA-Touch** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | 视觉 + 本体 + 触觉 | **0.782** | 0.00 | 0.90 | 0.00 | 0.90 | 0.23 | 0.45 | 3.00 |
| **DiffPol-Vision** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | 视觉 + 本体 | **0.632** | 0.00 | 1.20 | 0.45 | 0.00 | 0.00 | 0.00 | 2.77 |
| **DiffPol-Touch** | `S1 · 28.6Hz` | L20 (`46-DoF`) | `Offline` | 视觉 + 本体 + 触觉 | **0.536** | 0.00 | 0.30 | 0.00 | 0.45 | 0.00 | 0.00 | 3.00 |

### Dex System 0 参考消融（`S1` · 140 集全新未调参留出种子 `30101–30120`）
*（独立受控参考实验，不混入上方 35 集 `G=verified` 正式盲测榜单）*

在 `s1_grasp_slip_recovery`（AR5-08 + O6，原封未动官方裁判 `seven-scene-0.3.2`、零特权泄露）上，将 **S1 视觉空间对齐** 与 **触觉 S0 Residual PPO** 解耦后，通关率从 `5%` 跃升至 **`60%`**（`0/20` 预紧超预算、`0/20` 跌落、`10×` 满分 `100.00`）：
- **A · 先验（0-RL）**：`1/20 (5%)`，`mean_J = 10.85` · **E0 · 仅视觉 + 先验（0-RL）**：`2/20 (10%)`，`mean_J = 15.94`
- **B · 本体 RL（无触觉）**：`4/20 (20%)`，`mean_J = 27.33` · **C · 触觉屏蔽对照**：`0/20 (0%)`，`mean_J = 7.71`（`20/20` overgrip，vs D `p=0.031`）
- **D · 纯盲触觉 S0**：`6/20 (30%)`，`mean_J = 37.97`（近中心 `5/9` · 偏移 `1/11`） · **E1 · 视觉 + 冻结盲 S0**：`4/20 (20%)`，`mean_J = 30.89`
- **E2 · 视觉（S1）+ 触觉 Residual PPO（S0）**：**`12/20 (60%)`**，**`mean_J = 63.63`**（近中心 `7/9` · 偏移 **`5/11`**，`0/20` overgrip，`0/20` drop）
- **原生 `200 Hz` `--track s0`（40 种子配对 `30101–30120` + `30201–30220`，`v1.3.2`）**：保持物理等效手部滤波 `ema_hand=0.060`（`Run B`, `τ≈82 ms`）取得 **`23/40 (57.5%)`**、`mean_J = 62.03`、`viol = 14/40`、`right_force_limit = 3/40`（对比 `Arm E2 @ 28.57 Hz`：`20/40 (50.0%)`、`mean_J = 56.13`、`viol = 18/40`、`right_force_limit = 9/40`；峰值力中位数 `77.6→45.5 N`、`lat p50 = 1.30 ms`；`+7.5 pp`，`N=40` 下 McNemar `p=0.6636` 尚未显著）。在全新留出集 `30201–30220`（`N=20`）上，`Run B`（`12/20`, `60%`）显著优于激进滤波 `Run A2`（`ema_hand=0.15`, `τ≈31 ms`, `4/20`, `20%`，McNemar `p=0.0386`，`ΔJ=+34.98`，置换 `p=0.0274`）。详见 [docs/dex-system0-track.zh-CN.md](docs/dex-system0-track.zh-CN.md)。

> **核心观察与评测遥测**：
> - 在统一 `v1.1` 赛道（`l20-bimanual-v1.1-hidden@2026-12`，`seven-scene-0.3.2`）上，新增模块化 **`RUA + RL` 控制器**（`baselines/rua_rl/`）首次攻克柔性纸杯双臂套叠（`S6` 各取得 **`2/5` 通关**，分项 `46.75` / `46.82`），推动 **`rua-rl-online-gemini4neon`**（`S2+S1+S0 · RL`，均值延迟 `4.8 ms`）升至 **`J = 22.042`（`7/35` 通关：`S6 2/5`，`S7 5/5`）**、离线 **`rua-rl-offline`**（`S1+S0 · RL`，`4.8 ms`）升至 **`J = 20.736`（`6/35` 通关：`S6 2/5`，`S7 4/5`）**。5 组 RUA / RUA+RL 控制器在 `S7` 合计取得 **22/25 集通关**，而 `S1–S5` 在 35 集隐藏盲测中仍为 `0` 完整通关，凸显复杂富接触灵巧操控的挑战空间。
> - 在纯离线模仿学习基线中，**`ACT-Touch (L20)`（`3.664`）综合得分高于 `ACT-Vision (L20)`（`2.046`）达 +79%**（`S5: 11.85 vs. 1.20`，`S4: 2.25 vs. 0.90`，`S6: 2.25 vs. 1.57`，`S7: 4.95 vs. 4.65`），**`SmolVLA-Touch (O6)`（`1.671`）高于 `SmolVLA-Vision (O6)`（`1.521`）+10%**，**`ACT-Vision (O6)`（`5.578`）** 在 `S7` 取得 `1/5` 通关（`27.12`）。
> - 柔性体 VBD 任务（`S6`、`S7`）全程启用 `vbd_soft_contact=True` 软接触触觉反馈、`0.2 N` 触觉死区、`50 ms` 捏压防抖与 Warp CUDA Graph 子步图捕获（`<0.04 mm` 物理等价下实现 `6.7×–11.1×` 提速），榜单同步披露通关集数（`passed`）、平均仿真时长（`sim_s`）、策略往返延迟（`lat_ms`）、构型徽标（`L20`/`O6`）及网络模式（默认 `Offline`，显式声明 `org.evolabs.vtla.network="internet"` 后为 `Online / API`）。

---

## 仓库目录结构

```text
├── envs/                      # 公开脱敏并行 RL 训练环境（内置训练/隐藏测试种子防火墙）
│   ├── s1_dex_s0_vec/         # O6 (26-DoF) S1 64-Env GPU MJWarp Residual PPO 环境（28.57 / 100 / 200 Hz）+ 训练/服务脚本
│   └── l20_dex_s0_vec/        # L20 (46-DoF) S1 & S5 128-Env GPU MJWarp Residual PPO 环境 + 训练脚本 + S1/S5/S6 先验构建
├── assets/                    # 基准七场景总览图
├── starter/                   # 最小 evolabs.vtla.policy.v1 WebSocket 模板与 Agent API 适配器
│   ├── Dockerfile
│   ├── server.py
│   ├── s0_reflex_server.py    # Dex System 0 去视觉 100/200 Hz 本体+触觉反射模板
│   ├── agent_api/             # 零 GPU 异步 HTTP(S) VLM/Agent API 适配器（Online / API 模式）
│   ├── ar508_l20_bimanual.v1.json
│   ├── ar508_o6_bimanual.v1.json
│   └── verify_policy_protocol.py
├── baselines/                 # 官方 3×2 BC/VLA 基线与 RUA / RUA+RL 参考实现
│   ├── README.md
│   ├── act/                   # train_act_touch.py, act_policy_server.py, Dockerfile.act
│   ├── diffusion/             # train_diffusion_policy.py, diffusion_policy_server.py, Dockerfile.diffusion
│   ├── smolvla/               # train_smolvla_touch.py, smolvla_policy_server.py, Dockerfile.smolvla
│   ├── rua/                   # O6 混合 RUA（离线/联网）与零 GPU 纯直接 RUA 参考控制器
│   └── rua_rl/                # 模块化 RUA + RL 控制器（含 O6 26-DoF 离线/联网与 L20 46-DoF l20/ 实现）
├── scripts/                   # 数据集校验、阶段切分、JPEG 预缓存与触觉扰动代理
│   ├── verify_dataset.py
│   ├── generate_stages_json.py
│   ├── build_jpeg_cache.py
│   └── tactile_perturb_proxy.py
├── tools/vtla-policy-check/   # 静态 OCI 标签 + Docker 沙箱安全自检 CLI（支持 offline / internet）
├── src/vtla_bench/benchmark/  # 公开计分规则、S1–S7 YAML 规范、裁判与证据校验模块
├── tests/                     # 计分规则与标准样例 Pytest 测试套件
├── docs/                      # 公开中文规格、快速上手、Agent API 与 Agentic 策略接入文档
├── LICENSE                    # Apache License 2.0
└── NOTICE                     # 版权与第三方组件声明（OpenPI、msgpack-numpy、LeRobot、SmolVLM2）
```

---

## 快速上手

### 1. 安装 `vtla-bench` 裁判与计分库
```bash
pip install -e ".[test,protocol]"
pytest
```

### 2. 下载并校验官方训练数据集与仿真资产（`v0.3.1-beta`，700 集演示 + OpenUSD/VBD 资产）
```bash
# 方式 A：通过 Hugging Face CLI 下载（全球加速 — 数据集与 OpenUSD/VBD 触觉资产）
pip install -U "huggingface_hub[cli]"
huggingface-cli download --repo-type dataset luban-arena/DexGaugeDataset --exclude "o6/*" --local-dir ./vtla_data
huggingface-cli download --repo-type dataset luban-arena/DexGaugeDataset --include "o6/*" --local-dir ./vtla_data_o6
huggingface-cli download --repo-type dataset luban-arena/DexGaugeAsset --local-dir ./vtla_assets

# 方式 B：通过 ModelScope CLI 下载（国内镜像 — L20 31.85 GiB 与 O6 21.87 GiB 数据集）
pip install -U modelscope
modelscope download --dataset luban-arena/DexGaugeDataset --exclude "o6/*" --local-dir ./vtla_data
modelscope download --dataset luban-arena/DexGaugeDataset --include "o6/*" --local-dir ./vtla_data_o6

# 将 S1–S7 压缩包解压到 ./vtla_data/<task_slug>/（及 ./vtla_data_o6/o6/<task_slug>/）后执行完整性校验：
python3 scripts/verify_dataset.py --data-root ./vtla_data --expected-dof 46
python3 scripts/generate_stages_json.py ./vtla_data
python3 scripts/verify_dataset.py --data-root ./vtla_data_o6 --expected-dof 26
```

### 3. 运行与自检策略容器（离线沙箱或 Online / Agent API）
```bash
# 方式 A：最小本地策略容器（全断网只读沙箱）
docker build -t vtla-starter:v1 -f starter/Dockerfile starter/
docker run --rm -d --name vtla-starter --network none --read-only --tmpfs /tmp \
  -p 8000:8000 vtla-starter:v1
python3 starter/verify_policy_protocol.py --url ws://127.0.0.1:8000 --expect-tactile
docker rm -f vtla-starter

# 方式 B：零 GPU 外部 VLM / LLM / Agent HTTP(S) API 适配器（Online / API 模式，单步超时 120 s）
docker build -t vtla-agent-api:v1 -f starter/agent_api/Dockerfile starter/agent_api/

# 完整静态 OCI 标签、非 root UID、30 GB 体积上限与沙箱协议自检
pip install -e ./tools/vtla-policy-check
vtla-policy-check vtla-starter:v1 --contract ar508_l20_bimanual.v1 --steps 10 --gpus none
```

### 4. 本地闭环仿真评测（公开开发种子 — 无需注册账号或上传打榜）

如果只想在自己的 GPU 上本地评测模型或研究原型、**暂不注册账号或提交到官方榜单**，可以直接免登录拉取我们公开在 GHCR 的 S1–S7 仿真评测镜像（`ghcr.io/luban-arena/vtla-sim:v1.4.0` / `:latest`），内置完整 MJWarp + Newton 1.5.1 VBD 物理引擎、`seven-scene-0.3.2` 官方裁判以及 `vtla_s1_s7_eval.local_eval` 评测入口，同时支持 **L20（`46-DoF`）**、**O6（`26-DoF`）** 与 **Dex System 0 `100 / 200 Hz`** 高频赛道：

```bash
# 1. 免登录拉取公开 S1–S7 仿真评测镜像
docker pull ghcr.io/luban-arena/vtla-sim:v1.4.0

# 2. 在本地启动你的 evolabs.vtla.policy.v1 WebSocket 策略服务（监听 ws://127.0.0.1:8000），
#    随后使用公开开发种子（20261..20265）运行全量 S1–S7 闭环仿真评测：
docker run --rm --gpus all --network host \
  -v "$PWD/vtla_eval_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_l20_bimanual.v1 \
  --tasks all --episodes 5 --out /out
```

- **切换灵巧手构型**：传入 `--embodiment ar508_o6_bimanual.v1` 即可切换为 LinkerHand O6（`26-DoF`）。
- **Dex System 0 高频去视觉赛道**：传入 `--track s0 --control-hz 200 --tasks s1` 即可在原生 100 / 200 Hz 下评测本体+触觉反射策略（详见 [docs/dex-system0-track.zh-CN.md](docs/dex-system0-track.zh-CN.md)）。
- **单场景快速迭代 / 远程 Agent API / 录制 RGB**：支持 `--tasks s1,s6,s7 --episodes 2`、`--request-timeout-s 120`（用于远程 VLM/Agent API）以及 `--record-rgb`（在 `./vtla_eval_out/` 下保存三视角 RGB 图像与汇总报告 `summary.json`）。
- **隐藏集防泄露保证**：本地评测固定使用公开开发种子（默认 `--seed-base 20261`，标记为 `local_dev_eval`）；官方隐藏打榜种子严格隔离在 https://bench.luban.tech 评测后端。

### 5. 训练官方基线、运行 RUA / RUA+RL 参考控制器或提交 Agent API 打榜
- 官方 `ACT`、`Diffusion Policy` 与 `SmolVLA`（`Touch` vs. `Vision` 3×2 基线矩阵）完整训练与推理打包命令见 [baselines/README.md](baselines/README.md)。
- 榜单前排 O6 **Robot-Use Agent（RUA）** 参考实现（含离线 `hybrid-rua-no-llm`、联网 `hybrid-rua-gemini4neon` 与零 GPU `pure-rua-direct-gemini4neon`）见 [baselines/rua/README.md](baselines/rua/README.md)。
- 榜单榜首模块化 **RUA + RL** 参考实现（含 O6 联网 `rua-rl-online-gemini4neon`、离线 `rua-rl-offline` 以及 46-DoF L20 离线版 `l20/`）见 [baselines/rua_rl/README.md](baselines/rua_rl/README.md)。
- 外部 VLM / LLM / Agent API 联网打榜指南（需在 Dockerfile 显式声明 `LABEL org.evolabs.vtla.network="internet"`）见 [docs/agent-api-guide.zh-CN.md](docs/agent-api-guide.zh-CN.md)。

### 6. 配对触觉遮蔽（`TRI`）与 7 通道扰动代理
可使用 `scripts/tactile_perturb_proxy.py` 在任意 `evolabs.vtla.policy.v1` WebSocket 策略服务前透明注入全零遮蔽（`--mode masked`）、7 通道 `L1`/`L2` 触觉退化（`noise`、`gain`、`bias`、`failure`、`delay`、`dropout`、`deadband`）或 OOD 偏移：
```bash
python3 scripts/tactile_perturb_proxy.py \
  --port 8000 --upstream ws://127.0.0.1:8001 \
  --mode perturb --factor noise --level L2 --seeds 1,2,3,4,5
```

---

## 交流社区

微信扫码加入 **DexGauge 官方交流群**，获取评测更新、本地仿真支持与榜单交流：

<p align="center">
  <img src="assets/wechat-dexgauge-qr.png" alt="DexGauge 官方微信交流群二维码" width="180">
</p>

## 引用方式

如果 LinkerBot DexGauge 或官方基线对你的研究有所帮助，欢迎引用我们的论文（[arXiv 摘要页](https://arxiv.org/abs/2612.38303?context=cs.RO) · [arXiv PDF](https://arxiv.org/pdf/2612.38303)）：

**作者：** Langyong Shi, Pengfei Wang, Runru Zhang, Chengjin Pi, Yulong Zhao, Zhengxu Hou, Shuo Gao, Wenli Li, Lingfei Liao, Qiangang Zhu, Wei Cheng, Chaojie Dong, Xinyi Quan, Zixin Ye, Yongchao Huang, Chunle Gao, Yi He, Yuhang Li, Tongyu Wei, Zhiyu Sun, Huaxia Xia, Xiaoxiao Hu*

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

## 开源许可与致谢

- **代码**（`starter/`、`baselines/`、`scripts/`、`src/`、`tests/`、`tools/vtla-policy-check/`）：[Apache License 2.0](LICENSE)（`Copyright 2026 EvoLabs`）。
- **公开文档**（`docs/`）：[CC-BY-4.0](docs/LICENSE.md)。
- **第三方声明**：详见 [NOTICE](NOTICE)（包含对 OpenPI、msgpack-numpy、LeRobot 及 SmolVLM2 的开源归属声明）。
