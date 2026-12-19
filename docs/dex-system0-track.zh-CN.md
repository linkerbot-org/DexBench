# Dex System 0 高频触觉反射赛道规格说明（v1.1 轻改造）

**LinkerBot DexBench**（原名 VTLA-Bench，完整兼容既有 `evolabs.vtla.policy.v1` 协议、镜像与历史榜单）。本文说明其下的 **Dex System 0 高频触觉反射子赛道**。

本文说明 **S2 / S1 / Dex System 0** 三层评测定位、新增的 **100 / 200 Hz 去视觉高频赛道** 使用方式，以及当前版本（`v1.1`）的技术边界与演进路线。

---

## 1. 为什么要做 Dex System 0 分层？

在具身智能分层范式中：

- **S2（Semantic / Agent Planner）**：高层语义规划、子目标分解与异常重规划（秒级，`Online / API` VLM/Agent）；
- **S1（Visuomotor Policy）**：视觉定位、动作生成与多模态策略（~28.6 Hz，`28.6 Hz` `E2E` 赛道）；
- **Dex System 0（Contact & Tactile Reflex）**：灵巧手最后一厘米的接触物理、载荷突变止滑、隐状态估计、柔顺控力与安全边界守护（**100–200 Hz / 5–10 ms**）。

> **明确范围**：本基准聚焦 **桌面双臂/单臂 + 多指灵巧手（L20 / O6）的接触层 Dex System 0**，不包含移动底盘或双足全身平衡（Whole-Body Loco-Manipulation）。

---

## 2. 两条赛道对比（完全向后兼容，不改动物理与裁判）

| 赛道 | CLI 参数 | 物理步长 / 控制频率 | 视觉输入 | 适用对象 |
|---|---|---|---|---|
| **E2E / S1–S2 赛道**（默认） | `--track e2e` | MJWarp `2000 Hz` ÷ `70` = **`28.57 Hz` (35 ms)**；VBD `200 Hz` ÷ `7` = **`28.57 Hz`** | 3 路 RGB + 本体 + 触觉 + prompt | 端到端 VLA / BC / VLM Agent（保留全部既有榜单成绩） |
| **Dex System 0 赛道**（新增） | `--track s0 --control-hz 200`（或 `100`） | MJWarp `2000 Hz` ÷ `10/20` = **`200 / 100 Hz` (5 / 10 ms)**；VBD `200 Hz` ÷ `1/2` = **`200 / 100 Hz`** | **去视觉**（仅本体 + 触觉 + prompt；自动跳过 RTX 渲染） | 高频触觉反射、Residual PPO、导纳/柔顺控制、分层 `S1/S2 + S0` 底层控制器 |

- 物理引擎与裁判 **`seven-scene-0.3.2`（`judge_hash = 2fa1eb0eba036454`）零修改**；
- `S1–S5` 在 `200 Hz` 下与裁判 200 Hz 真值网格 **1:1 对齐**（`stride_ticks = 1`），`S6–S7` 每 1 个 VBD 物理帧响应一次。
- **诚实边界**：`v1.1` 为保持向后兼容，动作指令仍为关节位置目标 `position_rad`（`evolabs.vtla.policy.v1`）。直接力矩（torque）与变阻抗（`kp, kd`）指令字段作为 `EXT-D (RFC)` 在下一版本规划中推进。

---

## 3. 公开并行 RL 训练环境 & 快速运行 Dex System 0 本地闭环评测（200 Hz）

已开放脱敏版 **64-Env GPU 并行训练环境（S1 · 支持 `28.57 / 100 / 200 Hz`，内置训练种子 `[1, 19999]` 防火墙，严禁接触开发/留出/隐藏测试种子）**：见 [envs/s1_dex_s0_vec/README.md](../envs/s1_dex_s0_vec/README.md)。

1. 启动去视觉、零渲染、`action_horizon=1` 的最小模板服务（或用 `envs/s1_dex_s0_vec/serve_s0_policy.py` 加载自训 RL 权重）：

```bash
VTLA_PORT=8000 VTLA_EMBODIMENT=ar508_o6_bimanual.v1 python3 starter/s0_reflex_server.py
```

2. 使用公开仿真镜像运行 `--track s0 --control-hz 200`：

```bash
docker run --rm --gpus all --network host -v "$PWD/dex_s0_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.3.2 -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_o6_bimanual.v1 \
  --track s0 --control-hz 200 \
  --tasks s1 --episodes 5 --out /out
```

若策略 metadata 中仍声明了 `observation.images.*`，`--track s0` 默认会拒绝运行以防止视觉与高频 S0 混考（确需联调耦合架构时可显式加 `--render-mode online`）。

---

## 4. 首批 Dex System 0 参考实验证据（S1，7 组 × 20 新种子 = 140 集）

在完全未参与调参的新种子 `30101–30120`（`N = 20 / 组`，零特权泄露，未改官方裁判 `seven-scene-0.3.2`）上，我们对 **S1 负载冲击止滑（AR5-08 + LinkerHand O6）** 完成了阶段性模态分工消融：

| 实验组 | 架构定位 | 通关率 `PASS` | `mean_J` | `mean_P` | 预紧超预算 (`overgrip`) | 跌落 (`drop`) | 近中心 9 集 | 偏移 11 集 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A · Phase-clean Prior** | 无 RL 先验 | `1/20` (5%) | `10.85` | `0.432` | `5/20` | `2/20` | `0/9` | `1/11` |
| **E0 · Vision + Prior** | 仅 S1 视觉对齐（无 S0） | `2/20` (10%) | `15.94` | `0.680` | `14/20` | `1/20` | `1/9` | `1/11` |
| **B · Residual PPO-Proprio** | 仅本体 RL（无触觉） | `4/20` (20%) | `27.33` | `0.722` | `2/20` | `1/20` | `2/9` | `2/11` |
| **C · Run 12b Tactile Masked** | 推理置零触觉对照 | `0/20` (0%) | `7.71` | `0.942` | `20/20` | `1/20` | `0/9` | `0/11` |
| **D · Run 12b Blind Tactile** | 纯盲触觉 S0（无视觉） | `6/20` (30%) | `37.97` | `0.850` | `5/20` | `0/20` | `5/9` | `1/11` |
| **E1 · Vision + Frozen Run 12b** | 视觉 + 冻结盲 S0（零样本） | `4/20` (20%) | `30.89` | `0.752` | `1/20` | `0/20` | `2/9` | `2/11` |
| **E2 · Vision + Tactile PPO** | **S1 视觉对齐 + 触觉 S0 联合训练** | **`12/20` (60%)** | **`63.63`** | **`0.847`** | **`0/20`** | **`0/20`** | **`7/9`** | **`5/11`** |

核心配对检验（双侧精确 McNemar / 精确置换检验，`N=20`）：
- **触觉因果依赖（`C → D`）**：PASS `0% → 30%`（`p = 0.031`），`ΔJ = +30.26`（`p = 0.00015`）；
- **单加视觉不够（`E0 → E2`）**：PASS `10% → 60%`（`p = 0.013`），`ΔJ = +47.69`（`p = 0.0042`）；
- **联合分工突破（`B → E2` / `E1 → E2`）**：PASS 均 `+8/-0`（`p = 0.0078`）；相对纯盲触觉 RL（`D → E2`），偏移子集通关率从 `1/11` 跃升至 **`5/11`**。

*(注：该 7 组参考实验运行在现有 `28.57 Hz` `v1.1` 口径下并与 `G=verified` 35 集月度全量盲测榜单严格区分展示；后续将在 `--track s0 --control-hz 200` 上补充高频参考基线。)*
