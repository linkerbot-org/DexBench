# VTLA-Bench（Luban Arena）Agentic 策略接入与打榜指南

本文档面向希望将 **Agentic 策略**（如分层 VLM/LLM 规划 + 底层技能原语、快慢双系统 System 2 / System 1、工具调用型策略、状态机与触觉闭环控制器等）接入 **VTLA-Bench · Luban Arena**（[https://bench.luban.tech](https://bench.luban.tech)）参与自动化沙箱评测与公开打榜的开发者。

---

## 1. 核心结论：Agentic 策略能否打榜？

**可以，且与端到端 VLA 完全平权打榜。**

VTLA-Bench 评测沙箱对参赛容器内部架构完全黑盒，不限定算法范式——只要容器对外实现统一的 **`evolabs.vtla.policy.v1`**（WebSocket + MessagePack）推理协议，即可进入正式隐藏集评测并计入榜单。

### 两种合规运行模式：本地全离线沙箱 vs. 受控公网 Agent API（`Online / API`）

评测沙箱支持两种合规运行模式，在主榜同台排名并通过徽标透明区分：

1. **全离线容器模式（`Offline`，默认模式，适合本地权重与高频闭环 Agent）**：
   - **所有未显式声明网络标签或声明 `LABEL org.evolabs.vtla.network="offline"` 的镜像均默认运行于全断网沙箱**，评测 Pod 仅放行回环 `lo`，完全阻断外网流量（无 `Online / API` 徽标，单步超时 **`30 s`**）。
   - 将本地轻量 VLM/LLM（如量化后的 Qwen2.5-VL-3B/7B、SmolVLM2 等）与规划器、技能库、IK / 触觉闭环控制器**一起打包进同一个 Docker 镜像**，在容器内部通过同进程或 `127.0.0.1` 完成调用。
2. **受控联网模式（`Online / API`，需显式开启，适合外部大模型 / 云端 Agent API）**：
   - 在 Dockerfile **显式声明 `LABEL org.evolabs.vtla.network="internet"`** 即可申请启用受控公网出网，容器无需打包大模型权重（支持 `org.evolabs.vtla.gpu-count="0"` 纯 CPU 极轻量适配器），允许访问公网 IPv4 HTTPS API，同时由 `net-lockdown` 严格封禁一切私网、K8s、云元数据与平台控制面地址。
   - 单步推理超时自动放宽至 **`120 s`**，成绩进入主榜并自动标注 **`Online / API`** 徽标。
   - **完整教程与零 GPU 异步适配器模板**见 **[agent-api-guide.zh-CN.md](agent-api-guide.zh-CN.md)** 与 [`starter/agent_api/`](../starter/agent_api/)；已在榜单上完整验证的 O6 **Robot-Use Agent（RUA）** 混合/纯技能参考实现见 [`baselines/rua/`](../baselines/rua/README.md)。

---

## 2. 沙箱硬约束与资源预算

所有提交镜像均会经过 `vtla-policy-check` 静态检查与运行时沙箱约束（定义见 `tools/vtla-policy-check/src/vtla_policy_check/limits.py` 与 `protocol.py`）：

| 约束维度 | 硬性规范 | 对 Agentic 策略的工程建议 |
| :--- | :--- | :--- |
| **镜像架构与体积** | `linux/amd64`，解压后 **`≤ 30 GB`** | 离线模式建议采用 FP8 / AWQ / 4-bit 量化；联网 API 模式仅需 ~200 MB 轻量适配器 |
| **用户与文件系统** | 非 root 运行（如 `USER 65532:65532`），rootfs 只读，`/tmp` tmpfs 可写 | 必须设置 `HOME=/tmp`，所有模型缓存、规划日志、推理引擎临时文件均写入 `/tmp` |
| **容器启动超时** | 从启动到 WebSocket 首次返回 metadata **`≤ 600 s`**（建议 `< 180 s`） | 在服务 `listen` 之前完成本地权重加载与 warm-up，避免首帧超时 |
| **单次推理超时** | 离线模式 **`30 s`**；联网 `Online / API` 模式 **`120 s`** | 本地策略利用「快慢双系统」；远程 API 策略推荐 `action_horizon=30..60` 异步并发插值 |
| **控制频率与动作语义** | `30 Hz`，`absolute_joint_position_rad`（`float32` / `float64`） | 动作块形状为 `(action_horizon, dims)`，`1 ≤ action_horizon ≤ 1000` |
| **支持本体合同** | `ar508_l20_bimanual.v1`（**46 维**）<br>`ar508_o6_bimanual.v1`（**26 维**）<br>`ar508_l20_right.v1`（**23 维**）<br>`ar508_o6_right.v1`（**13 维**） | 双臂含左右各 7-DoF ROKAE AR5-08 + 双手 LinkerHand L20（16×2）或 LinkerHand O6（6×2） |

---

## 3. 推荐架构：快慢双系统（System 2 + System 1）

在 `30 Hz` 控制循环和 `30 s` 单步超时限制下，**最适合 Agentic 策略的模式是「事件驱动慢规划 + 高频触觉闭环技能执行」**：

```text
WebSocket 观测帧 (prompt, state, images, tactile 5×12×6, vtla.episode_id, vtla.step)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  Episode State & Event Detector (容器内常驻，按连接/ID重置)  │
│  · 检测新 episode / 当前技能完成 / 触觉接触 / 滑移 / 超时     │
└───────────────┬────────────────────────────┬─────────────┘
                │ 仅在关键事件触发             │ 常规控制步 (<5 ms)
                ▼                            ▼
┌──────────────────────────────┐  ┌────────────────────────┐
│ System 2: 本地 VLM / 规划器   │  │ System 1: 技能原语执行器 │
│ · 解析 prompt + 多视角 RGB    │  │ · 笛卡尔/关节轨迹插值    │
│ · 结合触觉摘要选择子技能与参数 │──▶│ · 12×6/10×4 触觉滑移闭环 │
│ · 异常恢复与重规划            │  │ · 输出 (H, D) 目标关节角 │
└──────────────────────────────┘  └───────────┬────────────┘
                                              │
                                              ▼
                       MessagePack 响应: {"actions": float32[H, D], "info": {...}}
```

### 为什么这种架构在 VTLA-Bench 上特别有优势？
1. **规避视觉盲区与反捷径惩罚**：
   - `S3`（黑屏盲插）在遮挡阶段相机输出全黑；`S7`（盲抓软球）禁止碰前提前闭合手指（`closed_before_touch`）；`S6`（柔性叠杯）禁止捏扁纸杯（`cup_crushed`）。
   - Agent 的事件检测器可直接读取 `observation.tactile.left` / `observation.tactile.right`（`uint8`，L20 为 `(5, 12, 6)`，O6 为 `(5, 10, 4)`，5 指分别为 `Thumb / Index / Middle / Ring / Little`），在触觉非零接触触发后再切换至抓取/插入/柔顺力控技能。
2. **用 `action_horizon` 摊薄规划开销**：
   - 协议允许在 `metadata` 中声明合适的 `action_horizon`（例如 `4`～`15` 步，对应 `0.13 s`～`0.50 s`），既保持高频响应，又给慢思考留出充裕算力窗口。
3. **利用 `info` 字段记录 Agent 决策链路**：
   - 协议允许在每步返回中附带可选的 JSON 字典 `info`（序列化后 **`≤ 4096` 字节**），可用于记录当前激活的子技能名、阶段状态或规划器耗时，方便离线排错。

---

## 4. 协议精要（`evolabs.vtla.policy.v1`）

### 4.1 握手阶段：第一帧 `metadata`（严格校验）

每次建立 WebSocket 连接后，服务端必须**立即发送第一帧**经 MessagePack 编码的 `metadata` 字典：

- **必填字段**：`schema`、`embodiment`、`observation_keys`、`image_layout`、`action_horizon`、`model_name`
- **可选字段**：`image_size`、`image_resize`、`model_version`、`paper_url`、`code_url`
- **严格限制**：
  1. **不允许任何未定义字段**（否则触发 `policy_metadata_unknown_field`，整个作业直接拒绝）；
  2. **逐字节不可变**：平台首次连接会计算 `metadata` 原始字节的 SHA-256，后续每一条 episode 连接都会逐字节比对，**切勿在 metadata 中放入时间戳、随机 ID 或动态值**；
  3. **可用观测键**：
     - 状态：`observation.state`（`float32[D]`：`ar508_l20_bimanual.v1` 为 `46`，`ar508_o6_bimanual.v1` 为 `26`，`ar508_l20_right.v1` 为 `23`，`ar508_o6_right.v1` 为 `13`）
     - 任务指令：`prompt`（`str`）
     - 相机：`observation.images.<cam>`，可选相机为 `chest_left`、`chest_right`、`head_left`、`head_right`、`wrist_left`、`wrist_right`、`overview`（原生 `1280×720`，由平台按你声明的 `image_size` 与 `image_resize`（`stretch` / `letterbox`）统一缩放）
     - 触觉：`observation.tactile.right`（单/双臂）、`observation.tactile.left`（仅双臂），L20 形状 `(5, 12, 6)` `uint8`，O6 形状 `(5, 10, 4)` `uint8`
  4. **注意盲任务相机限制**：若评测套题启用盲视角限制，只允许声明合同允许的相机键，否则会触发 `blind_view_leak`。

### 4.2 推理循环：请求与响应格式

- **平台发来的观测字典**：包含你在 `observation_keys` 中声明的所有键，**外加平台自动附带的两个保留键**：
  - `vtla.episode_id`（`str`）：当前 episode 唯一标识（用于检测是否切换新 episode 并重置 Agent 记忆）
  - `vtla.step`（`int`）：当前控制步索引（从 `0` 递增）
- **服务端返回的动作字典**：
  - 仅允许键：`actions`（必填）、`info`（可选，JSON 字典 `≤ 4096 B`）、`server_timing` / `policy_timing`（可选计时字典）。**出现其他未知键会判定当集失败（`policy_response_unknown_field`）**。
  - `actions`：有限数值矩阵，形状 `(action_horizon, dims)`（`ar508_l20_bimanual.v1` 为 `(H, 46)`，`ar508_o6_bimanual.v1` 为 `(H, 26)`，`ar508_l20_right.v1` 为 `(H, 23)`，`ar508_o6_right.v1` 为 `(H, 13)`），不得包含 `NaN` / `Inf`。

---

## 5. 可运行 Agentic 策略服务端骨架

以下示例可直接复用 `vtla_policy_check.codec`，展示如何在协议约束内实现「慢思考规划器 + 快执行技能机 + 按 Episode 自动重置状态」：

```python
"""VTLA-Bench Agentic 策略服务端最小可运行骨架（evolabs.vtla.policy.v1）。"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from websockets.sync.server import serve

from vtla_policy_check import codec
from vtla_policy_check.contracts import load as load_contract
from vtla_policy_check.protocol import EPISODE_KEY, PROMPT_KEY, SCHEMA, STATE_KEY, STEP_KEY


def build_metadata(contract_id: str, action_horizon: int = 8) -> dict[str, Any]:
    contract = load_contract(contract_id)
    obs_keys = [
        STATE_KEY,
        PROMPT_KEY,
        "observation.images.head_left",
        "observation.images.wrist_right",
    ]
    if "left" in contract.tactile_sides:
        obs_keys.append("observation.images.wrist_left")
    for side in contract.tactile_sides:
        obs_keys.append(f"observation.tactile.{side}")

    return {
        "schema": SCHEMA,
        "embodiment": contract_id,
        "observation_keys": obs_keys,
        "image_layout": "HWC",
        "image_size": [224, 320],
        "image_resize": "letterbox",
        "action_horizon": action_horizon,
        "model_name": "my-agentic-vtla-policy",
        "model_version": "0.1.0",
    }


@dataclass
class AgentEpisodeState:
    episode_id: str = ""
    phase: str = "init"
    active_skill: str = "hold"
    skill_params: dict[str, Any] = field(default_factory=dict)
    replan_count: int = 0


class LocalAgenticPolicy:
    """容器内离线 Agentic 策略封装：负责预加载本地模型并执行快慢双系统闭环。"""

    def __init__(self, contract_id: str, action_horizon: int) -> None:
        self.contract = load_contract(contract_id)
        self.horizon = action_horizon
        # 在此处预加载本地离线 VLM/LLM（从镜像内路径加载，禁止联网下载）
        # self.vlm = load_local_vlm("/opt/models/qwen2.5-vl-3b-awq")

    def _should_replan(self, ep: AgentEpisodeState, obs: dict[str, Any]) -> bool:
        step = int(obs.get(STEP_KEY, 0))
        tac_r = obs.get("observation.tactile.right")
        has_touch = bool(tac_r is not None and int(np.count_nonzero(tac_r > 0)) >= 3)
        if step == 0 or ep.phase == "init":
            return True
        if ep.active_skill == "blind_sweep" and has_touch:
            return True  # 触觉事件触发状态跃迁（满足碰后再闭合要求）
        return False

    def _plan_high_level(self, ep: AgentEpisodeState, obs: dict[str, Any]) -> None:
        """System 2（慢思考）：基于 prompt + RGB + 触觉摘要决定下一个技能与参数。"""
        prompt = str(obs.get(PROMPT_KEY, ""))
        tac_r = obs.get("observation.tactile.right")
        active_taxels = int(np.count_nonzero(tac_r > 0)) if tac_r is not None else 0

        # TODO: 替换为你的本地 VLM / Planner / Skill Router 推理调用
        if ep.phase == "init":
            ep.phase = "approach"
            ep.active_skill = "blind_sweep" if "blind" in prompt.lower() else "approach_target"
        elif ep.active_skill == "blind_sweep" and active_taxels >= 3:
            ep.phase = "grasp"
            ep.active_skill = "compliant_tactile_grasp"
        ep.replan_count += 1

    def _run_skill_chunk(self, ep: AgentEpisodeState, obs: dict[str, Any]) -> np.ndarray:
        """System 1（快执行）：根据当前技能、关节状态与触觉反馈生成 (H, D) 关节目标。"""
        q_cur = np.asarray(obs[STATE_KEY], dtype=np.float32)
        # TODO: 替换为你的 IK / 轨迹生成器 / 触觉力控闭环技能库
        return np.repeat(q_cur[None, :], self.horizon, axis=0)

    def infer(self, ep: AgentEpisodeState, obs: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        ep_id = str(obs.get(EPISODE_KEY, ""))
        if ep_id and ep_id != ep.episode_id:
            ep.episode_id = ep_id
            ep.phase = "init"
            ep.active_skill = "hold"
            ep.skill_params.clear()
            ep.replan_count = 0

        if self._should_replan(ep, obs):
            self._plan_high_level(ep, obs)

        actions = self._run_skill_chunk(ep, obs)
        info = {
            "phase": ep.phase,
            "skill": ep.active_skill,
            "replans": ep.replan_count,
        }
        return actions, info


def serve_agentic_policy() -> None:
    host = "0.0.0.0"
    port = int(os.environ.get("VTLA_PORT", "8000"))
    contract_id = os.environ.get("VTLA_EMBODIMENT", "ar508_l20_bimanual.v1")
    horizon = int(os.environ.get("VTLA_ACTION_HORIZON", "8"))

    # 1. 先加载模型，再对外监听（确保首帧不超时）
    policy = LocalAgenticPolicy(contract_id, horizon)
    metadata_bytes = codec.packb(build_metadata(contract_id, horizon))

    def handler(ws) -> None:
        ws.send(metadata_bytes)
        ep_state = AgentEpisodeState()
        for raw_msg in ws:
            t0 = time.perf_counter()
            obs = codec.unpackb(raw_msg)
            actions, info = policy.infer(ep_state, obs)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            ws.send(codec.packb({
                "actions": np.asarray(actions, dtype=np.float32),
                "info": info,
                "server_timing": {"infer_ms": round(infer_ms, 2)},
            }))

    with serve(handler, host, port, compression=None, max_size=64 * 1024 * 1024) as server:
        print(f"Agentic VTLA policy listening on {host}:{port} ({contract_id})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    serve_agentic_policy()
```

---

## 6. 离线 Dockerfile 模板

```dockerfile
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ARG VTLA_EMBODIMENT=ar508_l20_bimanual.v1
LABEL org.evolabs.vtla.protocol=1 \
      org.evolabs.vtla.embodiment=${VTLA_EMBODIMENT} \
      org.evolabs.vtla.gpu-count=1

WORKDIR /opt/agentic-policy

# 安装 Python、推理框架与 vtla-policy-check 协议编解码包
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# 将离线权重与策略代码全部打入镜像（禁止运行时联网拉取）
COPY models/ /opt/models/
COPY agentic_policy_server.py ./

ENV VTLA_EMBODIMENT=${VTLA_EMBODIMENT} \
    VTLA_PORT=8000 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    HF_HOME=/tmp/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TORCH_HOME=/tmp/torch \
    XDG_CACHE_HOME=/tmp/.cache

USER 65532:65532
ENTRYPOINT ["python3", "-u", "/opt/agentic-policy/agentic_policy_server.py"]
```

> 关键点：
> - 若你的 Agent 为纯 CPU 规则/IK/触觉技能策略（不加载 GPU 模型），请将 `org.evolabs.vtla.gpu-count` 设为 `0`。
> - 务必显式设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 和 `HOME=/tmp`，确保在断网且 rootfs 只读环境下零隐式联网与写入报错。

---

## 7. 本地断网自检与提交打榜流程

### Step 1：本地离线沙箱验证（必做）
安装官方自检工具并在**断网 + 只读 rootfs + 连续两集握手**下模拟 50 步推理：

```bash
python3 -m pip install ./tools/vtla-policy-check

# 构建镜像
docker build --platform linux/amd64 \
  --build-arg VTLA_EMBODIMENT=ar508_l20_bimanual.v1 \
  -t my-agentic-vtla:v1 .

# 本地断网自检（GPU 策略）
vtla-policy-check my-agentic-vtla:v1 \
  --contract ar508_l20_bimanual.v1 \
  --steps 50 \
  --gpus '"device=0"'
```

确认输出全部通过（镜像体积 ≤ 30 GB、非 root、断网无异常、两次握手 metadata SHA-256 一致、动作维度与有限值合规、p95/max 延迟远低于 30 s）。

### Step 2：下载官方训练数据、公开仿真资产与本地闭环评测镜像
全量 7 任务双构型轨迹（`S1–S7`，L20 350 集 `31.85 GiB` + O6 350 集 `21.87 GiB`，共 700 集）、公开 OpenUSD / VBD 触觉仿真资产（机器人 USD、10 指四面体弹性体网格 `l20_vbd_10fingers_medium.npz` 与桌面道具 USD）以及本地 S1–S7 闭环仿真评测镜像均已公开发布：
- **训练数据集（Hugging Face）**：[https://huggingface.co/datasets/luban-arena/vtla-bench-dataset](https://huggingface.co/datasets/luban-arena/vtla-bench-dataset)
- **训练数据集（ModelScope 镜像）**：[https://modelscope.cn/datasets/luban-arena/vtla-bench-dataset](https://modelscope.cn/datasets/luban-arena/vtla-bench-dataset)
- **公开仿真与 VBD 触觉资产（Hugging Face）**：[https://huggingface.co/datasets/luban-arena/vtla-bench-assets](https://huggingface.co/datasets/luban-arena/vtla-bench-assets)
- **本地闭环评测镜像（GHCR，免登录）**：`docker pull ghcr.io/luban-arena/vtla-sim:v1.3.2`（运行 `-m vtla_s1_s7_eval.local_eval --policy-url ws://127.0.0.1:8000 --embodiment ar508_l20_bimanual.v1 --tasks all --episodes 5 --out /out`，支持公开开发种子本地调优）

```bash
# 方式 A：通过 Hugging Face 下载数据集与公开仿真资产
pip install -U "huggingface_hub[cli]"
huggingface-cli download --repo-type dataset luban-arena/vtla-bench-dataset --exclude "o6/*" --local-dir ./vtla_data
huggingface-cli download --repo-type dataset luban-arena/vtla-bench-dataset --include "o6/*" --local-dir ./vtla_data_o6
huggingface-cli download --repo-type dataset luban-arena/vtla-bench-assets --local-dir ./vtla_assets

# 方式 B：国内镜像通过 ModelScope 下载数据集
pip install -U modelscope
modelscope download --dataset luban-arena/vtla-bench-dataset --exclude "o6/*" --local_dir ./vtla_data
modelscope download --dataset luban-arena/vtla-bench-dataset --include "o6/*" --local_dir ./vtla_data_o6
```

### Step 3：推送 Harbor 并提交打榜
1. 打开 [https://bench.luban.tech](https://bench.luban.tech) → 切换到 **`Eval & Submit`** 标签页并完成 SSO 登录；
2. 按页面指引 `docker login` 并将镜像推送至你的私有 Harbor 仓库，记录不可变镜像摘要（`sha256:...`）；
3. 在提交表单中填入仓库名、`sha256` Digest，选择当期激活的隐藏评测集（如 `l20-bimanual-v1.1-hidden@2026-12`）提交即可自动进入隔离沙箱评测并上榜。

---

## 8. Agentic 策略常见踩坑排查清单

| 常见故障码 / 现象 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| `policy_metadata_unknown_field` | `metadata` 中多了自定义字段（如 `agent_type`） | 仅保留协议允许字段，扩展信息放到每步返回的 `info` 中 |
| `policy_response_unknown_field` | 返回字典多了 `thought` / `plan` 等顶层键 | 将思考链路/技能名嵌套在 `{"actions": ..., "info": {"skill": ...}}`（`≤ 4096 B`） |
| 断网启动失败 / `ConnectionError` | HuggingFace / tiktoken / timm 运行时尝试联网下载分词器或权重 | 构建阶段提前下载进 `/opt/models`，运行时设 `HF_HUB_OFFLINE=1` |
| `PermissionError` / `Read-only file system` | 缓存写到了 `/root`、`/home` 或 `/opt` | 设置 `HOME=/tmp`、`XDG_CACHE_HOME=/tmp/.cache`、`TORCH_HOME=/tmp/torch` |
| 单步超时（`> 30 s`） | 每一步都调用重型 VLM 自回归生成长 CoT | 改为事件触发式慢规划（仅在阶段转换/异常时调用 VLM），常规步走 `< 5 ms` 底层技能 |
| 跨集状态串扰 | 未在新建连接或 `vtla.episode_id` 变更时重置 Agent 记忆 | 在 WebSocket `handler` 内新建 `AgentEpisodeState`，同时监听 `vtla.episode_id` 变化重置 |
