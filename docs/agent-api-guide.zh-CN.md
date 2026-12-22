# LinkerBot DexGauge — Agent API 联网打榜指南

本文档按 [CC-BY-4.0](LICENSE.md) 提供，建议署名为 `EvoLabs LinkerBot DexGauge`。

> **适用平台**：`https://bench.luban.tech`（当前活跃主赛道：`l20-bimanual-v1.1-hidden@2026-12`，主合同 `ar508_l20_bimanual.v1` 46-DoF，同时兼容紧凑型 `ar508_o6_bimanual.v1` 26-DoF 扩展合同，S1–S7 七场景共 35 集隐藏评测）  
> **适用对象**：通过外部 **LLM / VLM / Embodied Agent HTTP(S) API** 进行推理决策的参赛模型或具身智能体系统。配套可直接构建的轻量零 GPU 适配器模板见 [`starter/agent_api/`](../starter/agent_api/)，完整 **Robot-Use Agent（RUA）** 与模块化 **RUA + RL** 实战参考实现分别见 [`baselines/rua/`](../baselines/rua/README.md) 与 [`baselines/rua_rl/`](../baselines/rua_rl/README.md)。

---

## 1. 工作原理与整体架构

LinkerBot DexGauge（`bench.luban.tech`）现已**开放评测策略容器的受控公网出网能力（`Online / API` 模式）**。你的 Agent 无需把百亿参数大模型权重打入镜像，只需基于 [`starter/agent_api/`](../starter/agent_api/) 构建一个**极轻量（~200 MB、零 GPU）的协议适配器容器**推送至个人私有 Harbor 项目即可参与同榜评测：

```text
┌────────────────────── Kubernetes 隔离评测 Pod (luban-arena-eval) ──────────────────────┐
│                                                                                       │
│  [init: net-lockdown]  ──► 放行公网 IPv4 DNS/HTTPS，严格封禁私网/K8s/云元数据/控制面     │
│                                                                                       │
│  [judge (GPU)]  ── ws://127.0.0.1:8000 (msgpack_numpy) ──►  [policy (Agent 适配器)]    │
│  (仿真+判分+隐藏集)                                          (UID 65532, 只读根盘)      │
│                                                                        │              │
└────────────────────────────────────────────────────────────────────────┼──────────────┘
                                                                         ▼ 公网 HTTPS
                                                        外部 Agent / VLM / LLM API 网关
                                                    (DashScope / OpenAI 兼容网关 / 自建服务)
```

### 联网模式特性与安全边界一览

| 项目 | 规格说明 |
| --- | --- |
| **公网出网** | **默认严格断网（`offline`）**；如需开启联网模式，必须在 Dockerfile 显式声明 `LABEL org.evolabs.vtla.network="internet"`。开启后放行公网 IPv4 TCP/UDP/HTTPS，内置公共 DNS 解析 |
| **内网与平台隔离** | `net-lockdown` 强制封禁全部私有网段、CGNAT、链路本地/云实例元数据网段（`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`、`100.64.0.0/10`、`169.254.0.0/16` 等）及平台控制面地址，并执行出网自检探针；IPv6 全禁 |
| **榜单展示** | 与离线本地模型**同主榜排名**，排行榜自动标注 **`Online / API`** 徽标 |
| **零 GPU 支持** | 推荐声明 `org.evolabs.vtla.gpu-count="0"`（不占用策略侧 GPU，分配独立 CPU/内存资源） |
| **单步推理超时** | 联网模式单步推理预算自动放宽至 **`120 s`**（纯离线模式为 `30 s`） |
| **启动 / 单集 / 总超时** | 启动至首帧握手 `600 s`；单集墙钟上限 `1800 s`；整单作业上限 `6 h` |
| **并发评测** | S1–S7 评测器默认开启 **`4` 路任务组并发**，同时向 `ws://127.0.0.1:8000` 发起独立 WebSocket 连接 |
| **默认离线策略** | 未声明 `org.evolabs.vtla.network` 或声明 `"offline"` 的镜像均默认运行于全断网沙箱（无 `Online / API` 徽标，单步超时 `30 s`） |

---

## 2. 协议与数据规范（`evolabs.vtla.policy.v1`）

### 2.1 传输与首帧握手
- **监听地址**：`0.0.0.0:${VTLA_PORT}`（平台注入 `VTLA_PORT=8000`）。
- **通信格式**：WebSocket 二进制帧（`compression=None`，`max_size=64 MiB`），采用 OpenPI 兼容的 `msgpack_numpy` 序列化。
- **首帧握手（强约束）**：**每条 WebSocket 连接建立后，服务端必须立即主动发送 1 帧二进制 `metadata`**。同一作业内所有连接返回的 `metadata` 原始字节必须**逐字节完全一致**（平台校验 SHA-256，不一致直接判定 `rejected_sandbox`）。

### 2.2 `metadata` 字段白名单
不允许出现白名单以外的未知字段，否则整单拒绝（`policy_metadata_unknown_field`）：

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `schema` | 是 | 固定 `"evolabs.vtla.policy.v1"` |
| `embodiment` | 是 | 主赛道为 `"ar508_l20_bimanual.v1"`（46-DoF）；紧凑型双手赛道为 `"ar508_o6_bimanual.v1"`（26-DoF） |
| `observation_keys` | 是 | 订阅的观测键列表（按需订阅，见下表） |
| `image_layout` | 是 | `"HWC"` 或 `"CHW"`（VLM/Agent 推荐 `"HWC"`） |
| `action_horizon` | 是 | `int`，范围 `1..1000`（单次推理返回的动作步数，**Agent API 强烈推荐 `30`–`60`**） |
| `model_name` | 是 | 模型/Agent 名称（≤ 128 字符） |
| `image_size` | 否 | `[H, W]`，范围 `64 <= H <= 720`、`64 <= W <= 1280`（推荐 `[384, 384]` 或 `[360, 640]` 降低带宽与 Token 消耗） |
| `image_resize` | 否 | `"letterbox"` 或 `"stretch"`（仅在提供 `image_size` 时允许） |
| `model_version` / `paper_url` / `code_url` | 否 | 字符串元信息 |

### 2.3 观测输入（`obs` 字典）与动作输出
每次收到一帧 `obs`（仅包含你在 `observation_keys` 中声明的键 + 平台保留元信息键）：

| 键名 | 类型 / 形状 | 说明 |
| --- | --- | --- |
| `vtla.episode_id` | `str` | 当前剧集唯一 ID（**4 路并发时务必按此键隔离各 episode 会话记忆！**） |
| `vtla.step` | `int` | 当前控制步序号（从 `0` 开始，30 Hz，单集最多 `1200` 步） |
| `prompt` | `str` | 当前任务英文指令文本 |
| `observation.state` | `float32 (46,)` 或 `(26,)` | 当前关节绝对位置（弧度 `rad`；L20 双手 46-DoF，O6 双手 26-DoF） |
| `observation.images.head_left` | `uint8 (H, W, 3)` | 头部主视角 RGB |
| `observation.images.wrist_left` | `uint8 (H, W, 3)` | 左腕相机 RGB |
| `observation.images.wrist_right` | `uint8 (H, W, 3)` | 右腕相机 RGB |
| `observation.tactile.left` | `uint8 (5, 12, 6)` 或 `(5, 10, 4)` | 左手五指压阻触觉阵列（L20 为 360 taxels，O6 为 200 taxels，范围 `0–255`；纯视觉 Agent 可不订阅） |
| `observation.tactile.right` | `uint8 (5, 12, 6)` 或 `(5, 10, 4)` | 右手五指压阻触觉阵列 |

- **动作返回**：`{"actions": np.ndarray}`，形状 `(action_horizon, D)`，`float32` 或 `float64`（严禁 `NaN` / `Inf`），语义为**绝对关节目标角（`absolute_joint_position_rad`）**。
- **关节顺序合同**：
  - **46-DoF（`ar508_l20_bimanual.v1`）**：`0..6` 左臂 ROKAE AR5-08（7 DoF） → `7..13` 右臂 ROKAE AR5-08（7 DoF） → `14..29` 左手 LinkerHand L20（16 DoF：Thumb 4 + 其余四指各 3） → `30..45` 右手 LinkerHand L20（16 DoF），详见 [`starter/ar508_l20_bimanual.v1.json`](../starter/ar508_l20_bimanual.v1.json)。
  - **26-DoF（`ar508_o6_bimanual.v1`）**：`0..6` 左臂 ROKAE AR5-08（7 DoF） → `7..13` 右臂 ROKAE AR5-08（7 DoF） → `14..19` 左手 LinkerHand O6（6 DoF） → `20..25` 右手 LinkerHand O6（6 DoF），详见 [`starter/ar508_o6_bimanual.v1.json`](../starter/ar508_o6_bimanual.v1.json)。

---

## 3. Agent API 工程最佳实践（避坑必看）

1. **必须使用异步并发 HTTP 客户端 + 按 `vtla.episode_id` 隔离状态**
   - 评测器同时并发运行 4 个任务组，务必使用 `httpx.AsyncClient`（或 `asyncio.to_thread`）发起外部 HTTP 请求；**切勿在 `asyncio` 事件循环中直接调用同步阻塞的 `requests.post`**，否则 4 路连接会互相串行阻塞导致超时。
   - 对话历史、子目标规划缓存与动作平滑状态必须保存在 `sessions[episode_id]` 字典中，并在 `vtla.step == 0` 时重置。
2. **合理设置 `action_horizon`（推荐 `30`–`60`）**
   - 仿真控制频率为 30 Hz，单集最长 1200 步（40 秒）。若设 `action_horizon=1`，每集需发起 1200 次远程 API 请求，极易触发单集墙钟超时（`1800 s`）。
   - 推荐由远程 Agent / VLM 规划关键目标关节位姿或子技能参数，在适配器内做平滑插值生成 **`30` 步（1 秒）或 `60` 步（2 秒）** 的动作块，每集仅需 20–40 次 API 往返。
3. **API 限流与瞬断安全兜底**
   - 外部网关偶发 `429` / `5xx` / 网络抖动时，建议在单步 `120 s` 预算内做 2–3 次退避重试（单次 HTTP timeout 设为 `30–35 s`）；若重试仍失败，返回「保持当前 `observation.state`」的安全动作块而非抛异常断开 WebSocket，避免整集因断连直接记 `0` 分。
4. **API Key 最小权限与网关隔离建议**
   - 你的镜像存放在个人隔离私有 Harbor 项目 `c-<hash>` 中（仅本人与评测调度器可拉取），但仍**强烈建议不要把主账号长期高额度主密钥直接写进镜像**：推荐在自有公网服务器部署一层轻量转发网关，镜像内仅配置**限额、可随时吊销的单次打榜 Token**，评测完成后立即轮换或吊销。
5. **只读根文件系统与非 Root 运行**
   - 容器以 `UID 65532:65532` 运行，根文件系统严格只读，**仅 `/tmp` 可写**；请确保 `HOME=/tmp`、`TMPDIR=/tmp`，任何临时缓存或日志只写 `/tmp`。

---

## 4. 快速构建、本地自检与推送打榜

仓库已内置开箱即用的 Agent API 适配器模板 [`starter/agent_api/`](../starter/agent_api/)（含 [`agent_server.py`](../starter/agent_api/agent_server.py)、[`Dockerfile`](../starter/agent_api/Dockerfile) 与 [`requirements.txt`](../starter/agent_api/requirements.txt)）。

### 第 1 步：配置网关地址并构建 `linux/amd64` 镜像

编辑 `starter/agent_api/Dockerfile`（或通过环境变量/构建参数定制你的网关协议），然后构建：

```bash
export REGISTRY="registry.sim.luban.tech"
export PROJECT="c-xxxxxxxxxxxxxxxxxxxx"   # 登录 bench.luban.tech -> Eval & Submit 页面查看专属项目名
export REPO="my-agent-api"
export TAG="v1-$(date +%Y%m%d)"

docker build --platform linux/amd64 \
  -f starter/agent_api/Dockerfile \
  --build-arg EMBODIMENT=ar508_l20_bimanual.v1 \
  -t "${REGISTRY}/${PROJECT}/${REPO}:${TAG}" \
  starter/agent_api/
```

> 若你的混合 Agent 需要在容器本地同时运行轻量视觉编码器或 GPU IK/运动规划器，可将 `Dockerfile` 基础镜像改为 `FROM registry.sim.luban.tech/public/vtla-policy-base:cu128` 并将 `org.evolabs.vtla.gpu-count` 设为 `"1"`。

### 第 2 步：本地只读沙箱与 4 路并发自检（强烈推荐）

使用官方 `vtla-policy-check`（自动识别 `org.evolabs.vtla.network="internet"` 标签并启用联网沙箱与 `120 s` 超时预算）一键校验静态标签、只读根盘与多连接 `metadata` 恒定性：

```bash
pip install -e ./tools/vtla-policy-check
vtla-policy-check "${REGISTRY}/${PROJECT}/${REPO}:${TAG}" \
  --contract ar508_l20_bimanual.v1 \
  --steps 30 \
  --gpus none
```

也可以使用 [`starter/verify_policy_protocol.py`](../starter/verify_policy_protocol.py) 手动在只读容器上测试协议往返：

```bash
docker run --rm -d --name agent-smoke \
  --read-only --tmpfs /tmp:size=1g \
  --user 65532:65532 \
  -p 127.0.0.1:8000:8000 \
  "${REGISTRY}/${PROJECT}/${REPO}:${TAG}"

python3 starter/verify_policy_protocol.py --url ws://127.0.0.1:8000 --expect-tactile

# （可选）使用公开 GHCR 镜像对远程 Agent API 进行本地全量/单场景闭环评测（放宽单步超时至 120 s）
docker run --rm --gpus all --network host \
  -v "$PWD/vtla_eval_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_l20_bimanual.v1 \
  --tasks s1,s7 --episodes 2 --request-timeout-s 120 --out /out

docker rm -f agent-smoke
```

### 第 3 步：推送至 Harbor 并获取不可变 `sha256` 摘要

```bash
# 使用 Harbor CLI Secret 登录（首次需先用浏览器通过 OIDC 登录一次 https://registry.sim.luban.tech）
docker login registry.sim.luban.tech

docker push "${REGISTRY}/${PROJECT}/${REPO}:${TAG}"
docker inspect --format '{{index .RepoDigests 0}}' "${REGISTRY}/${PROJECT}/${REPO}:${TAG}"
```

### 第 4 步：在 `bench.luban.tech` 提交评测

1. 打开 `https://bench.luban.tech` → 登录账号 → 进入 **`Eval & Submit`** 页面。
2. 在 **Queue Sandbox Evaluation** 表单填写：
   - **Repository**：仅填项目内仓库名（例如 `my-agent-api`，不带域名、项目前缀或 tag）
   - **Image Digest**：粘贴上一步得到的 `sha256:<64位小写十六进制>`
   - **Evaluation Suite**：选择当前活跃赛道（如 `l20-bimanual-v1.1-hidden@2026-12`）
3. 提交后系统自动完成静态预检并调度至隔离评测沙箱运行 35 集 S1–S7 测试；评测完成后成绩自动进入排行榜并显示 **`Online / API`** 徽标。

---

## 5. 常见报错码（`reason_code`）速查

| 原因码 | 阶段 | 原因与解决方法 |
| --- | --- | --- |
| `image_protocol_label_missing` / `image_embodiment_mismatch` | 静态预检 | 缺少或写错 `org.evolabs.vtla.protocol="1"` 或 `org.evolabs.vtla.embodiment` |
| `image_network_label_invalid` | 静态预检 | `org.evolabs.vtla.network` 取值非法（仅允许 `"internet"` 或 `"offline"`） |
| `image_user_required` | 静态预检 | 镜像默认以 `root` 运行，Dockerfile 必须声明非 root 用户（如 `USER 65532:65532`） |
| `image_platform_unsupported` | 静态预检 | 非 `linux/amd64` 镜像（Apple Silicon 构建请加 `--platform linux/amd64`） |
| `network_egress_disabled` | 静态预检 | 站点临时关闭了联网评测开关，请等待恢复或提交 `org.evolabs.vtla.network="offline"` 离线镜像 |
| `policy_metadata_unknown_field` | 沙箱握手 | 首帧 `metadata` 含白名单外字段，请对照 §2.2 清理 |
| `startup_timeout` | 沙箱握手 | 启动 `600 s` 内未在 `0.0.0.0:$VTLA_PORT` 发送首帧 `metadata`（常见于写只读根盘崩溃或绑定 `127.0.0.1`） |
| `inference_timeout` | 单集推理 | 单步推理超过 `120 s`（离线模式为 `30 s`）；请调小外部 HTTP timeout 并确认未使用同步阻塞 HTTP 库 |
| `episode_timeout` | 单集运行 | 单集总时长超 `1800 s`；请增大 `action_horizon`（推荐 `30`–`60`）以减少单集远程 API 调用次数 |
