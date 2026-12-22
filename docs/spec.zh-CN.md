# LinkerBot DexGauge 参赛者技术规格

版本：`seven-scene-0.3.2`  
容器推理协议：`evolabs.vtla.policy.v1`  
当前主赛道本体合同：`ar508_l20_bimanual.v1`（46-DoF）与 `ar508_o6_bimanual.v1`（26-DoF）统一多灵巧手赛道  
当前规则与判分锚点：`seven-scene-0.3.2`（`judge_hash = 2fa1eb0eba036454`）

本文档按 [CC-BY-4.0](LICENSE.md) 提供，建议署名为 `EvoLabs LinkerBot DexGauge`。

> **状态说明**：本文档定义 LinkerBot DexGauge 统一多灵巧手主赛道（**ROKAE AR5-08 × LinkerHand L20 双手 46-DoF / LinkerHand O6 双手 26-DoF × S1–S7 七场景**，当前活跃套件 `l20-bimanual-v1.1-hidden@2026-12` 原生同时接收 `ar508_l20_bimanual.v1` 与 `ar508_o6_bimanual.v1` 两种本体合同提交并自动分发至对应闭环仿真器、排行榜展示 `L20`/`O6` 构型徽标与筛选）。实时榜单与提交入口见 [https://bench.luban.tech](https://bench.luban.tech)。

## 1. 交付物与容器安全沙箱要求

参赛交付物为推送至平台托管 Harbor（`registry.sim.luban.tech`）个人隔离项目 `c-<hash>` 的 OCI 容器镜像。代码、依赖和模型权重随镜像整体交付，唯一正式身份使用镜像 `sha256` manifest/index digest，不接受可变 tag 作为评测身份。

| 项目 | 规格与安全要求 |
| --- | --- |
| 架构平台 | 必须包含 `linux/amd64` 运行镜像。支持提交单架构 manifest 或含 `linux/amd64` 子项的 OCI Image Index / Docker manifest list。 |
| 协议标签 | 必须声明 `org.evolabs.vtla.protocol=1`。 |
| 本体标签 | 必须声明 `org.evolabs.vtla.embodiment=ar508_l20_bimanual.v1`（紧凑型双手合同 `ar508_o6_bimanual.v1` 及单手合同 `ar508_l20_right.v1` / `ar508_o6_right.v1` 按对应赛道公告开放）。 |
| GPU 标签 | `org.evolabs.vtla.gpu-count` 可选，缺省为 `1`；允许值为 `0`（纯 CPU / Agent API 适配器）或 `1`（单卡 GPU），超出平台上限返回预检/调度拒绝。`org.evolabs.vtla.gpu-memory-gb` 可选（正有限数，表示最低显存 GB）。 |
| 网络模式标签 | `org.evolabs.vtla.network` 可选，允许值为 `"offline"`（**默认**，全断网沙箱）或 `"internet"`（需显式声明以启用受控公网出网 `Online / API` 模式，排行榜自动显示 `Online / API` 徽标）；填其他值在静态预检阶段拒绝（`image_network_label_invalid`）。 |
| 训练范式标签 | `org.evolabs.vtla.adaptation` 可选，用于在榜单标注并筛选策略的任务数据适应方式，允许值为 `"zero-shot"`（零样本，未使用 S1–S7 示教或仿真 RL 训练）、`"finetuned"`（公开 S1–S7 示教数据域内微调）或 `"rl"`（允许在公开仿真环境中进行 RL 交互训练）；填其他值在静态预检阶段拒绝（`image_adaptation_label_invalid`）。 |
| 用户与入口 | 必须声明非 root `USER`（禁止 UID `0` / `root`，推荐 `65532:65532`），并提供有效 `ENTRYPOINT` 或 `CMD`；服务监听 `0.0.0.0:${VTLA_PORT}`（缺省 `8000`）。 |
| 镜像体积 | 解压后层大小总和上限为 **30 GB**（`30,000,000,000` bytes）。 |
| 文件系统与权限 | 托管沙箱强制 `readOnlyRootFilesystem: true`、`runAsNonRoot: true`、`runAsUser: 65532`、`allowPrivilegeEscalation: false`、`capabilities.drop: ["ALL"]`、`seccompProfile: RuntimeDefault`；仅挂载 `/tmp` 可写。 |
| 网络隔离 | 评测 Pod 由隔离 init 容器锁定 `iptables`/`ip6tables` 并运行出网探针自检：`offline` 模式**禁止一切公网与内网出网流量**（仅保留 Pod 内 `lo` 回环）；`internet`（`Online / API`）模式仅放行公网 IPv4 DNS/HTTPS，**严格封禁全部私网、CGNAT、K8s、链路本地/云实例元数据网段及平台控制面地址**，IPv6 全禁。详见 [agent-api-guide.zh-CN.md](agent-api-guide.zh-CN.md)。 |
| 端口与进程审计 | 评测期间后台 `Auditor` 持续巡检 UID/端口状态，禁止策略之外监听未授权端口或跨容器探测。 |

平台向策略容器注入的标准环境变量：
- `VTLA_PORT`：WebSocket 服务监听端口（托管沙箱默认 `8000`）；
- `VTLA_EMBODIMENT`：当次评测本体合同 ID（主赛道为 `ar508_l20_bimanual.v1`）；
- `VTLA_DEVICE`：`cuda:0`（当 `gpu-count >= 1`）或 `cpu`（当 `gpu-count == 0`，此时同时注入 `NVIDIA_VISIBLE_DEVICES=void`）；
- `VTLA_NETWORK_MODE`：当前生效的沙箱网络模式（`"offline"` 或 `"internet"`）；
- `VTLA_SEED`：供策略内部随机源复现初始化的整数种子（不等于隐藏环境随机化种子）。

## 2. Metadata 握手合同

每集（episode）建立一条新的 WebSocket 连接 `ws://127.0.0.1:${VTLA_PORT}/`。连接建立后，策略服务端必须**先主动发送一帧 MessagePack 字典 `metadata`**，随后进入“收观测 → 回动作”循环。同一次评测作业中所有连接收到的 `metadata` **原始字节 SHA-256 必须逐字节一致**，中途变化立即判为协议故障。

| 字段 | 类型与要求 |
| --- | --- |
| `schema` | 必填，固定为 `"evolabs.vtla.policy.v1"`。 |
| `embodiment` | 必填，必须等于平台注入的 `VTLA_EMBODIMENT`（主赛道为 `"ar508_l20_bimanual.v1"`）。 |
| `observation_keys` | 必填，列出策略订阅的公开观测键；平台只发送此处声明的键及保留的 `vtla.*` 键。纯视觉消融模型可不订阅 `observation.tactile.*`。 |
| `image_layout` | 必填，全部相机统一为 `"HWC"` 或 `"CHW"`（大小写敏感）。 |
| `action_horizon` | 必填，正整数，表示每次推理返回动作块中平台实际顺序执行的步数。 |
| `model_name` | 必填，用于审计与标识的非空模型名称字符串。 |

可选字段：`image_size`、`image_resize`（`"stretch"` 或 `"letterbox"`）、`model_version`、`paper_url`、`code_url`。v1 协议严格拒绝未定义的未知字段；`metadata` 严禁写入凭据或隐私信息。

## 3. 消息交互、动作语义与超时预算

线协议采用 OpenPI 兼容的 WebSocket + MessagePack + `msgpack_numpy` 数组编解码：

1. **连接生命周期**：每个 episode 新建一条连接，episode 结束时由平台关闭连接。策略收到新连接或检测到 `vtla.episode_id` / `vtla.step == 0` 时，必须清空跨集历史隐状态与动作平滑缓存。
2. **观测帧**：`PolicyRelay` 发送的字典仅包含 `metadata.observation_keys` 声明的键，外加不透明的 `vtla.episode_id` 与从 `0` 递增的控制步序号 `vtla.step`。
3. **动作帧**：策略返回 `{"actions": np.ndarray}`（可选附带 `<= 4 KB` 的 JSON 兼容字典 `info`）。`actions` 的 `dtype` 必须为有限数值类型（推荐 `float32` 或 `float64`），形状为 `[H, D]` 或单步 `[D]`（`ar508_l20_bimanual.v1` 为 `D=46`，`ar508_o6_bimanual.v1` 为 `D=26`），所有元素必须有限（无 `NaN`/`Inf`），`H >= action_horizon`。
4. **锁步执行**：公共动作语义固定为 **`absolute_joint_position_rad`（关节绝对目标角，单位弧度）**，仿真与推理严格锁步（顺序执行前 `action_horizon` 步后采下一帧观测）。

| 阶段预算 | 阈值与超限处置 |
| --- | --- |
| 容器启动至首帧 `metadata` 可读 | **600 s**；超时记为作业级 `policy_fault: startup_timeout`，整单记 `rejected_sandbox`，不进榜。 |
| 单次推理往返 | 离线模式硬上限 **30 s**，联网 `Online / API` 模式硬上限 **120 s**；超限记当集 `policy_fault: inference_timeout`，当集 `0` 分并计入有效分母。 |
| 单集墙钟上限 | 按任务仿真时长倍乘预算控制；超限记当集失败并计入有效分母。 |

## 4. 观测合同与双本体规格（`ar508_l20_bimanual.v1` / `ar508_o6_bimanual.v1`）

| 数据类别 | 线格式定义 |
| --- | --- |
| 本体关节状态 | `observation.state`：`float32 [N]`，实测关节绝对位置（rad）。`ar508_l20_bimanual.v1` 为 **46 维**（双 7 轴 ROKAE AR5-08 + 双 16 自由度 LinkerHand L20，见 [`starter/ar508_l20_bimanual.v1.json`](../starter/ar508_l20_bimanual.v1.json)）；`ar508_o6_bimanual.v1` 为 **26 维**（双 7 轴 ROKAE AR5-08 + 双 6 自由度 LinkerHand O6，见 [`starter/ar508_o6_bimanual.v1.json`](../starter/ar508_o6_bimanual.v1.json)）。 |
| 相机 RGB 图像 | `observation.images.head_left`、`wrist_left`、`wrist_right`：`uint8`（支持按 `metadata.image_size` + `image_resize` 统一缩放）。 |
| 双手触觉阵列 | `observation.tactile.left`、`observation.tactile.right`：L20 为 `uint8 [5, 12, 6]`，O6 为 `uint8 [5, 10, 4]`（官方基线支持自动居中补零对齐至规范 `12×6` 网格）。 |
| 语言指令 | `prompt`：UTF-8 规范化英文任务指令字符串（与公开数据集一致）。 |

- **反作弊真值隔离**：全黑盲插任务（`S3`）在插入阶段相机帧强制全黑（由判分器审计 `blind_protocol_not_full_black`）；物体真值位姿、接触力、碰撞冲量、摩擦系数、突发载荷时刻与隐藏 seed **永不进入策略观测或策略容器文件系统**。

## 5. 主赛道七场景套件（`S1–S7`）

当前主赛道套件 `l20-bimanual-v1.1-hidden@2026-12` 共 **35 集隐藏测试**（7 个任务 × 每任务 5 个独立隐藏种子）：

| 代码 | 任务 ID | 物理引擎 | 核心挑战与反捷径约束（详见 `manipulation_v1.yaml`） |
| --- | --- | --- | --- |
| **S1** | `s1_grasp_slip_recovery` | MJWarp 2000Hz | 轻握铝罐并在随机向下载荷冲击下靠触觉快速收紧止滑；禁止预攥死（`overgrip_before_load`）。 |
| **S2** | `s2_inhand_reorient` | MJWarp 2000Hz | 掌心朝下悬空手内绕 +Z 轴重定向 90° 后放稳；禁止翻掌用视觉对位（`palm_not_down`）或借桌面支撑。 |
| **S3** | `s3_blind_insertion` | MJWarp 2000Hz | 全黑相机遮挡下靠触觉探孔完成精密轴孔插入。 |
| **S4** | `s4_bimanual_screw` | MJWarp 2000Hz | 左手稳持瓶身、右手协同旋拧瓶盖至脱离并保持不掉落。 |
| **S5** | `s5_tactile_handover` | MJWarp 2000Hz | 双手空中交接短棒：接收手未建立稳固接触前递送手不得提前松开。 |
| **S6** | `s6_vbd_cup_stack` | Newton VBD 200Hz | 双薄壳柔性纸杯**双手空中套叠**：左手稳持杯 B 抬起悬停，右手轻捏 VBD 纸杯 A 在 `[0.4 mm, 12.0 mm]` 侧壁形变窗与 `20 N` 双手握力上限内完成空中同轴套叠并放回桌面稳态（启用 `vbd_soft_contact=True` 闭环软接触触觉反馈，与公开训练集一致）。 |
| **S7** | `s7_vbd_blind_ball_grasp` | Newton 1.5.1 VBD 200Hz | 穿过三层 90 根真实物理弹簧硅胶刷毛盲盒帘幕（抓起前全视角球体可见像素占比 `<= 0.05%`）盲探抓取高顺应性软球并转移放稳，严禁碰前闭合或持续 `>= 50 ms` 过度挤压形变（`vbd_soft_contact=True` + `0.2 N` 触觉死区）。 |

全部任务的精确参数、阶段定义与指标说明见源码真源 [`src/vtla_bench/benchmark/config/scene_suites/manipulation_v1.yaml`](../src/vtla_bench/benchmark/config/scene_suites/manipulation_v1.yaml)。

## 6. 故障归因、平台重试与有效分母

| 故障分类与作用域 | 计分与重试处理 |
| --- | --- |
| Episode 级 `policy_fault` | 策略在单集运行中发生超时、断连、非法动作或协议违例：当集 `success = False`、得 `0` 分、**计入有效分母（35 集）**，不重跑。 |
| Job 级 `policy_fault` | 有效评测集建立前的镜像/协议/启动失败（如 `startup_timeout`、`embodiment` 不匹配）：整单标记 `rejected_sandbox`，不进入榜单，消耗 1 次当日提交配额。 |
| `platform_failed` | 仿真器、节点抢占、调度器重启或基础设施瞬态异常：由调度器自动按逐字节相同的冻结请求重排整单（最多尝试 `attempt 0/1/2` 共 3 次）；若耗尽转为 `failed: platform_retry_exhausted` 则**自动退回参赛者当日配额**。 |
| `insufficient_evidence` / `unverified` | 判分证据缺失：该集标记为 `unverified`；整单必须满足 **`n_unverified == 0` 且完整完成 35 集**才具备正式上榜资格（`leaderboard_eligible = true`）。 |

## 7. 计分规则与物理安全规范（`seven-scene-0.3.2`）

权威实现见 [`src/vtla_bench/benchmark/scenes/judge.py`](../src/vtla_bench/benchmark/scenes/judge.py)（`scorecard()`）：

### 7.1 无违规单集得分（满分 100）
```text
score = 60 × S + 30 × P + 10 × S × Q
```
- **`S ∈ {0, 1}`（任务通关）**：全部阶段与终态保持条件达成且无任何安全/规则违规时 `S = 1`，否则 `S = 0`。
- **`P ∈ [0, 1]`（阶段进度）**：该任务 `stage_weights` 中已达成阶段的权重和（贡献 `0–30` 基础进度分）。
- **`Q ∈ [0, 1]`（过程质量）**：仅在 `S = 1` 时生效，将滑移量、响应延迟、角度误差、柔性形变等指标按 `[good, bad]` 线性映射求均值（贡献 `0–10` 质量分）。

### 7.2 物理安全阈值与分级违规折算
1. **通用物理安全红线**（50 ms 持续时间滤波，过滤仿真求解器单帧数值尖峰）：
   - **手部接触力上限（`hand_force_limit`）**：持续 `>= 50 ms` 超过 **`35.0 N`** 触发安全违规；
   - **刚体穿模上限（`penetration_limit`）**：持续 `>= 50 ms` 超过 **`3.0 mm`（`0.003 m`）** 触发安全违规；
   - **自由掉落（`free_drop`）** 与 **柔性体过度挤压形变（`S6/S7`）**：按各场景阈值判定安全/任务违规。
2. **违规分级折算（`status = "violated"`）**：
   - 一旦出现任意安全违规（Safety Violation）或反捷径规则违规（Rule Violation，如 `overgrip_before_load`、`palm_not_down`），**强制 `S = 0`**（取消 60 分通关分与 10 分质量分），仅对已达成的阶段进度分 `30 × P` 保留折算：
     - 仅触发**单一类别**违规（仅安全违规 **或** 仅规则违规）：`score = 30 × P × 0.5`（上限 15 分）；
     - **同时触发**安全违规与规则违规：`score = 30 × P × 0.25`（上限 7.5 分）。
3. **榜单总分 `J` 与运行时诊断指标**：
   - 榜单总分 `J` 为 35 集单集得分的算术平均值；
   - 排行榜及提交诊断详情同时披露**通关集数（`passed`）**、各任务平均仿真耗时（`sim_s`）与**策略单次推理往返延迟均值（`lat_ms`）**；
   - `S6` / `S7` 闭环 Newton VBD 柔性物理子步默认启用 **Warp CUDA Graph 图捕获加速**（在保持 `< 0.04 mm` 物理等价精度的前提下实现 `6.7×–11.1×` 评测提速），并支持基于轨迹真值的确定性离线 RGB 复现渲染与视频回放合成。

## 8. 榜单身份四元组与防篡改校验

每条提交的唯一密码学身份 `submission_identity` 由规范化 JSON 四元组计算 SHA-256 得到：
1. `image_digest`（`sha256:<64位小写hex>`）
2. `contract_version`（`ar508_l20_bimanual.v1` 或 `ar508_o6_bimanual.v1`，按镜像声明的 `org.evolabs.vtla.embodiment` 绑定）
3. `suite_version`（如 `l20-bimanual-v1.1-hidden@2026-12`）
4. `judge_hash`（`2fa1eb0eba036454`）

同一参赛者多次上榜时，主榜单默认展示该账号的最高分记录（`account_best`），展开行可查看完整 7 场景分项诊断。

## 9. 隐藏测试集与防泄露保证

- **确定性 HMAC 种子派生**：受控密钥通过 `HMAC-SHA256` 为 35 个评测 slot 派生 31 位隐藏仿真种子，与公开训练集的 350 条演示及 GHCR 本地评测镜像（`ghcr.io/luban-arena/vtla-sim:v1.4.0`）使用的公开开发种子（`20261..20265`）完全独立、零重合。
- **活跃期零泄露**：隐藏集 Secret 仅只读挂载于评测容器（绝不进入策略容器）；`offline` 策略容器全程断网隔离，`internet`（`Online / API`）策略容器严格阻断全部私网、云元数据与平台控制面访问；策略容器首帧连接后的运行期标准输出一律截断不外传；公开 API 仅返回聚合分数与分项统计，绝不暴露隐藏种子或逐集原始轨迹。

## 10. 提交配额与公平调度

- **每日配额**：每账号每 **UTC 自然日最多 3 次**有效提交；平台故障耗尽（`platform_retry_exhausted`）自动退回配额；相同四元组幂等去重不额外扣次。
- **异常冷却与熔断**：单次 `platform_failed` 后进入冷却重试并优先让渡队列给其他参赛者；连续高频触发平台异常的账号自动触发熔断保护。

本地安全沙箱自检与提交流程命令详见 [quickstart.zh-CN.md](quickstart.zh-CN.md)。
