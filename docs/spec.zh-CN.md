# Luban Arena（鲁班擂台）参赛者技术规格

版本：`1.0.0-rc1`  
容器推理协议：`evolabs.vtla.policy.v1`  
首发规则与判分锚点：`1.0.0-rc1`（`judge_hash = abc76c21a1408e28`）

本文档按 [CC-BY-4.0](LICENSE.md) 提供，建议署名为 `EvoLabs Luban Arena`。

> **状态说明**：本文档定义 Luban Arena 首发发布候选（**O6 右手 × v2 黄球抓放**）的参赛接口、评测沙箱边界、故障归因、计分与周隐藏集规则。赛道正式开放时间及评测节点 GPU/驱动支持矩阵以 [Luban Arena](https://bench.luban.tech) 公布为准；本地协议自检通过不代表赛道已开放或任务成功率达标。

## 1. 交付物与容器镜像要求

参赛交付物为推送至平台托管 Harbor（`registry.sim.luban.tech`）个人隔离项目 `c-<hash>` 的 OCI 容器镜像。代码、依赖和模型权重随镜像整体交付，唯一正式身份使用镜像 `sha256` manifest/index digest，不接受可变 tag 作为评测身份。

| 项目 | 规格要求 |
| --- | --- |
| 架构平台 | 必须包含 `linux/amd64` 运行镜像。支持提交单架构 manifest 或含 `linux/amd64` 子项的 OCI Image Index / Docker manifest list。 |
| 协议标签 | 必须声明 `org.evolabs.vtla.protocol=1`。 |
| 本体标签 | 必须声明 `org.evolabs.vtla.embodiment=<合同 id>`，首发赛道固定为 `ar508_o6_right.v1`。 |
| GPU 标签 | `org.evolabs.vtla.gpu-count` 可选，缺省为 `1`；首发允许值为 `0`（纯 CPU）或 `1`（单卡 GPU），超出平台上限返回预检/调度拒绝。`org.evolabs.vtla.gpu-memory-gb` 可选（正有限数，表示最低显存 GB）。 |
| 用户与入口 | 必须声明非 root `USER`（禁止 UID `0` / `root`），并提供有效 `ENTRYPOINT` 或 `CMD`；服务监听 `0.0.0.0:${VTLA_PORT}`（缺省 `8000`）。 |
| 镜像体积 | 解压后层大小总和上限为 **30 GB**（`30,000,000,000` bytes）。 |
| 文件系统与权限 | 托管沙箱强制 `readOnlyRootFilesystem: true`、`runAsUser: 65532`、`allowPrivilegeEscalation: false`、`capabilities.drop: ["ALL"]`；仅挂载 `/tmp` 可写（上限 **8 GiB**）。 |
| 网络隔离 | 评测 Pod 由特权 init 容器锁定 `iptables`/`ip6tables`，**完全禁止任何公网或内网出网流量**，仅保留 Pod 内 `lo` 回环供评测侧 `PolicyRelay` 连接策略端口。运行时不得下载任何权重或包。 |
| CUDA 与宿主驱动 | 镜像自行携带所需用户态 CUDA Runtime；宿主 GPU 型号与 NVIDIA 驱动支持矩阵（待决项 `D1`）随赛道开放同步在提交页公布。 |

平台向策略容器注入的标准环境变量：
- `VTLA_PORT`：WebSocket 服务监听端口（托管沙箱默认 `8000`）；
- `VTLA_EMBODIMENT`：当次评测本体合同 ID（如 `ar508_o6_right.v1`）；
- `VTLA_DEVICE`：`cuda:0`（当 `gpu-count >= 1`）或 `cpu`（当 `gpu-count == 0`，此时同时注入 `NVIDIA_VISIBLE_DEVICES=void`）；
- `VTLA_SEED`：供策略内部随机源复现初始化的整数种子（不等于隐藏环境随机化种子）。

## 2. Metadata 握手合同

每集（episode）建立一条新的 WebSocket 连接 `ws://127.0.0.1:${VTLA_PORT}/`。连接建立后，策略服务端必须**先主动发送一帧 MessagePack 字典 `metadata`**，随后进入“收观测 → 回动作”循环。同一次评测作业中所有连接收到的 `metadata` **原始字节 SHA-256 必须逐字节一致**，中途变化立即判为协议故障。

| 字段 | 类型与要求 |
| --- | --- |
| `schema` | 必填，固定为 `"evolabs.vtla.policy.v1"`。 |
| `embodiment` | 必填，必须等于平台注入的 `VTLA_EMBODIMENT`。 |
| `observation_keys` | 必填，列出策略订阅的公开观测键；平台只发送此处声明的键及保留的 `vtla.*` 键。 |
| `image_layout` | 必填，全部相机统一为 `"HWC"` 或 `"CHW"`（大小写敏感）。 |
| `action_horizon` | 必填，正整数，表示每次推理返回动作块中平台实际顺序执行的步数。 |
| `model_name` | 必填，用于榜单展示的非空模型名称字符串。 |

可选字段：`image_size`、`image_resize`（`"stretch"` 或 `"letterbox"`）、`model_version`、`paper_url`、`code_url`。v1 协议严格拒绝未定义的未知字段；`metadata` 用于公开审计与榜单展示，严禁写入凭据或隐私信息。

## 3. 消息交互、动作语义与超时预算

线协议采用 OpenPI 兼容的 WebSocket + MessagePack + `msgpack_numpy` 数组编解码：

1. **连接生命周期**：每个 episode 新建一条连接，episode 结束时由平台关闭连接（不另发结束帧）。策略收到新连接或检测到 `vtla.episode_id` 变化时，必须清空跨集历史状态。
2. **观测帧**：`PolicyRelay` 发送的字典仅包含 `metadata.observation_keys` 声明的键，外加不透明的 `vtla.episode_id`（不编码任何真值、任务参数或隐藏 seed）与从 `0` 严格递增的控制步序号 `vtla.step`。
3. **动作帧**：策略返回 `{"actions": np.ndarray}`（可选附带 `<= 4 KB` 的 JSON 兼容字典 `info`，测试阶段仅归档不外传）。`actions` 的 `dtype` 必须为 `float32` 或 `float64`，形状为 `[H, N]` 或单步 `[N]`，所有元素必须有限（无 `NaN`/`Inf`），`N` 等于本体合同关节维数，`H >= action_horizon`。
4. **锁步执行**：公共动作语义固定为 **`absolute_joint_position_rad`（关节绝对目标角，单位弧度）**，控制频率 **30 Hz**，仿真与推理严格锁步（`PolicyRelay` 顺序执行前 `action_horizon` 步后采下一帧观测，不在平台侧做 temporal ensemble）。
5. **固定指令**：首发套件任务自然语言 `prompt` 固定；未来若引入指令改写评测，将发布新的 `suite_version`。

| 阶段预算 | 阈值与超限处置 |
| --- | --- |
| 容器启动至首帧 `metadata` 可读 | **600 s**（外层作业总启动预算 630 s）；超时记为作业级 `policy_fault: startup_timeout`，整单记 `rejected_sandbox`，不进榜。 |
| 单次推理往返 | 硬上限 **30 s**；超限记当集 `policy_fault: inference_timeout`，当集 `0` 分并计入有效分母。 |
| 单集墙钟上限 | 任务仿真时长 **×20**；超限记当集 `policy_fault: episode_wall_budget`，当集 `0` 分并计入有效分母。 |

## 4. 观测合同与本体规格

| 数据类别 | 线格式定义 |
| --- | --- |
| 本体关节状态 | `observation.state`：`float32 [N]`，实测关节绝对位置（rad），关节顺序由本体合同固定。 |
| 相机 RGB 图像 | `observation.images.<camera>`：`uint8`，原始渲染分辨率 `1280×720`（可按 `metadata.image_size` + `image_resize` 由平台统一缩小，不允许放大或裁剪）。 |
| 触觉阵列 | `observation.tactile.right`（单手）/ `.left`：`uint8 [5, R, C]`，保留传感器原始 counts，不展平、不换算物理力单位。 |
| 语言指令 | `prompt`：UTF-8 字符串。 |

- **首发合同 `ar508_o6_right.v1`（AR5 右臂 + O6 六自由度灵巧手）**：状态与动作均为 **13 维**（7 臂 + 6 手），右手五指触觉形状为 **`[5, 10, 4]`**。
- 其他合同（`ar508_l20_right.v1` 23 维 / `[5, 12, 6]`、`ar508_l20_right_syn6.v1` 13 维及各双手合同）仅保留在本地 `vtla-policy-check` 供协议回归验证，**不在首发开放范围内**。
- **反作弊真值隔离**：盲视野任务禁止订阅被遮挡区域相机；触觉屏蔽条件下平台发送同形状全零矩阵且不附带条件标记；物体真值位姿、接触力、碰撞冲量、成功判定与随机化参数永不进入策略观测或策略容器文件系统。

## 5. 首发赛道与评测套件

- **首发赛道**：**O6 右手 × v2 黄球抓放**（Board A）
- **本体合同**：`ar508_o6_right.v1`
- **基准任务与规则**：`yellow_ball_asset_random_v2_rc1`，规则版本 `1.0.0-rc1`，权威判分器哈希 `judge_hash = abc76c21a1408e28`
- **周隐藏集套件标识**：`o6-right-v2-hidden@YYYY-Www`（例如首发周 `o6-right-v2-hidden@2026-W44`，每期固定 **50 集**）
- **任务目标**：策略控制右臂与 O6 灵巧手从源盒抓起随机化初始位姿的黄球，搬运至目标盒上方并在盒内平稳释放、待球静止放稳后撤手离开完成提交（`commit`）。

## 6. 故障归因、平台重试与有效分母

| 故障分类与作用域 | 计分与重试处理 |
| --- | --- |
| Episode 级 `policy_fault` | 策略在单集运行中发生超时、断连、非法动作或协议违例：当集 `success = False`、得 `0` 分、**计入有效分母**，不重跑。 |
| Job 级 `policy_fault` | 有效评测集建立前的镜像/协议/启动失败（如 `startup_timeout`、`embodiment` 不匹配）：整单标记 `rejected_sandbox`，不进入榜单，消耗 1 次当日提交配额。 |
| Episode 级 `platform_fault` | 仿真器或平台侧瞬态异常：评测器立即中止本轮尝试并上抛 `platform_failed`，由调度器在 5 分钟冷却后按逐字节相同的冻结请求与隐藏集自动重排整单（最多尝试 `attempt 0/1/2`）；独立调试 CLI `EvaluationJob` 亦支持单集 `--attempt-index 0..2`。 |
| 整单级 `platform_failed` | 节点抢占、调度器重启或 K8s 基础设施异常：调度器在 5 分钟冷却后自动重排整单，最多尝试 **3 次**（`MAX_PLATFORM_ATTEMPTS = 3`）；耗尽后记终态 `failed: platform_retry_exhausted` 并**自动退回参赛者当日配额**。 |
| `insufficient_evidence` / `unverified` | 安全或判分证据不完整：该集标记为 `unverified`，不折算为策略成功，且整单 `n_unverified > 0` 时不具备正式上榜资格（`leaderboard_eligible = false`）。 |

## 7. 计分规则（`1.0.0-rc1`）

单集得分公式：

```text
score = max(0, 100 × (0.60 × S + 0.30 × P + 0.10 × S × Q) − safety_deduction)
```

- **硬安全违规（Hard Violation）**：触发工作空间越界、自碰撞或环境硬碰撞上限时，当集直接记 `0` 分。
- **软安全扣分（`safety_deduction`）**：操作限额违规按类别扣分，同一集内同类别多次或跨物体触发只扣一次，每类扣 `10` 分，单集最多扣 `30` 分。
- **`S`（任务成功）**：完整合法完成全部阶段并撤手稳定为 `1`，否则为 `0`（过程质量 `Q` 乘以 `S`，未成功时 `Q` 不得分）。
- **`P`（保留进度，范围 `[0, 1]`）**：episode 结束时刻仍保持有效的里程碑加权和（中途达成但随后掉落/打翻的里程碑不保留）：

| 里程碑 | 含义 | 权重 |
| --- | --- | ---: |
| `touch` | 有效接触黄球 | 0.05 |
| `lift_clear` | 将球抬离源盒盒口高度 | 0.25 |
| `above_target` | 携球到达目标盒上方区域 | 0.10 |
| `release_in` | 在目标盒区域内释放黄球 | 0.15 |
| `settled_in` | 黄球在目标盒内静止放稳 | 0.15 |
| `commit` | 放稳后手部安全撤离完成 | 0.30 |

- **`Q`（过程质量，范围 `[0, 1]`）**：仅在 `S = 1` 时计算，由夹持力平稳度、释放质量（释放高度与释放速度等权）和首次接触冲量三项等权组成。
- **榜单聚合**：50 集全部通过证据校验（`n_unverified == 0`）且有效集数完整时 `leaderboard_eligible = true`，按平均分排序并同时披露成功率 Wilson 95% 置信区间。

## 8. 榜单身份四元组与多架构索引口径

每条提交的唯一密码学身份 `submission_identity` 由以下四元组规范化 JSON（键排序、无空白、UTF-8）计算 SHA-256 得到：

1. `image_digest`：参赛者提交的 registry manifest/index digest（`sha256:<64位小写hex>`）；
2. `contract_version`：本体合同版本（如 `ar508_o6_right.v1`）；
3. `suite_version`：周隐藏集版本（如 `o6-right-v2-hidden@2026-W44`）；
4. `judge_hash`：套件锁定的判分器哈希（如 `abc76c21a1408e28`）。

- **OCI Image Index / Manifest List 规则**：当参赛者提交多架构索引或带 Buildx attestation 的顶层 index digest 时，`submission_identity` 固定绑定该顶层 `image_digest`（保证与参赛者本地 `docker push` 输出一致）；平台预检自动跳过 attestation manifest，解析其中唯一的 `linux/amd64` 运行子 manifest（记为 `runtime_digest`）用于静态配置检查、不可变标签 `sub-<submission_id>` 锁定与评测节点拉取。
- **单集防篡改**：评测器在每个 `slot-XXX/` 生成只读（`0444`）8 字段 `evolabs.vtla.submission-manifest.v1`（含 `submission_identity`、`episode_key`、`request_sha256` 及四元组），权威 `vtla_bench` 判分与建榜阶段逐目录强制核验，任何不匹配或缺失直接拒绝建榜。

## 9. 周隐藏测试集与防泄露保证

- **周快照轮换**：隐藏集按 `o6-right-v2-hidden@YYYY-Www` 每周轮换，每期固定 50 集，跨周 seed 集合互不重叠；榜单按 `suite_version` 分区展示，历史周归档只读。
- **确定性 HMAC 种子派生**：受控主密钥先按 `(suite, snapshot)` 派生当周密钥 `weekly_secret`，再对 `(suite, snapshot, task, distribution, slot)` 规范化 JSON 计算 `HMAC-SHA256`，取前 8 字节大端整数模 `2**31` 生成该 slot 的仿真 seed，并单独派生 `commitment_key` 与公开 `seed_commitment`。
- **活跃期零泄露**：
  1. 隐藏集 Secret 仅挂载于评测容器只读路径（与策略容器物理隔离在不同的容器文件系统中），且策略容器全程无外网；
  2. 策略容器标准输出日志仅截取**首次向策略发起 WebSocket 连接前落盘的时间戳（`first_connect_unix`）之前**的启动日志（上限 64 KiB）供内部排障归档，接触任何评测会话或隐藏集观测后的日志一律截断丢弃；
  3. 活跃期公开 API（`/api/v1/submissions`、`/api/v1/leaderboard`）只返回聚合得分、门控状态与故障原因码，绝不返回隐藏 seed、`weekly_secret`、逐集轨迹图像、容器日志或内部账号标识（`account_sub` / `account_ref`）。
- **退役后公开可复核**：当周套件退役后，平台可公开完整 manifest 及逐 slot `(seed, commitment_key)`，任何第三方无需主密钥即可独立复算 `seed_commitment` 与 `episode_key`。

## 10. 提交配额与公平调度

- **每日配额**：每账号每 **UTC 自然日最多 3 次**提交；超限返回 HTTP `429`（`submission_quota_exceeded`）及下一 UTC 自然日重置时间。
- **扣次与退回**：预检拒绝与沙箱策略故障计次；平台故障耗尽（`platform_retry_exhausted`）自动全额退回该次当日配额；同一账号重复提交相同四元组直接幂等返回既有记录，不额外扣次；不同账号提交相同镜像 digest 彼此完全隔离（查他人提交一律返回 `404`）。
- **异常熔断**：单次评测 `platform_failed` 后该提交进入 5 分钟冷却窗口，期间调度器自动跳过该提交优先评测队列中其他参赛者的作业；同一账号在 24 小时滚动窗口内累计触发 5 次平台故障（含租约超时回收）时自动触发账号级暂停保护，防止异常镜像阻塞公共评测池。

本地接入与提交流程命令详见 [quickstart.zh-CN.md](quickstart.zh-CN.md)。
