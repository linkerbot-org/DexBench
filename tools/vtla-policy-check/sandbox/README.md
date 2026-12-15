# E2 本地共享 netns 沙箱原型

只使用本地 Docker 和 `vtla-policy-check` 依赖，不起 Kit，不拉取/推送镜像，不修改宿主防火墙、`daemon.json` 或全局 iptables。代码放在 `tools/vtla-policy-check/sandbox/`，因为可以直接复用 checker 的本体合同、协议探针和镜像静态检查，且保持无 Isaac 依赖。

## 拓扑

```text
宿主 checker
  │ WebSocket，仅 127.0.0.1
  ▼
宿主最小转发进程（替身，不是正式仿真链路）
  │ Unix socket，/tmp/vtla-e2-*/relay.sock
  ▼
relay 容器：--network none
  │ WebSocket，仅 127.0.0.1:8000
  ▼
策略容器：--network container:<relay>
```

relay 和策略共享独立 network namespace，实测两者 netns inode 相同、策略 `/sys/class/net` 只有 `lo`。没有 eth、默认路由、DNS 或到宿主/其他容器/外网的通道。唯一上游是随机短路径 Unix socket；宿主转发只是协议帧替身，不含正式仿真、鉴权、会话调度或时钟语义。

**共享 namespace 也意味着策略能访问 relay 的所有 lo 监听，relay 不是网络隔离边界。** 本原型 relay 只有 Unix socket 入口，不另开 TCP；自动核验共享 netns 的唯一 TCP LISTEN 为策略协议端口 8000。正式平台必须逐项核对 relay 的 lo 协议端口，禁止调试、指标或管理端口被策略意外访问。

## 启动身份门

默认 `--digest-mode registry`。`--manifest` 读取 E5 `evolabs.vtla.submission-manifest.v1`，其中 `image_digest` 是 **registry manifest digest**，不是 Docker config `Id`。CLI 校验四元组并重算 `submission_identity`，只接受 `repo@sha256:...`，按该引用 pull/inspect/启动，并要求 `RepoDigests` 包含同一 digest；不使用 tag 或本地 config Id 代替。

`--digest-mode local-config-id` 是显式离线测试模式：允许本地镜像引用，以 inspect `Id` 核对测试 fixture，报告写 `digest_mode=local-config-id`、`offline_only=true`。它不能成为正式提交或默认回退；把 `repo@digest` 传给该模式也会拒绝。

主要稳定拒绝码：

- `sandbox_submission_manifest_invalid`
- `sandbox_contract_mismatch`
- `sandbox_submission_identity_mismatch`
- `sandbox_registry_reference_required`
- `sandbox_local_mode_registry_reference`
- `sandbox_image_digest_mismatch`
- `sandbox_registry_pull_failed`

【待确认 E5】多架构 index 建议冻结实际执行的 `linux/amd64` 平台 manifest digest，而非 index digest；正式解析和提交规则尚未定稿。

`manifest.local.example.json` 只用于 local-config-id 模式。它的 judge/request/episode 哈希是全零占位，不是可提交榜单记录；镜像重建后必须重新生成 fixture。

## 运行约束

两个容器都使用只读 rootfs、`/tmp` tmpfs、`--cap-drop ALL`、`--security-opt no-new-privileges` 和 Docker 默认 seccomp。策略限制为 2 CPU / 4 GiB / 128 pids；relay 为 1 CPU / 512 MiB / 64 pids。relay 以宿主当前非 root UID 写入自有 socket，策略保持 `65532:65532`。

这些是本地原型参数，不是正式平台已确认配额。GPU 本轮不启用。

## 运行

先使用 [`../reference/Dockerfile`](../reference/Dockerfile) 构建本地 CPU 参考镜像（如 `vtla-reference-policy:o6-r2`）。从 `tools/vtla-policy-check` 目录、在已安装 checker 依赖的 Python 环境执行：

```bash
PYTHONPATH=src python -m sandbox.cli \
  --digest-mode local-config-id \
  --image vtla-reference-policy:o6-r2 \
  --manifest sandbox/manifest.local.example.json \
  --contract ar508_o6_right.v1 \
  --steps 50 \
  --negative \
  --output /tmp/vtla-sandbox-run-$(date +%s)
```

输出目录必须不存在。正式 registry 路径省略 `--digest-mode` 即可（默认就是 registry），但 `--image` 和 manifest 必须使用真实的同一 `repo@manifest-digest`。`--negative` 增加 DNS、网关 ICMP、宿主 22、其他容器、外网 HTTPS、UDP 53 和 rootfs 写反例；同时验证宿主能访问其他容器 HTTP 服务、策略 `/tmp` 可写，避免假阳性。

参与者日志和平台内部日志分开：

- `participant/policy.log`：只含策略容器输出；
- `internal/`：relay、宿主替身、Docker CLI、namespace/故障报告等内部记录。

这只是日志分置原型，不构成宿主多用户权限边界。

## 离线测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest -q
```

纯单测覆盖 E5 身份门、digest 不匹配、资源/namespace Docker 参数、短 Unix socket 路径、幂等清理和帧编解码；真实 Docker 正/反例单独通过上述 CLI 验收。

## 与正式平台的差距

没有多租户隔离与配额公平性、GPU 调度、节点间镜像/状态同步、registry 内容 attestations、生产 relay、会话鉴权、看门狗和跨节点生命周期。当前回收只覆盖本进程正常/异常退出，尚未覆盖宿主重启、进程崩溃、孤儿资源扫描和跨节点补偿回收。
