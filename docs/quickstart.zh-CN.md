# Luban Arena（鲁班擂台）参赛者本地自检与提交流程指南（首发发布候选）

本文档按 [CC-BY-4.0](LICENSE.md) 提供，建议署名为 `EvoLabs Luban Arena`。

> **状态说明**：本文档覆盖 **L20 双手**（主赛道合同 `ar508_l20_bimanual.v1`，46 DoF）、**O6 双手**（合同 `ar508_o6_bimanual.v1`，26 DoF）、**L20 右手**（合同 `ar508_l20_right.v1`，23 DoF）及 **O6 右手**（合同 `ar508_o6_right.v1`，13 DoF）四类 Luban Arena 本体合同。赛道是否开放接收公开提交以 [Luban Arena](https://bench.luban.tech) 实时状态为准；`vtla-policy-check` 本地通过只验证镜像与容器推理协议，不等于赛道已开放、托管沙箱验收通过或任务成功率达标。完整规则见 [spec.zh-CN.md](spec.zh-CN.md)；若接入外部 VLM / LLM / Agent HTTP API 打榜，请同时阅读 [agent-api-guide.zh-CN.md](agent-api-guide.zh-CN.md)。

## 1. 准备本地自检环境

- Python 需要 `>=3.11`；`vtla-policy-check` 本身不依赖 Isaac Sim。
- 需要可用的 Docker CLI 和本地镜像守护进程；checker 只检查本地镜像，**不执行 pull 或 push**。
- 从仓库根目录创建独立虚拟环境并安装 checker：

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install ./tools/vtla-policy-check
vtla-policy-check --version
```

## 2. 构建并自检 CPU 参考镜像

参考策略不加载模型权重：有 `observation.state` 时保持当前关节位置，否则返回零动作。它仅用于验证镜像静态约定与 WebSocket 推理协议，不代表任务 baseline 或成功率。

```bash
cd tools/vtla-policy-check
docker build -f reference/Dockerfile -t vtla-reference-policy:o6-r2 .
vtla-policy-check vtla-reference-policy:o6-r2 \
  --contract ar508_o6_right.v1 \
  --steps 50 \
  --gpus none
```

L20 右手（23 DoF）与 L20 双手（46 DoF）赛道同样支持本地自检与构建：

```bash
# L20 右手赛道（ar508_l20_right.v1）
docker build -f reference/Dockerfile \
  --build-arg VTLA_EMBODIMENT=ar508_l20_right.v1 \
  -t vtla-reference-policy:l20-right .
vtla-policy-check vtla-reference-policy:l20-right \
  --contract ar508_l20_right.v1 \
  --steps 50 \
  --gpus none

# L20 双手赛道（ar508_l20_bimanual.v1，46 DoF）
docker build -f reference/Dockerfile \
  --build-arg VTLA_EMBODIMENT=ar508_l20_bimanual.v1 \
  -t vtla-reference-policy:l20-bimanual .
vtla-policy-check vtla-reference-policy:l20-bimanual \
  --contract ar508_l20_bimanual.v1 \
  --steps 50 \
  --gpus none

# O6 双手赛道（ar508_o6_bimanual.v1，26 DoF）
docker build -f reference/Dockerfile \
  --build-arg VTLA_EMBODIMENT=ar508_o6_bimanual.v1 \
  -t vtla-reference-policy:o6-bimanual .
vtla-policy-check vtla-reference-policy:o6-bimanual \
  --contract ar508_o6_bimanual.v1 \
  --steps 50 \
  --gpus none
```

自检通过时 CLI 输出 JSON 报告（`ok: true`），退出码为 `0`；失败时输出失败阶段与结构化错误原因码，退出码为 `1`。

## 3. 从参考模板接入自己的策略镜像

以 [`tools/vtla-policy-check/reference/Dockerfile`](../tools/vtla-policy-check/reference/Dockerfile) 为最小模板：

```dockerfile
FROM python:3.12.15-slim@sha256:a0f57064cbdcd6285fa45f51237ab0b35ea8ebaed06a1f5973e89e19dfb86704

ARG VTLA_EMBODIMENT=ar508_o6_right.v1
LABEL org.evolabs.vtla.protocol=1 \
      org.evolabs.vtla.embodiment=${VTLA_EMBODIMENT} \
      org.evolabs.vtla.gpu-count=0

WORKDIR /opt/vtla-policy-check
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN pip install --no-cache-dir .

ENV VTLA_EMBODIMENT=${VTLA_EMBODIMENT} \
    VTLA_DEVICE=cpu \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp
USER 65532:65532
ENTRYPOINT ["python", "-m", "vtla_policy_check.reference_server"]
```

接入自有模型时的关键要求：

- **打包与网络模式**：本地权重模型请在 `docker build` 阶段将代码、依赖与权重全部打入镜像（运行时不可动态 `pip`/Hugging Face 下载；可声明 `org.evolabs.vtla.network="offline"` 强制全断网评测）。若接入外部 VLM / LLM / Agent HTTP(S) API，可声明 `org.evolabs.vtla.network="internet"`（`Online / API` 模式，单步超时 `120 s`，详见 [`docs/agent-api-guide.zh-CN.md`](agent-api-guide.zh-CN.md) 与 [`starter/agent_api/`](../starter/agent_api/)）。
- **监听与入口**：必须声明非 root 数字或命名 `USER`，并提供 `ENTRYPOINT` 或 `CMD`；服务监听 `0.0.0.0:${VTLA_PORT}`（缺省 `8000`），每条连接先发一帧固定字节的 MessagePack `metadata`，再循环收观测回动作。
- **只读根文件系统**：沙箱以 `readOnlyRootFilesystem: true`、UID `65532:65532`、`drop ALL capabilities` 运行，仅 `/tmp`（上限 8 GiB）可写；请将 `HOME`、`XDG_CACHE_HOME` 等指向 `/tmp`。
- **GPU 声明**：需要单卡推理的策略请将标签设为 `org.evolabs.vtla.gpu-count=1`（缺省未写时按 `1` 处理，平台当前上限为 `1`），并按 `VTLA_DEVICE` 选择设备；`gpu-count=0` 的镜像在托管沙箱中会被注入 `NVIDIA_VISIBLE_DEVICES=void`，看不到宿主 GPU。
- **官方预构建 CUDA 12.8 公共基础镜像与基线模板**：平台提供预装 PyTorch 2.7 + CUDA 12.8（原生兼容评测节点 RTX PRO 5000 Blackwell）+ LeRobot + `websockets` + `msgpack` 的公共底座 `registry.sim.luban.tech/public/vtla-policy-base:cu128`。可直接基于仓库根目录下的 [`starter/Dockerfile`](../starter/Dockerfile) 在数秒内完成增量打包，或参考 [`baselines/`](../baselines/) 中 `ACT`、`Diffusion Policy` 与 `SmolVLA`（`3×2` 视觉 vs. 触觉基线矩阵）的完整训练及推理容器实现。
- **宿主驱动兼容（待公布矩阵 D1）**：请勿仅根据本机 GPU 可运行推断线上节点兼容；正式开放时以提交页公布的评测节点 GPU 型号与最低 NVIDIA 驱动版本矩阵为准。

## 4. 自检自有本地镜像

将 `<本地镜像>` 替换为本机已构建的镜像标签或 ID。

CPU 镜像自检：

```bash
vtla-policy-check <本地镜像> \
  --contract ar508_o6_right.v1 \
  --steps 50 \
  --gpus none
```

单卡 GPU 镜像自检（选择本机 GPU 0）：

```bash
vtla-policy-check <本地镜像> \
  --contract ar508_o6_right.v1 \
  --steps 50 \
  --gpus '"device=0"'
```

checker 依次校验镜像架构（`linux/amd64`）、解压体积上限（30 GB）、OCI 标签、非 root `USER` 与启动入口，随后在无外网网关的 Docker `--internal` 网络中启动容器，验证两次独立连接的 `metadata` 原始字节完全一致，并发送 50 步公开合同形状观测核对动作维度、有限值与推理时延（启动上限 600 s、单步硬上限 30 s）。

## 5. 镜像推送与打榜提交流程（赛道开放后）

当 [Luban Arena](https://bench.luban.tech) 开放对应周套件（例如 `l20-right-v1-hidden@2026-W47`、`l20-bimanual-v1-hidden@2026-W47` 或 `o6-right-v2-hidden@2026-W47`）接收提交时，按以下步骤推送并提交：

1. **登录站点自动开通隔离仓库**：访问 `https://bench.luban.tech` 完成 OIDC 登录，平台会自动为当前账号分配独立的私有 Harbor 项目 `c-<20位哈希>`（可在页面个人信息区查看）。
2. **获取 Harbor CLI Secret 登录镜像仓**：使用同一账号登录 `https://registry.sim.luban.tech`（OIDC 登录），在右上角 **User Profile（用户配置）** 复制 **CLI Secret** 执行登录（切勿使用网页登录密码）：
   ```bash
   docker login registry.sim.luban.tech -u <你的Harbor用户名>
   ```
3. **推送 `linux/amd64` 镜像并记录 Digest**：
   ```bash
   docker buildx build --platform linux/amd64 \
     -t registry.sim.luban.tech/<你的c-项目名>/policy:v1 \
     --push .
   ```
   从推送输出或 `docker buildx imagetools inspect` 中复制形如 `sha256:<64位小写hex>` 的 **registry manifest digest**（勿填 `docker image inspect` 的本地 config `Id`）。
   - 若工具链默认推送了 OCI Image Index / Docker manifest list（例如 Buildx provenance attestation），可直接提交该顶层 index digest：平台保留你提交的 digest 作为幂等与榜单身份，同时自动解析其中唯一的 `linux/amd64` 子镜像执行静态检查并打上不可变标签 `sub-<submission_id>`（无 `linux/amd64` 子项时返回 `image_platform_unsupported`）。
4. **在提交页提交三元组**：在 `https://bench.luban.tech` 提交表单填写：
   - `repository`：项目内仓库路径（例如 `policy`，不含 `c-.../` 前缀）；
   - `image_digest`：`sha256:<64位小写hex>`；
   - `suite_version`：当周开放套件（例如 `l20-right-v1-hidden@2026-W47`、`l20-bimanual-v1-hidden@2026-W47` 或 `o6-right-v2-hidden@2026-W47`）。
5. **配额与结果查询**：
   - 每账号每 **UTC 自然日最多 3 次**有效提交（超限返回 `submission_quota_exceeded` 及下次重置 UTC 时间）。
   - 预检拒绝（`rejected_precheck`）与沙箱策略故障拒绝（`rejected_sandbox`）计入当日配额；平台自身故障自动重试最多 3 次，若耗尽转为 `failed: platform_retry_exhausted` 则**自动退回当日配额**；同一提交四元组（`submission_identity`）幂等重复提交直接返回已有结果且不重复扣次。

## 6. 提交前核对清单

- [ ] 镜像架构为 `linux/amd64`，含 `org.evolabs.vtla.protocol=1`、`org.evolabs.vtla.embodiment`（`ar508_l20_bimanual.v1` / `ar508_o6_bimanual.v1` / `ar508_l20_right.v1` / `ar508_o6_right.v1`）、`org.evolabs.vtla.gpu-count`（`0` 或 `1`），可选声明 `org.evolabs.vtla.network`（`"offline"` 或 `"internet"`），并声明非 root `USER` 与有效入口。
- [ ] 运行时只写 `/tmp`；离线模型权重与分词器/处理器已全部打入镜像（联网 `Online / API` 适配器见 [agent-api-guide.zh-CN.md](agent-api-guide.zh-CN.md)）。
- [ ] WebSocket 首帧 `metadata` 字段完整、跨连接字节完全恒定，且不含任何密钥或宿主敏感路径。
- [ ] 新连接或 `vtla.episode_id` 变化时清空跨集隐状态，动作满足 30 Hz `absolute_joint_position_rad` 合同维度与有限值要求。
- [ ] 本机 `vtla-policy-check` 50 步自检返回 `ok: true`。
- [ ] 推送至本人 `c-<hash>` Harbor 项目后，使用 registry 返回的 `sha256:...` manifest/index digest 提交。
