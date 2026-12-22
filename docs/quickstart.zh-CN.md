# LinkerBot DexGauge 参赛者本地自检与提交流程指南

本文档按 [CC-BY-4.0](LICENSE.md) 提供，建议署名为 `EvoLabs LinkerBot DexGauge`。

> **状态说明**：当前活跃统一主赛道套件为 `l20-bimanual-v1.1-hidden@2026-12`，原生覆盖 **L20 双手**（主合同 `ar508_l20_bimanual.v1`，46 DoF）与 **O6 双手**（紧凑合同 `ar508_o6_bimanual.v1`，26 DoF）两类双手本体合同（`vtla-policy-check` 同样兼容历史单手合同）。赛道开放状态以 [LinkerBot DexGauge（bench.luban.tech）](https://bench.luban.tech) 实时页面为准；若暂不打榜、仅需本地闭环仿真评测，可直接使用下述 GHCR 公开镜像 `ghcr.io/luban-arena/vtla-sim:v1.4.0`。完整规则见 [spec.zh-CN.md](spec.zh-CN.md)；若接入外部 VLM / LLM / Agent HTTP API 打榜，请同时阅读 [agent-api-guide.zh-CN.md](agent-api-guide.zh-CN.md)。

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

# L20 双手赛道（ar508_l20_bimanual.v1，旗舰 46 DoF）
docker build -f reference/Dockerfile \
  --build-arg VTLA_EMBODIMENT=ar508_l20_bimanual.v1 \
  -t vtla-reference-policy:l20-bimanual .
vtla-policy-check vtla-reference-policy:l20-bimanual \
  --contract ar508_l20_bimanual.v1 \
  --steps 50 \
  --gpus none

# O6 双手赛道（ar508_o6_bimanual.v1，紧凑 26 DoF）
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

- **打包与网络模式**：所有提交**默认运行于严格全断网（`offline`）沙箱**，本地权重模型请在 `docker build` 阶段将代码、依赖与权重全部打入镜像（运行时不可动态 `pip`/Hugging Face 下载）。若需接入外部 VLM / LLM / Agent HTTP(S) API，必须在 Dockerfile 中**显式声明 `LABEL org.evolabs.vtla.network="internet"`** 开启 `Online / API` 受控公网出网模式（单步超时 `120 s`，详见 [`docs/agent-api-guide.zh-CN.md`](agent-api-guide.zh-CN.md) 与 [`starter/agent_api/`](../starter/agent_api/)）。
- **监听与入口**：必须声明非 root 数字或命名 `USER`，并提供 `ENTRYPOINT` 或 `CMD`；服务监听 `0.0.0.0:${VTLA_PORT}`（缺省 `8000`），每条连接先发一帧固定字节的 MessagePack `metadata`，再循环收观测回动作。
- **只读根文件系统**：沙箱以 `readOnlyRootFilesystem: true`、UID `65532:65532`、`drop ALL capabilities` 运行，仅 `/tmp`（上限 8 GiB）可写；请将 `HOME`、`XDG_CACHE_HOME` 等指向 `/tmp`。
- **GPU 声明**：需要单卡推理的策略请将标签设为 `org.evolabs.vtla.gpu-count=1`（缺省未写时按 `1` 处理，平台当前上限为 `1`），并按 `VTLA_DEVICE` 选择设备；`gpu-count=0` 的镜像在托管沙箱中会被注入 `NVIDIA_VISIBLE_DEVICES=void`，看不到宿主 GPU。
- **官方预构建 CUDA 12.8 公共基础镜像与基线模板**：平台提供预装 PyTorch 2.7 + CUDA 12.8（原生兼容评测节点 RTX PRO 5000 Blackwell）+ LeRobot + `websockets` + `msgpack` 的公共底座 `registry.sim.luban.tech/public/vtla-policy-base:cu128`。可直接基于仓库根目录下的 [`starter/Dockerfile`](../starter/Dockerfile) 在数秒内完成增量打包，或参考 [`baselines/`](../baselines/README.md) 中的 `ACT`、`Diffusion Policy`、`SmolVLA`、`RUA`（[`baselines/rua/`](../baselines/rua/README.md)）及模块化 `RUA + RL`（O6 / L20，[`baselines/rua_rl/`](../baselines/rua_rl/README.md)）完整训练及推理容器实现。
- **宿主驱动兼容（待公布矩阵 D1）**：请勿仅根据本机 GPU 可运行推断线上节点兼容；正式开放时以提交页公布的评测节点 GPU 型号与最低 NVIDIA 驱动版本矩阵为准。

## 4. 自检自有本地镜像

将 `<本地镜像>` 替换为本机已构建的镜像标签或 ID。

CPU 镜像自检：

```bash
vtla-policy-check <本地镜像> \
  --contract ar508_l20_bimanual.v1 \
  --steps 50 \
  --gpus none
```

单卡 GPU 镜像自检（选择本机 GPU 0；O6 双手请将 `--contract` 替换为 `ar508_o6_bimanual.v1`）：

```bash
vtla-policy-check <本地镜像> \
  --contract ar508_l20_bimanual.v1 \
  --steps 50 \
  --gpus '"device=0"'
```

checker 依次校验镜像架构（`linux/amd64`）、解压体积上限（30 GB）、OCI 标签、非 root `USER` 与启动入口，随后在无外网网关的 Docker `--internal` 网络中启动容器（若声明了 `org.evolabs.vtla.network="internet"` 则启用联网沙箱与 120 s 单步预算），验证两次独立连接的 `metadata` 原始字节完全一致，并发送 50 步公开合同形状观测核对动作维度、有限值与推理时延（启动上限 600 s、离线单步硬上限 30 s）。

## 5. 本地闭环仿真评测（无需登录与打榜提交）

如果希望在自己的 GPU 上直接运行完整的 **S1–S7 物理与触觉闭环仿真评测**（支持 **L20 46-DoF** 与 **O6 26-DoF**，内置 `seven-scene-0.3.2` 官方判分器），无需登录站点或推送 Harbor 镜像，直接拉取 GHCR 公开仿真镜像 `ghcr.io/luban-arena/vtla-sim:v1.4.0`（`:latest`）：

```bash
# 1. 拉取公开仿真评测镜像（免登录）
docker pull ghcr.io/luban-arena/vtla-sim:v1.4.0

# 2. 本地启动任意实现 evolabs.vtla.policy.v1 协议的策略服务（监听 ws://127.0.0.1:8000），
#    随后使用公开开发种子（20261..20265）执行全量 7 场景闭环评测：
docker run --rm --gpus all --network host \
  -v "$PWD/vtla_eval_out:/out" \
  ghcr.io/luban-arena/vtla-sim:v1.4.0 \
  -m vtla_s1_s7_eval.local_eval \
  --policy-url ws://127.0.0.1:8000 \
  --embodiment ar508_l20_bimanual.v1 \
  --tasks all --episodes 5 --out /out
```

常用参数说明：
- `--embodiment ar508_o6_bimanual.v1`：切换为 LinkerHand O6（26-DoF）双臂仿真与判分；
- `--track s0 --control-hz 200 --tasks s1`：启用 Dex System 0 高频去视觉赛道（100 / 200 Hz 本体+触觉反射评测，详见 [dex-system0-track.zh-CN.md](dex-system0-track.zh-CN.md)）；
- `--tasks s1,s6,s7 --episodes 2`：按需快速抽测单个或部分场景；
- `--request-timeout-s 120`：评测外部远程 Agent / VLM API 时放宽单步推理超时；
- `--record-rgb`：额外保存三视角 RGB 图像帧，输出报告与汇总 `summary.json` 位于 `./vtla_eval_out/`；
- **防泄露边界**：本地镜像使用公开开发集种子（默认 `--seed-base 20261`，标记为 `local_dev_eval`），仅用于本地开发与消融对比；正式隐藏测试集种子仍严格隔离在 `bench.luban.tech` 评测后端。

## 6. 镜像推送与打榜提交流程

当 [LinkerBot DexGauge（bench.luban.tech）](https://bench.luban.tech) 开放对应活跃套件（例如统一多灵巧手主赛道 `l20-bimanual-v1.1-hidden@2026-12`）接收提交时，按以下步骤推送并提交：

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
   - `suite_version`：当前活跃套件（例如 `l20-bimanual-v1.1-hidden@2026-12`，统一支持 L20 与 O6 双手提交）。
5. **配额与结果查询**：
   - 每账号每 **UTC 自然日最多 3 次**有效提交（超限返回 `submission_quota_exceeded` 及下次重置 UTC 时间）。
   - 预检拒绝（`rejected_precheck`）与沙箱策略故障拒绝（`rejected_sandbox`）计入当日配额；平台自身故障自动重试最多 3 次，若耗尽转为 `failed: platform_retry_exhausted` 则**自动退回当日配额**；同一提交四元组（`submission_identity`）幂等重复提交直接返回已有结果且不重复扣次。

## 7. 提交前核对清单

- [ ] 镜像架构为 `linux/amd64`，含 `org.evolabs.vtla.protocol=1`、`org.evolabs.vtla.embodiment`（`ar508_l20_bimanual.v1` 或 `ar508_o6_bimanual.v1`）、`org.evolabs.vtla.gpu-count`（`0` 或 `1`），默认全断网 `offline`（联网 `Online / API` 需显式声明 `org.evolabs.vtla.network="internet"`），可选声明 `org.evolabs.vtla.adaptation`（`"zero-shot"` / `"finetuned"` / `"rl"`），并声明非 root `USER` 与有效入口。
- [ ] 运行时只写 `/tmp`；离线模型权重与分词器/处理器已全部打入镜像（联网 `Online / API` 适配器见 [agent-api-guide.zh-CN.md](agent-api-guide.zh-CN.md)）。
- [ ] WebSocket 首帧 `metadata` 字段完整、跨连接字节完全恒定，且不含任何密钥或宿主敏感路径。
- [ ] 新连接或 `vtla.episode_id` 变化时清空跨集隐状态，动作满足 30 Hz `absolute_joint_position_rad` 合同维度与有限值要求。
- [ ] 本机 `vtla-policy-check` 50 步自检返回 `ok: true`。
- [ ] 推送至本人 `c-<hash>` Harbor 项目后，使用 registry 返回的 `sha256:...` manifest/index digest 提交。
