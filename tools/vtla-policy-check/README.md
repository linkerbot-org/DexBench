# vtla-policy-check（LinkerBot DexGauge 本地自检工具）

独立、可 `pip` 安装、无仿真器依赖的 LinkerBot DexGauge（`evolabs.vtla.policy.v1`）本地静态预检与沙箱协议自检工具。

```bash
python -m pip install ./tools/vtla-policy-check

# 主赛道双手 L20（46 维状态/动作，双手触觉 [5,12,6]）
vtla-policy-check <本地镜像> --contract ar508_l20_bimanual.v1 --steps 50 --gpus '"device=0"'

# 紧凑型双手 O6（26 维状态/动作，双手触觉 [5,10,4]）
vtla-policy-check <本地镜像> --contract ar508_o6_bimanual.v1 --steps 50 --gpus '"device=0"'

# 单手合同（ar508_l20_right.v1 23 维 / ar508_o6_right.v1 13 维）或纯 CPU / Online API 镜像
vtla-policy-check <本地镜像> --contract ar508_o6_right.v1 --steps 50 --gpus none
```

工具只检查本地镜像，**不 pull、不 push**。它依次执行：

1. `linux/amd64`、30 GB 大小上限、协议/本体/网络/训练范式（`org.evolabs.vtla.adaptation`：`zero-shot` / `finetuned` / `rl`）标签、非 root `USER`、启动入口和 GPU 标签静态检查。
2. 创建唯一的 Docker 隔离网络（`offline` 模式启用 `--internal` 断网，`internet` 模式对应 `Online / API` 受控出网），不向宿主机发布端口；容器启用只读根文件系统、仅 `/tmp` tmpfs 可写、`--cap-drop ALL` 与非特权 UID `65532:65532`（显式 `--gpus none` 时自动注入 `VTLA_DEVICE=cpu`）。
3. 首次连接读取并钉住 `metadata` 原始字节 SHA-256；第二次连接模拟新 episode，拒绝任何 `metadata` 变化。
4. 按镜像声明发送确定性的公开合同形状观测，按 `action_horizon` 回放控制步，检查动作形状、数值类型、有限值、`info` 体积和推理超时，输出延迟分布（`p50` / `p95` / `max`）。

默认资源与超时预算集中在 `vtla_policy_check.limits`（详见 [`../../docs/spec.zh-CN.md`](../../docs/spec.zh-CN.md)）：镜像体积上限 `30 GB`、`/tmp` `8 GiB`、启动至首帧 `metadata` 可读 `600 s`、离线单步推理 `30 s`、联网 `Online / API` 模式单步推理 `120 s`。

本地断网自检使用独立 `--internal` bridge（无外部网关），宿主 checker 直接连接容器沙箱 IP；托管评测平台则使用策略容器与隔离 relay 共享网络命名空间（本地原型见 [`sandbox/`](sandbox/README.md)）。

## CPU 参考镜像

参考策略不加载模型权重：有 `observation.state` 时保持当前状态，否则返回零动作。`metadata` 恒定，支持全部随包本体合同（`ar508_l20_bimanual.v1`、`ar508_o6_bimanual.v1`、`ar508_l20_right.v1`、`ar508_o6_right.v1` 等）。

```bash
cd tools/vtla-policy-check
docker build -f reference/Dockerfile \
  --build-arg VTLA_EMBODIMENT=ar508_l20_bimanual.v1 \
  -t vtla-reference-policy:l20-bimanual .
docker build -f reference/Dockerfile \
  --build-arg VTLA_EMBODIMENT=ar508_o6_bimanual.v1 \
  -t vtla-reference-policy:o6-bimanual .
vtla-policy-check vtla-reference-policy:l20-bimanual --contract ar508_l20_bimanual.v1 --gpus none
vtla-policy-check vtla-reference-policy:o6-bimanual --contract ar508_o6_bimanual.v1 --gpus none
```

## 许可与第三方归属

EvoLabs 自有 checker、sandbox 与 reference 代码按 [Apache-2.0](LICENSE) 提供（`Copyright 2026 EvoLabs`）。OpenPI、`msgpack-numpy`、LeRobot、SmolVLM2 processor 的归属及必须保留的 BSD-3-Clause 声明见 [NOTICE](NOTICE)。公开规格与参赛指南文档（[`../../docs/`](../../docs/LICENSE.md)）按 CC-BY-4.0 提供。
