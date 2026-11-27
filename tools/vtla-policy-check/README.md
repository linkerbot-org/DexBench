# vtla-policy-check

独立、可 pip 安装、无 Isaac 依赖的 `evolabs.vtla.policy.v1` 本地自检工具。

```bash
python -m pip install ./tools/vtla-policy-check
vtla-policy-check <本地镜像> --contract ar508_o6_right.v1 --steps 50
# L20：23 维状态/动作，触觉 [5,12,6]
vtla-policy-check <本地镜像> --contract ar508_l20_right.v1 --steps 50
# 显式选择 GPU；CPU 镜像用 --gpus none
vtla-policy-check <本地镜像> --contract ar508_o6_right.v1 --gpus '"device=0"'
```

工具只检查本地镜像，**不 pull、不 push**。它依次执行：

1. `linux/amd64`、30 GB 大小上限、协议/本体标签、非 root `USER`、入口和 GPU 标签静态检查。
2. 创建唯一的 Docker `--internal` 网络，不发布端口；容器只读根文件系统、仅 `/tmp` tmpfs 可写、drop all capabilities、非特权 UID。
3. 首次连接读取并钉住 metadata 原始字节 SHA256；第二次连接模拟新 episode，拒绝任何 metadata 变化。
4. 按镜像声明发送确定性的公开合同形状观测，按 `action_horizon` 回放控制步，检查动作形状、有限值、`info` 和推理超时，输出 p50/p95/max。

【假设值】集中在 `vtla_policy_check.limits`：镜像 30 GB、`/tmp` 8 GiB、启动 600 s、单次推理 30 s。数值与协议草案 §2/§5.5 及 `policy_relay` 默认值一致，正式冻结前仍需平台算力实测确认。评测作业的外层 `evaluation_job.py` 另外预留 30 s：若请求未显式配置 relay 启动预算，实际值是“作业启动预算 − 30 s”，可能小于本地工具的 600 s；本地工具没有这层 relay 进程启动/监听预算，所以直接采用协议草案的容器启动到 metadata 可读预算。

本地断网使用独立 internal bridge（无外部网关），宿主 checker 直接连容器 IP；平台正式沙箱则使用 relay 与容器共享网络命名空间。两者都不给容器外网，但本地工具不声称复刻平台全部资源隔离。

## CPU 参考镜像

参考策略不加载模型：有 `observation.state` 时保持当前状态，否则返回零动作。metadata 固定，支持全部随包合同。

```bash
cd tools/vtla-policy-check
docker build -f reference/Dockerfile -t vtla-reference-policy:o6-r2 .
docker build -f reference/Dockerfile \
  --build-arg VTLA_EMBODIMENT=ar508_l20_right.v1 \
  -t vtla-reference-policy:l20-r2 .
vtla-policy-check vtla-reference-policy:o6-r2 --contract ar508_o6_right.v1 --gpus none
vtla-policy-check vtla-reference-policy:l20-r2 --contract ar508_l20_right.v1 --gpus none
```

## 许可与第三方归属

EvoLabs 自有 checker、sandbox、reference、两个 base 的服务脚本和 launcher、示例随机权重按 [Apache-2.0](LICENSE) 提供，自有版权行为 `Copyright 2026 EvoLabs`。OpenPI、msgpack-numpy、LeRobot、SmolVLM2 processor 的归属及必须保留的 BSD-3-Clause 声明见 [NOTICE](NOTICE)。`docs/vtla-benchmark/public/` 文档按 CC-BY-4.0 提供。

## 协议实现来源

`protocol.py`、`contracts.py` 和合同 JSON 来自同仓 `training/src/sim_training/` 的当前 v1 实现；传输与 openPI NumPy MessagePack 编解码保持同样线格式。这样 pip 包不需要安装完整训练栈，training 也暂时不需要依赖一个尚未进入正式索引的新包。

当前两份纯协议实现由 `tests/test_training_parity.py` 做差分锁定：公开函数名单和签名、原因码全集、每个公开函数的正例、每个原因码的反例，以及输出数组和 `ProtocolFault.as_dict()` 均逐项比对；任一侧新增公开函数或原因码而未补差分用例都会直接失败。新包进入正式索引后，应收敛为单一真源：以 `vtla_policy_check` 为实现，training 的 `policy_protocol.py` 改为保留原公开 API 的导入薄壳。独立 wheel 不依赖 training 包。
