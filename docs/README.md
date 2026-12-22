# LinkerBot DexGauge 文档目录

本目录汇总 **LinkerBot DexGauge** 的参赛规格、快速上手指南、高频 Dex System 0 赛道文档以及外部 Agent / VLM 策略接入说明（按 [CC-BY-4.0](LICENSE.md) 公开）：

| 文档 | 内容简介 |
|---|---|
| [`quickstart.zh-CN.md`](quickstart.zh-CN.md) | 环境准备、`vtla-policy-check` 本地安全自检、GHCR 公开镜像（`ghcr.io/luban-arena/vtla-sim:v1.4.0`）本地闭环评测及 Harbor 推送打榜全流程 |
| [`spec.zh-CN.md`](spec.zh-CN.md) | 容器安全沙箱要求、OCI 标签规范（含 `network` 与 `adaptation`）、`evolabs.vtla.policy.v1` 线协议、`L20` / `O6` 观测合同与 `seven-scene-0.3.2` 计分细则 |
| [`dex-system0-track.zh-CN.md`](dex-system0-track.zh-CN.md) | 100 / 200 Hz 去视觉 **Dex System 0** 高频触觉反射赛道规格、参考消融与 40 种子原生 200 Hz 评测分析 |
| [`agent-api-guide.zh-CN.md`](agent-api-guide.zh-CN.md) | 零 GPU 外部 VLM / LLM / Agent HTTP(S) API 联网打榜指南（`Online / API` 模式、安全出网边界与 `starter/agent_api/` 模板） |
| [`agentic-policy-guide.zh-CN.md`](agentic-policy-guide.zh-CN.md) | 分层 Agentic 策略（System 2 / System 1 / System 0）接入规范与工程实践 |
| [`LICENSE.md`](LICENSE.md) | 文档 CC-BY-4.0 许可与署名说明 |

## 相关入口
- 仓库总览：[English README](../README.md) · [简体中文 README](../README.zh-CN.md)
- 官方基线与 RUA / RUA+RL 参考实现：[`baselines/README.md`](../baselines/README.md)
- 公开并行 RL 训练环境：[`envs/README.md`](../envs/README.md)
- 策略容器启动模板：[`starter/README.md`](../starter/README.md)
- 在线盲测竞技场与实时榜单：https://bench.luban.tech
