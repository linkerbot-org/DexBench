# 录制契约样例 `evolabs.vtla_bench.episode.v0`

仿真侧（SimService）录制端产出的一整集，作为本仓读取与判分的兼容性凭据。
两仓**不互相 import 源码**，只在这份落盘格式上对接，所以各自守住一半：

- SimService：断言当前录制端逐字节重现这份样例。
- 本仓：`tests/benchmark/test_recording_contract_sample.py` 对它跑
  `validate_episode`（须零错误）与 `judge`（须出得了结果）。

注意 `rule_version` / `spec_sha256` / `suite_version` 在 meta 里是 `null`：规则包身份由
判分时绑定的规格给出，录制端不声明自己被哪一版规则判——这正是解耦后该有的样子。

样例随格式变更才更新，且必须与 SimService 的那份保持同一内容。
