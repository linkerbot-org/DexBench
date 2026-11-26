# 触觉扰动响应的金标向量

扰动**参数生成**在评测层（vtlabenchmark 的 `perturb`），扰动落到传感器字节上的**效果实现**
在仿真侧（`dexgen/rollout/tactile_response.py`）。在线录制一帧一帧地施加，评测侧离线对整集
批量施加，两条路径必须**逐位一致**——否则"策略看到的"和"重放算出来的"不是同一份数据。

两仓不互相 import 源码，所以这个一致性由这份金标向量守：两边各自断言自己的实现重现它。

`conditions.json` 里是八条条件的完整实例块（`python -m vtla_bench.benchmark perturb` 的产物，
`split_secret` 为测试专用值），以及输入的重放参数；`vectors.npz` 只存输出
（`<factor>_<level>/out` counts、`/arrival` 到达 tick、`/valid` 传输有效位）。

输入不入库，由 `numpy.random.default_rng(input_seed)` 逐帧重放 `[0,256)` 的 uint8，
形状 `taxel_shape`，每个因子从同一颗种子重新开始。

覆盖：noise / bias / failure(L1,L2) / delay / dropout / gain / deadband。

输入是已量化读数，已经带名义噪声（σ=1）和名义死区，所以只叠加相对名义链的增量（`sensed_increment`）：
噪声补足到目标 σ，死区只在抬高时重新门控，没有力的 cell 不会被偏置或噪声凭空点亮；clean 档是恒等。

## 重新生成

只有在**有意变更响应链口径**时才重新生成，并且必须同时更新两仓的这份数据；
只是重构实现不该动它。
