# 系统架构设计（DESIGN）

## 1. 设计目标

本工程面向工业消声室声学尖劈阻抗选配排序训练与在线重排场景，解决批处理规模变化、分片乱序到达、高基线声阻抗偏移、填充槽位污染、低频驻波异常漂移以及规则换版回滚引发的数值漂移问题。

所有核心组件均仅依赖 Python 3.11 标准库，确保零外部构建依赖与可复现执行。

## 2. 分层有向无环依赖（DAG）

```text
Level 0: chamber_band_intake        acoustic_ver_wal
              |                       |    |    |
Level 1: impedance_mask_norm <--------+----+    |
              |                                 |
Level 2: wedge_rank_reducer <-------------------+
              |                                 |
Level 3: cutoff_score_accum <-------------------+
              |                                 |
Level 4: echo_leak_guard <----------------------+
              |
Level 5: wedge_replay_bench
              |
Top:     coordinator -> http_api / cli -> __main__
```

模块间禁止循环引用，跨子包访问仅允许导入各子包公开门面（`__init__.py`、`dto.py`、`facade.py`）。

## 3. 核心数值与状态传播机制

1. **因果水位与掩码零贡献**：`chamber_band_intake` 为每个消声室维护单调递增水位线并限制缓存容量；超过水位线的未来样本进入隔离列表；检修壁面、空槽、填充项、非有限值及哨兵值标记为非活跃，在归一化、分片归约、梯度累积与权重归一中贡献严格为 0。同批内重复 `candidate_id` 仅保留按（规范排序键, 内容指纹）确定的唯一幸存记录，保证重试/并发重复上报只计一次且与到达顺序无关。
2. **高基线中心化与零方差保护**：`impedance_mask_norm` 在高精度十进制上下文中以首个活跃样本作为移位锚点计算频带均值与标准差，避免高基线偏移（如 `1e9 + delta`）导致的有效位抵消；遇到零方差频带或全掩码空桶时输出确定性 `0` 与保护标记。
3. **五态重排等价与迟到撤回**：`wedge_rank_reducer` 对每个 `(rule_version, band_hz, wedge_family)` 桶维护以全局最小锚点为基准的一阶与二阶移位矩，在 28 位内部精度下执行精确换锚合并与定点摘要输出。逐条、微批、合批、乱序与多壁面分片合并产生一致摘要，并支持对迟到撤回样本执行符号减法还原。
4. **微批梯度累积与版本隔离**：`cutoff_score_accum` 在微批阶段仅累计未归一的加权梯度和与有效权重和，在优化步执行统一归一化、L2 范数裁剪与指数学习率衰减；当 `acoustic_ver_wal` 发生规则版本切换或回滚时，`coordinator` 立即刷新归约桶并清空待提交梯度缓冲，防止旧版梯度泄漏。
5. **极端分值稳定归一与离群壁面隔离**：`echo_leak_guard` 基于壁面低频驻波比与吸声系数构建泄漏指数，利用中位数与绝对偏差检测漂移壁面并隔离，同时对活跃候选分数执行最大值平移指数归一，杜绝极端分值引起的溢出或下溢。
6. **提交日志为唯一事实源的确定性重放**：`coordinator` 将每批的规范化候选、内容指纹与首次发布回执持久化于 `band_commits.payload_json`。派生状态（归约桶、排序权重、隔离墙）始终等于当前纪元未撤回提交按 `batch_key` 规范序的重放结果：规范序尾部到达的批增量应用；乱序到达或批撤回触发从日志同步重建。规则激活/回滚原子推进 `state_epoch`，旧纪元提交永不参与重放，因此重启后状态可精确复现。
7. **预算内出榜决策**：每批回执携带 `publication`（`mode` 与 `basis`）。乱序到达使派生状态待核对时，`coordinator` 依据实测吞吐/载荷校准估计重建时延与峰值内存，并与 `PublicationPolicy` 预算（内存预算与压测 `linear_memory_ok` 的 32768 KB 上限一致）比较：预算内则内联核对后发布 `final`；超预算则基于最近一致状态发布 `provisional` 并延期核对（由后续读取、撤回或待核批数上限触发），决策依据完整写入回执。

## 4. 二期演进预留切点

为便于后续迭代扩展，当前设计保留以下三类非侵入式扩展接口：

1. **动态微批打包对齐（Dynamic Micro-Batch Packing）**：可在 `chamber_band_intake` 与 `cutoff_score_accum` 之间扩展按频带长度动态拼包的打包器，通过复用现有 `is_padding` 掩码与 `sample_weight` 精确分母机制保持梯度等价。
2. **双版本影子灰度与回滚隔离（Canary Shadow Dual-Version Isolation）**：`acoustic_ver_wal` 的 `acoustic_rules` 与 `wedge_checkpoints` 已按 `rule_version` 分区存储，二期可并行实例化影子 `CutoffScoreAccumulator` 对比线上与候选版本排序差异，异常时一键回滚。
3. **离群壁面自适应降权与增量对账快照（Adaptive Downweighting & Incremental Reconciliation）**：`echo_leak_guard` 已输出结构化 `WallLeakTelemetry`，后续可将二元隔离升级为连续置信度降权，并将 `band_commits` 与 `wedge_checkpoints` 对接增量对账快照归档。
