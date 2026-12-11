# 接口与工程契约规范（SPEC）

## 1. 数据对象与规则契约

### 1.1 候选测量对象 (`WedgeCandidate`)

- 标识字段：`candidate_id`、`chamber_id`、`wall_id`、`slot_index`、`wedge_id`、`wedge_family`
- 声学指标：`band_hz`、`impedance_rayl`、`absorption_alpha`、`cutoff_hz_measured`、`cavity_damping`、`standing_wave_ratio`
- 训练与排序字段：`target_relevance`、`sample_weight`、`raw_logit`、`event_ts`
- 隔离掩码标记：`is_maintenance_wall`、`is_empty_slot`、`is_padding`

### 1.2 版本化声学规则 (`AcousticRuleVersion`)

持久化于 SQLite WAL 表 `acoustic_rules`，关键参数包括：

- `rule_version`：规则版本主键（默认初始版本 `v1`）
- `cutoff_hz`：目标截止频率阈值（Hz）
- `target_impedance_rayl`：目标声阻抗率（Rayl）
- `baseline_offset_rayl`：高基线声阻抗偏移参考量
- `learning_rate`、`grad_clip_norm`、`decay_factor`：排序梯度更新超参
- `leak_z_threshold`、`weight_temperature`、`scale_floor`：异常检测与稳定归一参数

## 2. 数值不变量与一致性要求

| 校验项 | 约束标准 |
| --- | --- |
| 五态重排等价（逐条/微批/合批/乱序/分片） | 归约摘要完全一致，权重与指标最大绝对误差 `<= 1e-12` |
| 填充/检修/空槽掩码隔离 | 混入任意数量非活跃项后，均值、方差、梯度与有效权重和误差 `<= 1e-12` |
| 高基线偏移方差保真 | 输入偏移量 `1e9` 级时方差无有效位塌缩，误差 `<= 1e-12` |
| 极端排序分归一 | 分值范围 `[-1e6, +1e6]` 内全部权重有限、非活跃项权重为 `0.0`、活跃项和为 `1.0` |
| 因果水位围栏 | `event_ts > watermark_ts + max_future_skew_s` 的记录全部阻断 |
| 重复候选去重 | 同批内相同 `candidate_id` 仅计一次，幸存记录按（规范排序键, 内容指纹）确定性选取，与到达顺序无关 |
| 乱序并发收敛 | 同一组候选批按任意到达顺序提交后，最终权重、归约摘要与隔离墙完全一致（按 `batch_key` 规范序重放） |
| 幂等重放 | 相同 `batch_key` + 相同内容指纹的重传逐字返回首次发布的回执，不重复计入状态 |
| 批内容拒收 | 相同 `batch_key` + 不同内容指纹返回 HTTP `409`（`batch_content_mismatch`） |
| 迟到频带撤回 | 合并后撤回指定子集，归约摘要与未合入该子集的基准状态一致 |
| 撤回等价与重启复现 | 撤回后权重、排位与隔离墙与从未接收该批时一致；重启后由 WAL 提交日志重放可复现同一状态 |
| 换版与回滚隔离 | 乐观锁冲突返回 `409`，成功切换后清空待提交微批缓冲与旧版桶状态；换版/回滚推进提交日志纪元（`state_epoch`），旧纪元提交不再参与重放 |
| 出榜决策回执 | 每份回执携带 `publication`（`mode`: `final`/`provisional` 与 `basis` 决策依据），核对时延与内存估计须落在 `PublicationPolicy` 预算内，超出则临时出榜并延期核对 |
| 流式内存上限 | 批处理峰值内存随单批规模线性可控，不保留无界历史明细 |

## 3. SQLite WAL 表结构

- `acoustic_rules`：存储规则版本参数及唯一 `is_active = 1` 标记。
- `band_commits`：以 `batch_key` 为主键实现幂等提交去重，记录 `status`（`COMMITTED` / `RETRACTED`）、活跃/掩码/撤回计数、水位、归约摘要与 `state_epoch` 纪元围栏；`payload_json` 持久化规范化候选、内容指纹与首次发布回执，供确定性重放与重启恢复。
- `wedge_checkpoints`：记录版本、步数、权重向量、归约摘要与隔离壁面清单。
- `store_meta`：存储 `state_epoch` 计数器；每次规则激活或回滚原子递增。

所有写事务均采用 `BEGIN IMMEDIATE`，避免并发读写锁升级冲突。

## 4. CLI 与 HTTP 契约

- CLI 子命令：`demo`、`bench`、`fault-replay`、`serve`。
- HTTP 前缀：`/api/v1/acoustic/`，外加 `/healthz` 与 `/routes`；未注册路径返回 HTTP `404` JSON 错误；乐观锁版本冲突返回 HTTP `409`；同批号不同内容重传返回 HTTP `409`（`batch_content_mismatch`）。
- `POST /api/v1/acoustic/retract`：撤回已提交批并同步重建规范状态，响应携带 `publication` 决策依据；未知 `batch_key` 返回 HTTP `404`。

## 5. 二期演进兼容约定

二期引入动态微批打包、双版本影子回滚与增量对账快照时，应保持以下兼容边界：

- `AcousticRuleVersion` 新增字段必须提供向后兼容默认值；
- `band_commits.batch_key` 幂等主键语义与 `BEGIN IMMEDIATE` 事务隔离级别保持不变；
- 新增统计扩展字段不改变 `GET /healthz`、`GET /routes` 与 `/api/v1/acoustic/*` 现有响应字段名与类型。
