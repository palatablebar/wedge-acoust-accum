> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 工业消声室吸声尖劈阻抗选配批处理梯度累积与重排等价 (`wedge_acoust_accum`)

面向工业消声室声学选配与排序检索场景的纯 Python 3.11 标准库后端工程。系统接收消声室各壁面与频带的驻波测量及吸声尖劈候选批，在逐条、微批、合批、乱序、分片归约以及检修/空槽填充掩码混入场景下保持数值重排等价，并通过 SQLite WAL 持久化声学规则版本、幂等提交记录与检查点。

## 本地运行与验证（Pure Python 3.11）

项目零第三方依赖，可直接在 Python 3.11 环境中运行测试与命令行工具：

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本地安装 pytest，也可直接执行
pytest -q

# 运行合成消声室选配端到端演示与五态等价自检
PYTHONPATH=src python3 -m wedge_acoust_accum.cli demo --items 64 --seed 9925

# 运行流式吞吐、P95 延迟与 tracemalloc 内存基准
PYTHONPATH=src python3 -m wedge_acoust_accum.cli bench --items 600 --batches 12

# 运行故障回放验证（五态等价、迟到频带撤回、换版隔离与极端分值归一）
PYTHONPATH=src python3 -m wedge_acoust_accum.cli fault-replay --items 96 --seed 9925

# 启动纯标准库 HTTP 服务
PYTHONPATH=src python3 -m wedge_acoust_accum.cli serve --host 127.0.0.1 --port 8000
```

## 系统架构与独立业务模块

核心源码位于 `src/wedge_acoust_accum/`，由 7 个遵循严格有向无环依赖（DAG）的独立子包与顶层编排器组成，每个子包仅通过 `dto.py`、`facade.py` 与 `__init__.py` 对外暴露契约：

- `chamber_band_intake`：消声室频带驻波与尖劈候选批接入，执行单调因果时间戳水位围栏、检修壁面/空槽/填充掩码隔离与确定性规范排序。
- `impedance_mask_norm`：高基线声阻抗率与吸声系数的高精度中心化缩放，内置零方差频带与全掩码空频带桶保护。
- `wedge_rank_reducer`：基于 24 位高精度十进制定点上下文的多壁面分片归约器，实现逐条/微批/合批/乱序/分片五态等价及迟到频带精确撤回。
- `cutoff_score_accum`：截止频率适配排序权重的微批梯度累积器，支持 L2 范数限幅、指数学习率衰减与规则版本切换时的陈旧梯度清空隔离。
- `echo_leak_guard`：低频驻波泄漏与混响异常漂移监测，采用最大值平移指数归一消除极端排序分上下溢，并对离群壁面执行隔离。
- `acoustic_ver_wal`：基于 SQLite WAL 模式的规则与检查点存储（`acoustic_rules`、`band_commits`、`wedge_checkpoints`），通过 `BEGIN IMMEDIATE` 事务实现乐观锁、幂等重放、撤回与原子回滚。
- `wedge_replay_bench`：五态等价对拍验证器、故障回放引擎与 `tracemalloc` 线性内存/吞吐基准工具。
- 顶层协调与接口：`coordinator.py` 串联上述子包并将当前生效规则版本透传至归一化、归约、梯度累积与回声监测环节；`cli.py` 与 `http_api.py` 提供统一运维入口。

## HTTP API 端点与二期演进预留

服务监听端口 `8000`，默认提供以下 JSON 接口：

| 方法 | 路径 | 功能说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务存活检查与当前生效规则版本 |
| `GET` | `/routes` | 返回完整路由元数据清单 |
| `POST` | `/api/v1/acoustic/wedges` | 提交消声室尖劈候选批并执行幂等对齐与排序 |
| `GET` | `/api/v1/acoustic/state` | 查询当前规则版本、排序权重、水位线与检查点摘要 |
| `GET` | `/api/v1/acoustic/audit` | 查询提交记录、隔离壁面与换版清空审计事件 |
| `POST` | `/api/v1/acoustic/rollback` | 注册/切换或基于乐观锁原子回滚声学规则版本 |
| `POST` | `/api/v1/acoustic/retract` | 撤回已提交批并同步重建规范状态（未知批号返回 `404`） |

## 提交一致性与出榜决策

- **乱序并发收敛**：SQLite 提交日志是唯一事实源；派生状态（归约桶、排序权重、隔离墙）恒等于当前规则纪元内未撤回提交按 `batch_key` 规范序的确定性重放。同一组候选批无论按何种顺序、并发或重复上报，最终校准结果完全一致。
- **幂等与拒收**：相同 `batch_key` + 相同内容指纹的重传逐字返回首次发布的回执；相同 `batch_key` + 不同内容返回 HTTP `409`；同批内重复 `candidate_id` 仅计一次。
- **撤回等价**：`retract` 持久化撤回标记后同步重建，排位与隔离墙与从未接收该批时一致，重启后可复现。
- **预算内出榜**：每份回执携带 `publication.mode`（`final`/`provisional`）与 `publication.basis` 决策依据。乱序到达触发核对时，系统按实测校准估计重建时延与峰值内存，落在 `PublicationPolicy` 预算（内存预算与压测 `linear_memory_ok` 的 32768 KB 上限一致）内则内联核对出 `final`，否则先出 `provisional` 并延期核对，避免撤回核对拖慢多消声室并发选配。

架构文档（`docs/DESIGN.md` 与 `docs/SPEC.md`）已预留二期扩展切点：混合长度动态微批打包对齐、双版本影子灰度与回滚隔离、以及按壁面置信度自适应降权与增量对账快照。

## 容器化部署（可选）

如需以容器方式启动 HTTP 服务（宿主机端口 `18474` 映射至容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18474/healthz
```
