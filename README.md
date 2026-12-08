> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# piano_booth_rank · 音乐厅三角钢琴练琴房精排与品牌音色打散引擎

`piano_booth_rank` 面向音乐学院与演出季排练场景，为演奏考生提供三角钢琴练琴房（施坦威、贝森朵夫、雅马哈、法齐奥里）多维声学特征标准化、温度校准精排、分布外请求拒识、品牌音色滑窗打散、调律整音维护窗过滤与防篡改排期台账记录能力。项目完全基于 Python 3.11 标准库实现，零第三方运行时依赖。

## 架构概览

项目在 `src/piano_booth_rank/` 下按职责拆分为 8 个独立领域子包与顶层编排层：

- `pianist_ctx_prep`：解析演奏考生曲目时期、踏板敏感度、钢琴品牌偏好、混响目标与隔音需求，完成全半角/单位归一与非法字段拦截。
- `voicing_welford_norm`：采用 Welford 单趟在线归约标准化触键阻力、音准偏差与混响时间，防范大常数基线抵消与全常数特征除零。
- `acoustics_ranker`：局部极值平移 LogSumExp 与温度缩放 Softmax 精排，联合 Helmholtz 自由能与领域信号阈值拦截分布外噪声请求，按 `config_hash` 绑定缓存。
- `maker_tone_div_mixer`：基于钢琴品牌与音色系执行滑窗防连屏重排，并采用最大余额法确保各品牌配额严格守恒等于可用琴房总数。
- `tuner_window_rerank`：基于严格半开维护窗 `[start, end)` 过滤调律整音闭房时段，应用定音稳定衰减加权，保障单条重排与混长短拼批推理结果严格一致。
- `conservatory_vault`：基于 SQLite WAL `BEGIN IMMEDIATE` 事务乐观锁管理品牌配额与调律窗口版本发布和回滚，更新 `config_hash` 并同步失效下游缓存。
- `booth_rank_ledger`：基于 SHA-256 哈希链维护不可篡改的排期凭证台账，绑定 `config_hash` 缓存，支持 `fsync + os.replace` 原子 JSON 导出。
- `piano_eval_suite`：离线评测 NDCG@k、MRR 与品牌音色多样性指标，安全处理空正例与全负样本分桶。

## 快速运行

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行演示与退化边界验证 CLI
PYTHONPATH=src python3 -m piano_booth_rank.cli demo
PYTHONPATH=src python3 -m piano_booth_rank.cli degraded
PYTHONPATH=src python3 -m piano_booth_rank.cli eval --cases sample_data/piano_eval_cases.json

# 启动 HTTP API 服务（默认监听 8000，容器映射 19616:8000）
PYTHONPATH=src python3 -m piano_booth_rank.server --host 0.0.0.0 --port 8000
```

## HTTP API 路由

- `GET /healthz`：健康检查与当前生效版本/配置指纹。
- `GET /routes`：路由清单查询。
- `POST /api/piano/rank`：考生请求解析、Welford 特征归一化、温度校准精排与自由能拒识。
- `POST /api/piano/diversify`：品牌音色滑窗打散与最大余额配额重排。
- `POST /api/piano/tuner-filter`：调律整音半开窗剔除、定音衰减加权与批不变性重排。
- `GET /api/policy/state`：查询当前策略版本、配置哈希与下游缓存同步状态。
- `POST /api/policy/publish`：乐观锁校验后发布新策略版本并广播下游缓存失效。
- `POST /api/policy/rollback`：乐观锁校验后回滚到指定历史策略版本并广播缓存失效。
- `POST /api/eval/suite`：执行离线 NDCG@k、MRR 与品牌多样性评测。
- `GET /api/ledger/chain`：获取哈希链排期台账与链条完整性核验结果。

## Docker 启动

```bash
docker compose up --build -d
curl -s http://127.0.0.1:19616/healthz
docker compose down --remove-orphans
```
