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
- `calibration_release`：琴房评测入口的带标注请求温度校准与换版评估流水线——fit/accept 严格切分防泄漏、分时期 NLL 网格拟合 + bootstrap 波动评估、全分区交叉验证决定时期共用温度、新旧版逐条回放对比、合法请求误拒率闸门、乐观锁发布/陈旧锁演练/失败回滚、离线回放与线上 HTTP 打分一致性比对，产出中文换版评估单（Markdown + JSON）。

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

## 温度校准换版评估（calibrate-release）

`sample_data/calibration_annotated_requests.json` 是琴房评测入口的带标注请求语料（169 条：107 条 fit、62 条 accept，其中 54 条合法 + 8 条域外噪声；覆盖巴洛克/古典/浪漫/印象派/现代五个时期，冷门时期 fit 样本仅 8–12 条）。语料由 `scripts/build_calibration_dataset.py` 基于仓库真实 9 个琴房与固定种子确定性生成，标注来自真实打分 logits 的时期校准采样。

一键运行（拟合-分组-验收-闸门-发布-评估单）：

```bash
PYTHONPATH=src python3 -m piano_booth_rank.cli calibrate-release
# 或 bash scripts/run_version_switch_eval.sh（参数可透传，如 --n-boot 200 --cv-repeats 6）
```

流水线实现位于 `src/piano_booth_rank/calibration_release/`，保证：

1. **防泄漏**：每条请求带显式 `split`，加载器硬校验 fit/accept 的 `request_id` 交集为空；温度拟合与分组选择只读 fit，accept 仅用于定稿后验收。
2. **时期共用决策**：各时期独立做 T∈[0.10,6.00] 步长 0.02 的 NLL 网格拟合（与 `AcousticsRankerService.calibrate_temperature` 同口径）+ bootstrap 95% CI；样本数 <24 的冷门时期禁止单独成组；枚举全部 52 种时期分区，以重复 3 折交叉验证 NLL + 一倍标准误简约规则选定共用方案。
3. **打分口径一致**：离线验收逐条调用 `BoothOrchestrator.run_rank_pipeline`（即 `POST /api/piano/rank` 同一函数）；发布后另起真实 HTTP 服务回放全部验收请求比对 logit/概率/拒识，最大误差为 0；另有独立进程服务核验 `reports/live_server_check.json`。
4. **发布安全**：仅当合法请求 FRR 不升高才发布；先做错误 `expected_version` 的陈旧锁演练（`STALE_POLICY_VERSION` 且旧版保留），再经 SQLite 乐观锁发布 `temperature_by_period` 策略并广播失效 3 个下游缓存；切换后一致性校验失败会自动回滚旧版本。
5. **评估单**：`reports/换版评估单.md` 与 `reports/version_switch_eval.json` 逐条列出 62 条验收请求的新旧 T、排名、标注概率、NLL、拒识与 ΔNLL，并附拟合诊断、CV 候选、分时期指标、闸门与切换记录；`reports/calibrated_policy_v2.json` 为发布载荷。

当前种子下的决策结果：浪漫+印象派共用 T=1.74（浪漫独立拟合 1.76，纠正旧全局 T=1.15 的过自信；印象派仅 8 条样本、独立 CI 宽达 3.85），巴洛克+古典+现代共用 T=1.04（锚定古典 36 条样本的 1.04，吸收巴洛克 12 条/现代 9 条的波动）。验收集标注 NLL 1.2407→1.1833（浪漫派 1.706→1.558），FRR 0%→0%，8 条域外请求全部拒识，闸门放行并发布 v2。对应测试见 `tests/test_calibration_release.py`。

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
