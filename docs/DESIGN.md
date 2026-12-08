# 音乐厅三角钢琴练琴房精排系统设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：面向演奏考生练琴房分配的纯标准库精排、品牌音色打散、调律半开窗重排与 SQLite WAL 版本控制引擎。
- 目标场景：音乐学院琴房调度员与演奏考生在考前及演出季提交曲目时期、踏板敏感度与声学偏好，系统完成数值稳健打分、异常请求拦截、品牌防连屏打散、整音闭房过滤与防篡改台账存证。

## 2. 系统模块划分与调用入口

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `pianist_ctx_prep` | 考生曲目时期、踏板敏感度、品牌与混响隔音解析 | `CLI rank` / `POST /api/piano/rank` | `src/piano_booth_rank/pianist_ctx_prep/service.py` | `tests/test_pianist_ctx_prep.py` |
| `voicing_welford_norm` | 触键阻力、音准偏差与混响 Welford 单趟标准化 | `POST /api/piano/rank` | `src/piano_booth_rank/voicing_welford_norm/service.py` | `tests/test_voicing_welford_norm.py` |
| `acoustics_ranker` | 平移 LogSumExp 温度缩放精排与自由能 OOD 拒识 | `POST /api/piano/rank` | `src/piano_booth_rank/acoustics_ranker/service.py` | `tests/test_acoustics_ranker.py` |
| `maker_tone_div_mixer` | 品牌音色系滑窗打散与最大余额配额守恒分配 | `POST /api/piano/diversify` | `src/piano_booth_rank/maker_tone_div_mixer/service.py` | `tests/test_maker_tone_div_mixer.py` |
| `tuner_window_rerank` | 调律半开维护窗过滤、定音衰减与批不变性重排 | `POST /api/piano/tuner-filter` | `src/piano_booth_rank/tuner_window_rerank/service.py` | `tests/test_tuner_window_rerank.py` |
| `conservatory_vault` | WAL 乐观锁策略版本发布/回滚与缓存失效广播 | `CLI policy` / `POST /api/policy/publish` | `src/piano_booth_rank/conservatory_vault/service.py` | `tests/test_conservatory_vault.py` |
| `booth_rank_ledger` | SHA-256 哈希链凭证台账与原子 JSON 导出 | `GET /api/ledger/chain` | `src/piano_booth_rank/booth_rank_ledger/service.py` | `tests/test_booth_rank_ledger.py` |
| `piano_eval_suite` | NDCG@k、MRR、品牌多样性与空集安全分桶评测 | `CLI eval` / `POST /api/eval/suite` | `src/piano_booth_rank/piano_eval_suite/service.py` | `tests/test_piano_eval_suite.py` |

## 3. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 音准与声学基线存在大常数偏移或全常数行 | 常规平方差均值公式出现负方差或零方差除零 | 采用 Welford 单趟中心化归约并将 `eps` 置于开方内，全常数特征直接输出 `0.0` 并标记维度 | `src/piano_booth_rank/voicing_welford_norm/service.py` | `tests/test_voicing_welford_norm.py::TestVoicingWelfordNorm::test_large_baseline_offset_prevents_negative_variance` |
| 极端打分出现 `±500` 量级 logits | 直接指数求和导致上溢 `Inf` 或全下溢 `0/0` | 以局部极值 `m = max(logits / T)` 平移后求和并在外层还原，保证精度与有限值 | `src/piano_booth_rank/acoustics_ranker/service.py` | `tests/test_acoustics_ranker.py::TestAcousticsRanker::test_extreme_500_logits_remain_finite_and_match_decimal` |
| 非钢琴领域噪声请求混入精排 | 未校准概率对异常请求给出高置信度误排 | 计算平移 Helmholtz 自由能并联合领域信号门槛触发显式拒识 | `src/piano_booth_rank/acoustics_ranker/service.py` | `tests/test_acoustics_ranker.py::TestAcousticsRanker::test_ood_noise_request_triggers_free_energy_rejection` |
| 品牌配额按比例取整产生舍入尾差 | 各品牌配额之和偏离可用琴房总数 | 采用最大余额法分配余数，严格校验配额总和守恒 | `src/piano_booth_rank/maker_tone_div_mixer/service.py` | `tests/test_maker_tone_div_mixer.py::TestMakerToneDivMixer::test_largest_remainder_conserves_total_booth_quota` |
| 调律整音闭房区间端点与预约起止贴邻 | 闭区间判定导致整点接续预约被误杀 | 维护窗与预约时段统一定义为半开区间 `[start, end)`，重叠判定 `a_start < b_end and b_start < a_end` | `src/piano_booth_rank/tuner_window_rerank/service.py` | `tests/test_tuner_window_rerank.py::TestTunerWindowRerank::test_half_open_maintenance_window_allows_exact_boundary` |
| 混长短拼批重排受到样本间统计串扰 | 批内填充或共享状态改变单条请求输出分值 | 推理期严格隔离请求级特征并带有效掩码计算，保障单条与拼批误差 `<1e-6` | `src/piano_booth_rank/tuner_window_rerank/service.py` | `tests/test_tuner_window_rerank.py::TestTunerWindowRerank::test_batch_invariance_matches_single_request` |
| 策略并发修改及下游缓存过期复用 | 陈旧版本覆盖当前版本或下游继续读取旧配置 | SQLite `BEGIN IMMEDIATE` 校验 `expected_version` 并在提交后同步广播失效 3 个下游缓存 | `src/piano_booth_rank/conservatory_vault/service.py` | `tests/test_conservatory_vault.py::TestConservatoryVault::test_publish_invalidates_all_three_downstream_caches` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：策略版本号严格单调递增，所有写事务在 `BEGIN IMMEDIATE` 锁下完成；每次发布或回滚后立即计算规范化 SHA-256 `config_hash` 并同步刷新下游缓存状态。
- **配额守恒与防篡改存证**：任意品牌配额分配满足 `sum(quotas) == total_booths`；台账每条记录将 `prev_hash`、`config_hash` 与载荷摘要联结成 SHA-256 链，导出采用临时文件写入、`fsync` 落盘与 `os.replace` 原子切换。

## 5. 当前范围与运行边界
- 本项目仅依赖 Python 3.11 标准库运行，面向本地离线验证与 HTTP JSON 服务交付。
- 已知非目标范围：不包含硬件钢琴传感器实时采集协议及前端图形界面。
