# piano_booth_rank 契约与数学规格

## 1. 数据结构契约

### 1.1 考生预约上下文 (`PianistContext`)
- `request_id: str`：唯一预约流水号，非空。
- `repertoire_period: str`：规范化曲目时期，枚举值 `{"baroque", "classical", "romantic", "impressionist", "contemporary"}`。
- `pedal_sensitivity: float`：踏板敏感度权重，约束区间 `[0.0, 1.0]`，支持 `"high"`/`"medium"`/`"low"` 映射。
- `preferred_maker: str`：首选品牌，枚举值 `{"steinway", "bosendorfer", "yamaha", "fazioli", "any"}`。
- `target_rt60_sec: float`：目标混响时间，单位秒，约束区间 `[0.35, 1.80]`（毫秒输入自动除以 `1000.0`）。
- `min_isolation_stc: float`：最低隔音等级（STC dB），约束区间 `[40.0, 75.0]`。
- `slot_start_min: int` / `slot_end_min: int`：预约半开时间窗 `[slot_start_min, slot_end_min)`，单位为自当日 00:00 起的分钟整数，要求 `0 <= slot_start_min < slot_end_min <= 1440`。
- `domain_coverage: float`：有效音乐会钢琴领域词元命中比例 `[0.0, 1.0]`。

### 1.2 琴房候选声学特征 (`BoothFeatureVector`)
- `booth_id: str`：琴房编号。
- `maker: str` / `tone_family: str`：钢琴品牌（`steinway`/`bosendorfer`/`yamaha`/`fazioli`）与对应音色系（`warm_orchestral`/`viennese_dark`/`bright_articulate`/`crystalline_dynamic`）。
- `key_downweight_g: float`：触键阻力下键克重（常见 `47.0..60.0 g`）。
- `pitch_center_mhz: float`：基频音准中心值（毫赫兹，如 `440000.0` 或偏置 `442000.0`），可带高基线常数偏移。
- `rt60_sec: float`：实测琴房混响时间（秒）。
- `isolation_stc: float`：琴房实测隔音 STC 分贝。
- `hours_since_tuning: float`：距上次调律整音结束的小时数（`>= 0.0`）。

## 2. 核心数学公式与数值容限

1. **Welford 单趟在线归约（标准化）**
   - 对每维特征序列 $x_1, \dots, x_n$：
     - $\mu_k = \mu_{k-1} + \frac{x_k - \mu_{k-1}}{k}$
     - $M_{2,k} = M_{2,k-1} + (x_k - \mu_{k-1})(x_k - \mu_k)$
     - $\sigma^2 = \max(0.0, \frac{M_{2,n}}{\text{denom}})$，其中样本方差 $\text{denom} = \max(1, n - 1)$，总体方差 $\text{denom} = n$。
   - 标准化输出：$z_i = 0.0$（当 $\sigma^2 \le 10^{-12}$ 时）；否则 $z_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \varepsilon}}$（$\varepsilon = 10^{-8}$）。
   - 相对 60 位 `Decimal` 参考值最大绝对误差 `< 1e-6`。

2. **局部极值平移 LogSumExp 与温度缩放 Softmax**
   - 给定原始打分 $s_i$ 与校准温度 $T > 0$，缩放后 $u_i = s_i / T$。
   - 局部极值 $m = \max_j u_j$，平移对数求和指数：
     $$\mathrm{LSE}(u) = m + \ln \sum_{j=1}^K \exp(u_j - m)$$
   - 校准概率：$p_i = \exp(u_i - \mathrm{LSE}(u))$。
   - 当 $s_i \in [-500, +500]$ 时要求无 `Inf`/`NaN` 且相对 60 位 `Decimal` 参考误差 `< 1e-6`。

3. **Helmholtz 自由能 OOD 拒识**
   - 能量函数：$E(s; T) = -T \cdot \mathrm{LSE}(s / T)$。
   - 拒识条件：`E > ood_free_energy_threshold` 或 `domain_coverage < min_domain_coverage` 或请求存在领域冲突原因码。

4. **最大余额法配额守恒**
   - 给定品牌目标比例 $r_b$（$\sum_b r_b = 1$）与可用琴房数 $N$：
     - 先取基数 $q_b = \lfloor N \cdot r_b \rfloor$，余数 $R = N - \sum_b q_b$。
     - 按小数部分 $N \cdot r_b - q_b$ 降序（同余数按品牌字典序稳定破平局）逐一增补 $1$ 直至 $\sum_b q_b = N$。

5. **半开调律整音窗与定音稳定衰减**
   - 维护窗 $[m_s, m_e)$ 与预约窗 $[r_s, r_e)$ 冲突当且仅当 $r_s < m_e \land m_s < r_e$。
   - 定音稳定衰减因子：$w_{\text{tune}}(h) = 0.35 + 0.65 \cdot \exp\left(-\frac{\ln 2 \cdot h}{H_{1/2}}\right)$，单条请求与混长短拼批推理结果误差严格 `< 1e-6`。

6. **离线评测安全分桶**
   - `NDCG@k = DCG@k / IDCG@k`，`MRR = 1 / rank_first_positive`。
   - 对空正例集（`EMPTY_RELEVANT_SET`）、空预测集（`EMPTY_PREDICTIONS`）及全负命中（`ALL_NEGATIVE_BUCKET`）显式分桶计数，分母跳过空正例查询以避免除零异常。

## 3. 退化原因码表
- `OOD_FREE_ENERGY_EXCEEDED`：自由能超过阈值，触发域外拒识。
- `OOD_LOW_DOMAIN_COVERAGE`：请求领域关键词与参数覆盖不足。
- `CONSTANT_FEATURE_ZERO_VAR`：特征样本方差为零，Z-Score 置零并记录诊断标记。
- `TUNER_MAINTENANCE_EXCLUDED`：琴房处于调律整音半开维护窗 `[start, end)` 内被剔除。
- `STALE_POLICY_VERSION`：提交的 `expected_version` 与当前库内版本不匹配。
- `LEDGER_CHAIN_TAMPERED`：哈希链前驱校验或内容摘要比对失败。
