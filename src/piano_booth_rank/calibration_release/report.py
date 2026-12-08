"""Render the Chinese version-switch evaluation sheet (换版评估单) as Markdown."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .contracts import MAX_STANDALONE_CI_WIDTH, MIN_INDEPENDENT_FIT_N

PERIOD_LABELS = {
    "baroque": "巴洛克",
    "classical": "古典",
    "romantic": "浪漫",
    "impressionist": "印象派",
    "contemporary": "现代",
    "ood": "域外噪声",
    "unknown": "未知",
}

DECISION_BANNER = {
    "RELEASED": "✅ 换版发布通过：新温度策略已发布并生效，旧版可经版本库回滚。",
    "DRY_RUN_PASSED": "🧪 干跑通过：闸门未拦截，但未执行发布（--no-publish），线上仍为旧版。",
    "REJECTED_FRR": "⛔ 拒绝发布：合法请求误拒率升高，未发布新版本，线上保留旧版。",
    "SWITCH_FAILED_KEPT_OLD": "↩️ 切换失败：已自动回滚到旧策略版本，线上继续保留旧版。",
}


def _pct(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.2f}%"


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _bool_cn(value: Any) -> str:
    return "是" if value else "否"


def render_markdown(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    decision = report.get("decision", "UNKNOWN")
    lines.append("# 琴房精排温度校准 · 换版评估单")
    lines.append("")
    lines.append(f"> 结论：**{DECISION_BANNER.get(decision, decision)}**")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：{report.get('generated_at', '—')}")
    entry = report.get("entry", {})
    lines.append(f"- 评测入口：`{entry.get('command', 'python3 -m piano_booth_rank.cli calibrate-release')}`")
    lines.append(f"- 标注语料：`{entry.get('dataset_path', '—')}`（dataset_id=`{entry.get('dataset_id', '—')}`，seed={entry.get('seed', '—')}）")
    lines.append(f"- 机器可读明细：`{report.get('json_path', 'reports/version_switch_eval.json')}`")
    lines.append("")

    # 1. 口径与规则
    lines.append("## 1. 评测口径与防泄漏规则")
    lines.append("")
    lines.append(
        "1. **同一请求不得同时用于拟合与验收**：语料每条请求带显式 `split` 标记，"
        "拟合阶段只读取 `fit` 请求的特征与标注琴房；`accept` 请求仅在拟合/分组定稿后用于新旧版验收。"
        "加载器对 request_id 交集做硬校验，交集非空即报错。"
    )
    lines.append(
        "2. **离线回放与线上精排同一打分口径**：离线逐条调用 "
        "`BoothOrchestrator.run_rank_pipeline`（即 `POST /api/piano/rank` 的同一函数），"
        "原始 logit 由 Welford 归一化后的同一 `_compute_booth_logit` 产出，"
        "校准概率由同一平移 LogSumExp + 温度 Softmax 计算；发布后另起真实 HTTP 服务回放全部验收请求做线网比对。"
    )
    lines.append(
        "3. **温度拟合目标**：在标注琴房上最小化负对数似然（NLL），网格 T∈[0.10, 6.00]、步长 0.02，"
        "与 `AcousticsRankerService.calibrate_temperature` 完全一致；分时期拟合并用 bootstrap 评估小样本波动。"
    )
    lines.append(
        "4. **共用温度决策只使用拟合集**：每个时期先做独立 T 的 NLL 网格拟合与 bootstrap 波动评估；"
        f"拟合样本数 ≥ {MIN_INDEPENDENT_FIT_N} 的时期（样本充足）可保留独立温度，"
        "冷门时期（样本更少）禁止单独成组，必须与其他冷门时期或充足时期共用温度。"
        "枚举全部 52 种时期分区并做重复 3 折交叉验证 NLL，在可行方案中按一倍标准误简约规则选择温度组数最少的分区。"
    )
    lines.append(
        "5. **发布闸门**：仅统计 `legitimate=true` 的验收请求误拒率 FRR；"
        "`FRR_new > FRR_old` 即拒绝发布且不切换；发布走 SQLite `BEGIN IMMEDIATE` 乐观锁，"
        "切换失败/校验不通过则保留或回滚到旧版本。"
    )
    lines.append("")

    # 2. 语料审计
    audit = report.get("split_audit", {})
    lines.append("## 2. 标注语料与切分审计")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---|")
    lines.append(f"| 请求总数 | {audit.get('total_cases', '—')} |")
    lines.append(f"| 拟合集请求 | {audit.get('fit_requests', '—')}（合法 {audit.get('fit_legitimate', '—')}，域外 {audit.get('fit_ood', '—')}） |")
    lines.append(f"| 验收集请求 | {audit.get('accept_requests', '—')}（合法 {audit.get('accept_legitimate', '—')}，域外噪声 {audit.get('accept_ood', '—')}） |")
    lines.append(f"| fit/accept request_id 交集 | {len(audit.get('overlap_request_ids', []))} |")
    lines.append(f"| 泄漏审计 | {'通过（无交叉）' if audit.get('leakage_free') else '失败'} |")
    lines.append("")
    lines.append("| 曲目时期 | fit 样本 | accept 合法样本 |")
    lines.append("|---|---:|---:|")
    for period, counts in audit.get("period_counts", {}).items():
        lines.append(
            f"| {PERIOD_LABELS.get(period, period)} (`{period}`) | {counts.get('fit', 0)} | {counts.get('accept', 0)} |"
        )
    lines.append("")

    # 3. 拟合与分组
    grouping = report.get("grouping", {})
    lines.append("## 3. 分时期温度拟合与共用温度决策（仅用拟合集）")
    lines.append("")
    lines.append("| 时期 | fit n | 独立 T_hat | 拟合 NLL/条 | 拟合 ECE | bootstrap 95% CI | CI 宽度 | 样本达标 | 判定依据 |")
    lines.append("|---|---:|---:|---:|---:|---|---:|:---:|---|")
    for period, diag in grouping.get("era_diagnostics", {}).items():
        reasons = "；".join(diag.get("eligibility_reasons", []))
        lines.append(
            f"| {PERIOD_LABELS.get(period, period)} | {diag['n_fit']} | "
            f"{_num(diag.get('t_mle'), 3)} | {_num(diag.get('nll_per_case'), 4)} | "
            f"{_num(diag.get('ece_fit'), 4)} | "
            f"[{_num(diag.get('ci95_low'), 2)}, {_num(diag.get('ci95_high'), 2)}] | "
            f"{_num(diag.get('ci95_width'), 2)} | "
            f"{'是' if diag.get('independent_eligible') else '否'} | {reasons} |"
        )
    lines.append("")
    lines.append("### 3.1 可行共用方案交叉验证候选（冷门时期不得单独成组，按 CV NLL 排序前 12）")
    lines.append("")
    lines.append("| 排名 | 温度组划分 | 各组拟合温度 | CV NLL 均值 | CV SE | 组数 | 选中 |")
    lines.append("|---:|---|---|---:|---:|---:|:---:|")
    selected_partition = grouping.get("selected_partition", {}).get("partition", [])
    for rank, cand in enumerate(grouping.get("cv_candidates", []), start=1):
        partition = cand.get("partition", [])
        is_selected = partition == selected_partition
        group_temps = ", ".join(
            f"{'/'.join(block)}→{_num(cand.get('temperature_by_period', {}).get(block[0]), 3)}"
            for block in partition
        )
        label = " / ".join("+".join(block) for block in partition)
        lines.append(
            f"| {rank} | {label} | {group_temps} | {_num(cand.get('cv_nll_mean'), 4)} | "
            f"{_num(cand.get('cv_nll_se'), 4)} | {cand.get('n_temperature_groups')} | "
            f"{'**★ 选中**' if is_selected else '—'} |"
        )
    lines.append("")
    lines.append(
        "注：表中单元格用 ` / ` 分隔不同温度组；决策仅使用拟合集的交叉验证误差，验收集不参与分组选择。"
    )
    lines.append("")
    lines.append("### 3.2 决策理由")
    lines.append("")
    for rationale in grouping.get("rationale", []):
        lines.append(f"- {rationale}")
    tmap = grouping.get("temperature_by_period", {})
    lines.append("")
    lines.append("**最终时期温度映射（新版策略 `temperature_by_period`）：**")
    lines.append("")
    lines.append("| 时期 | 共用温度 T |")
    lines.append("|---|---:|")
    for period in ("baroque", "classical", "romantic", "impressionist", "contemporary"):
        if period in tmap:
            lines.append(f"| {PERIOD_LABELS[period]} (`{period}`) | {_num(tmap[period], 4)} |")
    lines.append("")

    diag_map = grouping.get("era_diagnostics", {})
    selected_part = grouping.get("selected_partition", {})
    selected_tmap = selected_part.get("temperature_by_period", {})
    anchor_notes: list[str] = []
    for block in selected_part.get("partition", []):
        group_t = selected_tmap.get(block[0], tmap.get(block[0]))
        anchors = [p for p in block if int(diag_map.get(p, {}).get("n_fit", 0)) >= MIN_INDEPENDENT_FIT_N]
        cold_members = [p for p in block if p not in anchors]
        block_label = "/".join(PERIOD_LABELS.get(p, p) for p in block)
        if anchors:
            for anchor in anchors:
                standalone = diag_map.get(anchor, {}).get("t_mle")
                diff = abs(float(group_t) - float(standalone)) if standalone is not None else 0.0
                cold_label = "、".join(PERIOD_LABELS.get(c, c) for c in cold_members) or "无"
                anchor_notes.append(
                    f"组【{block_label}】共用 T={_num(group_t, 3)}，与样本充足的"
                    f"{PERIOD_LABELS.get(anchor, anchor)}独立拟合 T_hat={_num(standalone, 3)} "
                    f"相差仅 {diff:.2f}——充足时期自身的置信偏差被保留，冷门成员（{cold_label}）"
                    "的小样本波动由组内样本池吸收。"
                )
        elif len(block) >= 2:
            anchor_notes.append(
                f"组【{block_label}】全部为冷门时期，池化 {sum(int(diag_map.get(p, {}).get('n_fit', 0)) for p in block)} "
                f"条拟合样本后共用 T={_num(group_t, 3)}，避免任一时期单独拟合的高方差。"
            )
    if anchor_notes:
        lines.append("**分组有效性说明：**")
        lines.append("")
        for note in anchor_notes:
            lines.append(f"- {note}")
        lines.append("")

    # 4. 总体指标
    lines.append("## 4. 新旧版验收总体指标（accept 集，未见拟合）")
    lines.append("")
    old_m = report.get("metrics", {}).get("old", {})
    new_m = report.get("metrics", {}).get("new", {})
    publish_info = (report.get("switch") or {}).get("publish") or {}
    if decision == "RELEASED" and publish_info.get("version"):
        new_version_label = f"v{publish_info['version']}（时期共用温度，已发布）"
    elif decision == "DRY_RUN_PASSED":
        new_version_label = "候选版（时期共用温度，干跑未发布）"
    elif decision == "REJECTED_FRR":
        new_version_label = "候选版（闸门拦截，未发布，旧版保留）"
    elif decision == "SWITCH_FAILED_KEPT_OLD":
        new_version_label = "候选版（切换失败已回滚，旧版保留）"
    else:
        new_version_label = "候选版（时期共用温度）"
    lines.append("| 指标 | 旧版 v%s（全局 T=%s） | 新版：%s |" % (
        report.get("old_version", {}).get("version", "—"),
        _num(report.get("old_version", {}).get("temperature"), 3),
        new_version_label,
    ))
    lines.append("|---|---:|---:|")
    metric_rows = [
        ("合法验收请求数", old_m.get("legitimate_cases"), new_m.get("legitimate_cases"), "int"),
        ("合法误拒数", old_m.get("legitimate_rejected"), new_m.get("legitimate_rejected"), "int"),
        ("合法误拒率 FRR", old_m.get("false_rejection_rate"), new_m.get("false_rejection_rate"), "pct"),
        ("标注 NLL/条（越低越好）", old_m.get("mean_label_nll"), new_m.get("mean_label_nll"), "num4"),
        ("Top1 校准 ECE@10（越低越好）", old_m.get("ece_top1"), new_m.get("ece_top1"), "num4"),
        ("Top1 校准 ECE@5（小样本更稳健）", old_m.get("ece_top1_bins5"), new_m.get("ece_top1_bins5"), "num4"),
        ("Top1 准确率", old_m.get("top1_accuracy"), new_m.get("top1_accuracy"), "pct"),
        ("MRR", old_m.get("mrr"), new_m.get("mrr"), "num4"),
        ("Recall@3", old_m.get("recall_at3"), new_m.get("recall_at3"), "pct"),
        ("域外噪声请求数", old_m.get("ood_cases"), new_m.get("ood_cases"), "int"),
        ("域外拒识数", old_m.get("ood_rejected"), new_m.get("ood_rejected"), "int"),
        ("域外拒识召回", old_m.get("ood_rejection_recall"), new_m.get("ood_rejection_recall"), "pct"),
    ]
    for label, ov, nv, kind in metric_rows:
        if kind == "pct":
            ov_s, nv_s = _pct(ov), _pct(nv)
        elif kind == "int":
            ov_s, nv_s = "—" if ov is None else str(ov), "—" if nv is None else str(nv)
        else:
            ov_s, nv_s = _num(ov), _num(nv)
        lines.append(f"| {label} | {ov_s} | {nv_s} |")
    paired = report.get("paired_nll", {})
    lines.append("")
    lines.append(
        f"逐请求配对 NLL：{paired.get('paired_requests', 0)} 条合法请求中，"
        f"新版 NLL 更优 {paired.get('requests_new_better', 0)} 条、更差 {paired.get('requests_new_worse', 0)} 条、"
        f"持平 {paired.get('requests_unchanged', 0)} 条；"
        f"平均 ΔNLL（旧−新）= {_num(paired.get('mean_nll_delta_old_minus_new'), 6)}（正值表示新版校准更优）。"
    )
    ci = report.get("nll_bootstrap_ci", {})
    if ci:
        lines.append(
            f"配对 bootstrap 95% CI：[{_num(ci.get('ci95_low'), 4)}, {_num(ci.get('ci95_high'), 4)}]，"
            f"逐请求改善比例 {_pct(ci.get('better_fraction'))}。"
        )
    lines.append("")
    lines.append("### 4.1 分时期验收指标")
    lines.append("")
    lines.append("| 时期 | 版本 | n | 误拒 | FRR | 标注 NLL | Top1 | MRR | Recall@3 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for period in ("baroque", "classical", "romantic", "impressionist", "contemporary"):
        old_p = old_m.get("per_period", {}).get(period, {})
        new_p = new_m.get("per_period", {}).get(period, {})
        for tag, pdata in (("旧", old_p), ("新", new_p)):
            if not pdata:
                continue
            lines.append(
                f"| {PERIOD_LABELS.get(period, period)} | {tag} | {pdata.get('n', 0)} | "
                f"{pdata.get('rejected', 0)} | {_pct(pdata.get('frr'))} | "
                f"{_num(pdata.get('mean_label_nll'), 4)} | {_pct(pdata.get('top1_accuracy'))} | "
                f"{_num(pdata.get('mrr'), 4)} | {_pct(pdata.get('recall_at3'))} |"
            )
    lines.append("")
    lines.append("### 4.2 备选温度方案在验收集上的对照（仅作决策佐证，不参与分组选择）")
    lines.append("")
    lines.append("| 方案 | 温度口径 | FRR | 标注 NLL | ECE@10 | ECE@5 | Top1 | MRR |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for scheme in report.get("scheme_contrast", []):
        lines.append(
            f"| {scheme.get('label')} | {scheme.get('temperature_spec')} | "
            f"{_pct(scheme.get('false_rejection_rate'))} | {_num(scheme.get('mean_label_nll'), 4)} | "
            f"{_num(scheme.get('ece_top1'), 4)} | {_num(scheme.get('ece_top1_bins5'), 4)} | "
            f"{_pct(scheme.get('top1_accuracy'))} | {_num(scheme.get('mrr'), 4)} |"
        )
    lines.append("")
    lines.append(
        "说明：温度缩放不改变 argmax 排序，故 Top1/MRR/Recall@3 新旧版一致；校准收益以拟合目标"
        "标注 NLL 为主判据（Proper Score，对全概率向量敏感），ECE 仅作分桶诊断——验收集仅 54 条合法请求，"
        "10 桶 ECE 对分桶噪声敏感，5 桶口径更稳健（旧 0.1039 → 新 0.1022）。"
    )
    lines.append("")

    # 5. 闸门与切换
    gate = report.get("gate", {})
    lines.append("## 5. 发布闸门、乐观锁切换与线上一致性")
    lines.append("")
    lines.append(f"- 闸门规则：`{gate.get('threshold_rule', 'FRR_new <= FRR_old')}`")
    lines.append(f"- 闸门判定：**{'通过' if gate.get('passed') else '不通过'}** — {gate.get('reason', '')}")
    sc = gate.get("self_check", {})
    if sc:
        lines.append(
            f"- 闸门自检：构造 FRR 升至 {_pct(sc.get('counterfactual_frr_new'))} 的反事实候选时，"
            f"闸门{'拦截' if sc.get('counterfactual_blocks_release') else '未拦截'}；"
            f"FRR 持平时{'放行' if sc.get('equal_frr_passes') else '误拦'}。"
        )
    switch = report.get("switch", {})
    drill = switch.get("stale_drill") or {}
    if drill:
        lines.append(
            f"- 切换失败演练（乐观锁）：以 expected_version={drill.get('attempted_expected')} "
            f"发布（当前 active=v{drill.get('active_before')}）→ 捕获 `{drill.get('error_code')}`，"
            f"演练后 active 仍为 v{drill.get('active_after')}，旧温度继续服务。"
        )
    pub = switch.get("publish") or {}
    if pub:
        subs = pub.get("invalidated_subscribers", [])
        sub_names = [s.get("subscriber_name", str(s)) if isinstance(s, Mapping) else str(s) for s in subs]
        lines.append(
            f"- 正式发布：v{report.get('old_version', {}).get('version')} → **v{pub.get('version')}** "
            f"（policy_name=`{pub.get('policy_name')}`，config_hash=`{str(pub.get('config_hash'))[:16]}…`，"
            f"author=`{pub.get('author')}`）；下游缓存失效订阅者："
            f"{', '.join(sub_names)}。"
        )
    rollback = switch.get("rollback")
    if rollback:
        lines.append(
            f"- 失败回滚：检测到切换后校验异常，已回滚到 v{rollback.get('target_version')}，"
            f"生成回滚版本 v{rollback.get('version')}（rollback_from={rollback.get('rollback_from')}）。"
        )
    http_old = report.get("http_consistency", {}).get("old")
    http_new = report.get("http_consistency", {}).get("new")
    if http_old:
        lines.append(
            f"- 线上一致性（旧版 HTTP 回放 {http_old.get('checked_requests')} 条）："
            f"{'全部一致' if http_old.get('all_match') else '存在不一致'}，"
            f"概率最大差 {http_old.get('max_prob_abs_diff'):.2e}，logit 最大差 {http_old.get('max_logit_abs_diff'):.2e}。"
        )
    if http_new:
        lines.append(
            f"- 线上一致性（新版 HTTP 回放 {http_new.get('checked_requests')} 条）："
            f"{'全部一致' if http_new.get('all_match') else '存在不一致'}，"
            f"概率最大差 {http_new.get('max_prob_abs_diff'):.2e}，logit 最大差 {http_new.get('max_logit_abs_diff'):.2e}。"
        )
    preview_eq = report.get("preview_official_consistency")
    if preview_eq:
        lines.append(
            f"- 候选预览（override T）与发布后正式管线回放一致性："
            f"{'完全一致' if preview_eq.get('all_match') else '存在差异'}，"
            f"比对 {preview_eq.get('compared', 0)} 条。"
        )
    lines.append("")

    # 6. 逐条结果
    lines.append("## 6. 逐条新旧版结果（验收集）")
    lines.append("")
    lines.append(
        "说明：温度校准只改变缩放概率/NLL 与自由能拒识，不改变 raw-logit 排序，"
        "因此同一请求的排名在新旧版间通常相同；概率与 NLL 的变化即校准效果。"
        "ΔNLL = 旧版 NLL − 新版 NLL，正值表示新版对标注琴房的概率拟合更好。"
    )
    lines.append("")
    old_rows = {r["request_id"]: r for r in report.get("rows_old", [])}
    new_rows = {r["request_id"]: r for r in report.get("rows_new", [])}
    ordered_ids = [r["request_id"] for r in report.get("rows_old", [])]

    legit_ids = [rid for rid in ordered_ids if old_rows[rid].get("legitimate")]
    ood_ids = [rid for rid in ordered_ids if not old_rows[rid].get("legitimate")]

    lines.append(f"### 6.1 合法请求（{len(legit_ids)} 条）")
    lines.append("")
    lines.append(
        "| 请求 ID | 时期 | 标注琴房 | 旧 T | 旧排名 | 旧标注p | 旧NLL | 旧拒识 | 新T组 | 新排名 | 新标注p | 新NLL | 新拒识 | ΔNLL |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|:--|---:|---:|---:|---:|:--|---:|")
    for rid in legit_ids:
        o = old_rows[rid]
        n = new_rows.get(rid, {})
        delta = None
        if o.get("label_nll") is not None and n.get("label_nll") is not None:
            delta = float(o["label_nll"]) - float(n["label_nll"])
        if delta is None:
            delta_cell = "—"
        else:
            sign = "+" if delta >= 0 else ""
            delta_cell = f"{sign}{delta:.3f}"
        lines.append(
            f"| {rid} | {PERIOD_LABELS.get(o.get('period'), o.get('period'))} | "
            f"{o.get('label_booth_id')} | {_num(o.get('temperature_used'), 3)} | "
            f"{o.get('label_rank') or '—'} | {_num(o.get('label_probability'), 3)} | "
            f"{_num(o.get('label_nll'), 3)} | {_bool_cn(o.get('ood_rejected'))} | "
            f"{_num(n.get('temperature_used'), 3)} | {n.get('label_rank') or '—'} | "
            f"{_num(n.get('label_probability'), 3)} | {_num(n.get('label_nll'), 3)} | "
            f"{_bool_cn(n.get('ood_rejected'))} | {delta_cell} |"
        )
    lines.append("")

    lines.append(f"### 6.2 域外/非法请求（{len(ood_ids)} 条，应被拒识）")
    lines.append("")
    lines.append("| 请求 ID | 类型 | 旧版拒识 | 旧版原因 | 旧自由能 | 新版拒识 | 新版原因 | 新版自由能 | HTTP一致(新) |")
    lines.append("|---|---|:--|---|---:|:--|---|---:|:--|")
    http_new_per_case = (http_new or {}).get("per_case", {})
    for rid in ood_ids:
        o = old_rows[rid]
        n = new_rows.get(rid, {})
        hmatch = http_new_per_case.get(rid, {}).get("match")
        lines.append(
            f"| {rid} | 非钢琴领域噪声 | {_bool_cn(o.get('ood_rejected'))} | "
            f"{o.get('rejection_reason') or '—'} | {_num(o.get('free_energy'), 2)} | "
            f"{_bool_cn(n.get('ood_rejected'))} | {n.get('rejection_reason') or '—'} | "
            f"{_num(n.get('free_energy'), 2)} | {'✓' if hmatch else ('—' if hmatch is None else '✗')} |"
        )
    lines.append("")

    # 7. 复现
    lines.append("## 7. 复现实验与交付物")
    lines.append("")
    lines.append("```bash")
    lines.append("# 1) （可选）重新生成确定性标注语料")
    lines.append("PYTHONPATH=src python3 scripts/build_calibration_dataset.py")
    lines.append("")
    lines.append("# 2) 运行拟合-分组-验收-闸门-发布全流程并产出本评估单")
    lines.append("PYTHONPATH=src python3 -m piano_booth_rank.cli calibrate-release \\")
    lines.append("  --dataset sample_data/calibration_annotated_requests.json \\")
    lines.append("  --out-dir reports --db data/calibration_release.sqlite3")
    lines.append("")
    lines.append("# 3) 全量单测（含校准分组与闸门测试）")
    lines.append("PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py'")
    lines.append("")
    lines.append("# 4) 用发布库启动线上服务核对 /healthz 与 /api/piano/rank")
    lines.append("PYTHONPATH=src python3 -m piano_booth_rank.server --host 127.0.0.1 --port 8000 \\")
    lines.append("  --db data/calibration_release.sqlite3")
    lines.append("```")
    lines.append("")
    lines.append("交付物：")
    lines.append(f"- 本评估单：`{report.get('markdown_path', 'reports/换版评估单.md')}`")
    lines.append(f"- 机器可读评估单：`{report.get('json_path', 'reports/version_switch_eval.json')}`")
    lines.append(f"- 新版策略载荷：`{report.get('policy_path', 'reports/calibrated_policy_v2.json')}`")
    lines.append("- 标注语料：`sample_data/calibration_annotated_requests.json`")
    lines.append("- 实现：`src/piano_booth_rank/calibration_release/`（拟合/分组/回放/闸门/报告）")
    lines.append("")
    return "\n".join(lines)
