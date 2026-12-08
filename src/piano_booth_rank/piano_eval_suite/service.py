"""Offline NDCG@k, MRR, and maker/tone diversity evaluator with safe empty-bucket handling."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .contracts import (
    EvalBucketCounts,
    EvalCaseInput,
    EvalCaseResult,
    EvalSuiteSummary,
)


class PianoEvalSuiteService:
    """Computes NDCG@k, MRR, Recall@k, and maker/tone diversity with zero-division protection."""

    def evaluate_cases(
        self,
        raw_cases: Sequence[EvalCaseInput | Mapping[str, Any]],
        *,
        k: int = 3,
    ) -> EvalSuiteSummary:
        """Evaluate ranking quality and brand/tone diversity across all cases."""
        top_k = max(1, int(k))
        cases = [self._coerce_case(c) for c in raw_cases]

        case_results: list[EvalCaseResult] = []
        ndcg_values: list[float] = []
        mrr_values: list[float] = []
        recall_values: list[float] = []
        entropy_values: list[float] = []
        distinct_maker_values: list[int] = []

        empty_relevant = 0
        empty_preds = 0
        all_negative = 0

        for case in cases:
            top_ids = case.predicted_booth_ids[:top_k]
            top_makers = case.predicted_makers[:top_k]
            top_tones = case.predicted_tone_families[:top_k]

            maker_entropy = self._shannon_entropy(top_makers)
            distinct_makers = len(set(top_makers))
            distinct_tones = len(set(top_tones)) if top_tones else distinct_makers
            entropy_values.append(maker_entropy)
            distinct_maker_values.append(distinct_makers)

            relevant_set = set(case.relevant_booths)
            if not relevant_set:
                empty_relevant += 1
                case_results.append(
                    EvalCaseResult(
                        query_id=case.query_id,
                        bucket="EMPTY_RELEVANT_SET",
                        ndcg_at_k=None,
                        mrr=None,
                        recall_at_k=None,
                        maker_entropy=maker_entropy,
                        distinct_makers=distinct_makers,
                        distinct_tone_families=distinct_tones,
                    )
                )
                continue

            if not top_ids:
                empty_preds += 1
                ndcg_values.append(0.0)
                mrr_values.append(0.0)
                recall_values.append(0.0)
                case_results.append(
                    EvalCaseResult(
                        query_id=case.query_id,
                        bucket="EMPTY_PREDICTIONS",
                        ndcg_at_k=0.0,
                        mrr=0.0,
                        recall_at_k=0.0,
                        maker_entropy=maker_entropy,
                        distinct_makers=distinct_makers,
                        distinct_tone_families=distinct_tones,
                    )
                )
                continue

            hits = [1 if bid in relevant_set else 0 for bid in top_ids]
            if sum(hits) == 0:
                all_negative += 1
                bucket = "ALL_NEGATIVE_BUCKET"
            else:
                bucket = "EVALUATED_HIT"

            dcg = self._dcg(hits)
            ideal_len = min(top_k, len(relevant_set))
            idcg = self._dcg([1] * ideal_len)
            ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

            mrr = 0.0
            for idx, bid in enumerate(case.predicted_booth_ids):
                if bid in relevant_set:
                    mrr = 1.0 / (idx + 1)
                    break

            recall = len(set(top_ids) & relevant_set) / len(relevant_set)

            ndcg_values.append(ndcg)
            mrr_values.append(mrr)
            recall_values.append(recall)

            case_results.append(
                EvalCaseResult(
                    query_id=case.query_id,
                    bucket=bucket,
                    ndcg_at_k=round(ndcg, 8),
                    mrr=round(mrr, 8),
                    recall_at_k=round(recall, 8),
                    maker_entropy=maker_entropy,
                    distinct_makers=distinct_makers,
                    distinct_tone_families=distinct_tones,
                )
            )

        evaluated_cases = len(ndcg_values)
        mean_ndcg = (sum(ndcg_values) / evaluated_cases) if evaluated_cases > 0 else 0.0
        mean_mrr = (sum(mrr_values) / evaluated_cases) if evaluated_cases > 0 else 0.0
        mean_recall = (sum(recall_values) / evaluated_cases) if evaluated_cases > 0 else 0.0
        mean_entropy = (sum(entropy_values) / len(entropy_values)) if entropy_values else 0.0
        mean_distinct = (sum(distinct_maker_values) / len(distinct_maker_values)) if distinct_maker_values else 0.0

        diag_codes: list[str] = []
        if empty_relevant > 0:
            diag_codes.append("EMPTY_RELEVANT_SET")
        if empty_preds > 0:
            diag_codes.append("EMPTY_PREDICTIONS")
        if all_negative > 0:
            diag_codes.append("ALL_NEGATIVE_BUCKET")

        return EvalSuiteSummary(
            k=top_k,
            mean_ndcg_at_k=round(mean_ndcg, 8),
            mean_mrr=round(mean_mrr, 8),
            mean_recall_at_k=round(mean_recall, 8),
            mean_maker_entropy=round(mean_entropy, 8),
            mean_distinct_makers=round(mean_distinct, 8),
            bucket_counts=EvalBucketCounts(
                total_cases=len(cases),
                evaluated_cases=evaluated_cases,
                empty_relevant_set=empty_relevant,
                empty_predictions=empty_preds,
                all_negative_bucket=all_negative,
            ),
            case_results=tuple(case_results),
            diagnostic_codes=tuple(diag_codes),
        )

    @staticmethod
    def _dcg(relevances: Sequence[int]) -> float:
        total = 0.0
        for idx, rel in enumerate(relevances):
            if rel > 0:
                total += (2**rel - 1) / math.log2(idx + 2)
        return total

    @staticmethod
    def _shannon_entropy(labels: Sequence[str]) -> float:
        if not labels:
            return 0.0
        counts: dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        n = len(labels)
        entropy = 0.0
        for cnt in counts.values():
            p = cnt / n
            if p > 0.0:
                entropy -= p * math.log2(p)
        return round(entropy, 8)

    @staticmethod
    def _coerce_case(raw: EvalCaseInput | Mapping[str, Any]) -> EvalCaseInput:
        if isinstance(raw, EvalCaseInput):
            return raw
        preds = raw.get("predicted_booths", [])
        pred_ids: list[str] = []
        pred_makers: list[str] = []
        pred_tones: list[str] = []
        for item in preds:
            if isinstance(item, Mapping):
                pred_ids.append(str(item["booth_id"]))
                pred_makers.append(str(item.get("maker", "unknown")).lower())
                pred_tones.append(str(item.get("tone_family", "unknown")).lower())
            else:
                pred_ids.append(str(item))
                pred_makers.append("unknown")
                pred_tones.append("unknown")
        return EvalCaseInput(
            query_id=str(raw.get("query_id", "unknown")),
            relevant_booths=tuple(str(x) for x in raw.get("relevant_booths", [])),
            predicted_booth_ids=tuple(pred_ids),
            predicted_makers=tuple(pred_makers),
            predicted_tone_families=tuple(pred_tones),
        )
