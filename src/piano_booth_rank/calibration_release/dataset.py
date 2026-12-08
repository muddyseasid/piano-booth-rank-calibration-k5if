"""Loading and leakage audits for annotated calibration datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from piano_booth_rank.pianist_ctx_prep.contracts import VALID_PERIODS

from .contracts import ACCEPT_SPLIT, FIT_SPLIT, AnnotatedCase


class DatasetError(ValueError):
    """Raised when the annotated corpus violates the calibration contract."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def load_dataset(path: str | Path) -> dict[str, Any]:
    """Load a dataset JSON document from disk."""
    raw = Path(path).read_text(encoding="utf-8")
    doc = json.loads(raw)
    if not isinstance(doc, Mapping) or not isinstance(doc.get("cases"), list):
        raise DatasetError("INVALID_DATASET", "Dataset document must contain a 'cases' list")
    return dict(doc)


def parse_cases(doc: Mapping[str, Any]) -> list[AnnotatedCase]:
    """Parse and validate every annotated case."""
    booth_ids = {str(b.get("booth_id")) for b in doc.get("booths", []) if isinstance(b, Mapping)}
    cases: list[AnnotatedCase] = []
    seen_ids: set[str] = set()

    for idx, raw_case in enumerate(doc["cases"]):
        if not isinstance(raw_case, Mapping):
            raise DatasetError("INVALID_CASE", f"case #{idx} is not an object")
        request = raw_case.get("request")
        if not isinstance(request, Mapping):
            raise DatasetError("INVALID_CASE_REQUEST", f"case #{idx} missing request object")
        request_id = str(raw_case.get("request_id") or request.get("request_id") or "").strip()
        if not request_id:
            raise DatasetError("MISSING_REQUEST_ID", f"case #{idx} has no request_id")
        if request_id in seen_ids:
            raise DatasetError("DUPLICATE_REQUEST_ID", f"Duplicate annotated request_id: {request_id}")
        seen_ids.add(request_id)

        split = str(raw_case.get("split", "")).strip().lower()
        if split not in (FIT_SPLIT, ACCEPT_SPLIT):
            raise DatasetError(
                "INVALID_SPLIT",
                f"case {request_id}: split must be '{FIT_SPLIT}' or '{ACCEPT_SPLIT}', got {split!r}",
            )

        legitimate = bool(raw_case.get("legitimate", False))
        period = str(raw_case.get("period", "")).strip().lower()
        annotation = raw_case.get("annotation") if isinstance(raw_case.get("annotation"), Mapping) else {}
        label_id = annotation.get("label_booth_id")
        label_id = str(label_id) if label_id is not None else None

        if legitimate:
            if period not in VALID_PERIODS:
                raise DatasetError(
                    "INVALID_PERIOD",
                    f"case {request_id}: legitimate case period must be one of {sorted(VALID_PERIODS)}",
                )
            if not label_id:
                raise DatasetError("MISSING_LABEL", f"legitimate case {request_id} missing label_booth_id")
            if booth_ids and label_id not in booth_ids:
                raise DatasetError(
                    "LABEL_NOT_IN_POOL",
                    f"case {request_id}: label {label_id} is not among dataset booths",
                )
        else:
            if label_id is not None and booth_ids and label_id not in booth_ids:
                raise DatasetError(
                    "LABEL_NOT_IN_POOL",
                    f"OOD case {request_id}: label {label_id} is not among dataset booths",
                )

        cases.append(
            AnnotatedCase(
                request_id=request_id,
                split=split,
                legitimate=legitimate,
                period=period,
                request=dict(request),
                label_booth_id=label_id,
                annotation=dict(annotation),
            )
        )
    return cases


def audit_split_disjointness(cases: Sequence[AnnotatedCase]) -> dict[str, Any]:
    """Assert fit/accept request ids never overlap and return split counts."""
    fit_ids = {c.request_id for c in cases if c.split == FIT_SPLIT}
    accept_ids = {c.request_id for c in cases if c.split == ACCEPT_SPLIT}
    overlap = sorted(fit_ids & accept_ids)
    if overlap:
        raise DatasetError(
            "SPLIT_LEAKAGE",
            f"Request ids appear in both fit and accept splits: {overlap[:5]}",
        )
    fit_legit = [c for c in cases if c.split == FIT_SPLIT and c.legitimate]
    accept_legit = [c for c in cases if c.split == ACCEPT_SPLIT and c.legitimate]
    accept_ood = [c for c in cases if c.split == ACCEPT_SPLIT and not c.legitimate]
    fit_ood = [c for c in cases if c.split == FIT_SPLIT and not c.legitimate]

    period_counts: dict[str, dict[str, int]] = {}
    for c in fit_legit:
        bucket = period_counts.setdefault(c.period, {"fit": 0, "accept": 0})
        bucket["fit"] += 1
    for c in accept_legit:
        bucket = period_counts.setdefault(c.period, {"fit": 0, "accept": 0})
        bucket["accept"] += 1

    return {
        "total_cases": len(cases),
        "fit_requests": len(fit_ids),
        "accept_requests": len(accept_ids),
        "fit_legitimate": len(fit_legit),
        "accept_legitimate": len(accept_legit),
        "accept_ood": len(accept_ood),
        "fit_ood": len(fit_ood),
        "overlap_request_ids": overlap,
        "period_counts": dict(sorted(period_counts.items())),
        "leakage_free": True,
    }


def cases_by_split(cases: Sequence[AnnotatedCase], split: str) -> list[AnnotatedCase]:
    return [c for c in cases if c.split == split]
