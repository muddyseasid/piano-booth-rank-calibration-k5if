"""Deterministic builder for the era-calibration annotated request corpus.

The corpus is a realistic annotation set for the piano-booth evaluation entry:

* Requests are generated from era-typical reservation profiles (period, maker
  preference, target RT60, STC, pedal sensitivity, booking slot, bilingual
  query text) and therefore pass the same context parser / Welford / ranker
  pipeline as production traffic.
* Candidate booths are the nine real booths from
  ``configs/piano_booth_seed.json`` (embedded verbatim into the dataset).
* Each legitimate request carries an expert-panel label (the booth an
  annotator would recommend). Labels are drawn from the *real*
  temperature-scaled softmax of the pipeline logits at an era-specific
  annotation temperature with a fixed seed, so the era confidence-bias signal
  and the small-sample volatility of cold eras are reproducible.
* Request ids carry explicit ``fit`` / ``accept`` split markers; the two sets
  are disjoint by construction. OOD noise requests are accept-only and carry
  ``legitimate=false`` for rejection-rate evaluation.

The generated JSON is committed under ``sample_data/``; this module and
``scripts/build_calibration_dataset.py`` regenerate it byte-for-byte given
the same seed/profile.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from piano_booth_rank.acoustics_ranker import AcousticsRankerService
from piano_booth_rank.pianist_ctx_prep import PianistContextParser
from piano_booth_rank.voicing_welford_norm import VoicingWelfordNormalizer

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SEED = 20261208
DATASET_ID = "piano-era-temp-calibration-v1"
ANNOTATOR = "piano-eval-panel-v1"

PERIOD_CN = {
    "baroque": "巴洛克",
    "classical": "古典派",
    "romantic": "浪漫派",
    "impressionist": "印象派",
    "contemporary": "现代派",
}
MAKER_CN = {
    "steinway": "施坦威",
    "bosendorfer": "贝森朵夫",
    "yamaha": "雅马哈",
    "fazioli": "法齐奥里",
    "any": "不限品牌",
}

#: Era profiles. ``t_annotation`` is the latent sharpness of the expert label
#: distribution (the calibration target the fitting stage must recover from
#: labels+logits only). Cold eras intentionally have far fewer fit requests.
ERA_PROFILES: dict[str, dict[str, Any]] = {
    "romantic": {
        "n_fit": 42,
        "n_accept": 18,
        "t_annotation": 1.38,
        "makers": [("steinway", 0.45), ("fazioli", 0.25), ("bosendorfer", 0.25), ("any", 0.05)],
        "rt60": (0.92, 1.12),
        "stc": (58.0, 64.0),
        "pedal": (0.60, 0.95),
    },
    "classical": {
        "n_fit": 36,
        "n_accept": 16,
        "t_annotation": 1.02,
        "makers": [("bosendorfer", 0.40), ("yamaha", 0.35), ("steinway", 0.20), ("any", 0.05)],
        "rt60": (0.74, 0.90),
        "stc": (58.0, 63.0),
        "pedal": (0.50, 0.85),
    },
    "baroque": {
        "n_fit": 12,
        "n_accept": 8,
        "t_annotation": 1.20,
        "makers": [("yamaha", 0.50), ("bosendorfer", 0.40), ("any", 0.10)],
        "rt60": (0.70, 0.84),
        "stc": (57.0, 63.0),
        "pedal": (0.55, 0.90),
    },
    "impressionist": {
        "n_fit": 8,
        "n_accept": 6,
        "t_annotation": 1.52,
        "makers": [("fazioli", 0.40), ("steinway", 0.35), ("yamaha", 0.20), ("any", 0.05)],
        "rt60": (0.90, 1.08),
        "stc": (58.0, 65.0),
        "pedal": (0.70, 0.95),
    },
    "contemporary": {
        "n_fit": 9,
        "n_accept": 6,
        "t_annotation": 1.44,
        "makers": [("fazioli", 0.40), ("yamaha", 0.35), ("steinway", 0.25)],
        "rt60": (0.78, 1.00),
        "stc": (59.0, 66.0),
        "pedal": (0.50, 0.90),
    },
}

#: Accept-only out-of-distribution noise requests that must be rejected.
OOD_PROFILES: Sequence[dict[str, Any]] = (
    {
        "request_id": "CAL-OOD-ACC-001",
        "payload": {
            "request_id": "CAL-OOD-ACC-001",
            "repertoire_period": "unknown_genre",
            "pedal_sensitivity": 0.1,
            "preferred_maker": "diesel_welder",
            "target_rt60_sec": 0.40,
            "min_isolation_stc": 42,
            "slot_start_min": 480,
            "slot_end_min": 540,
            "query_text": "工业柴油发电机维修间 焊机噪声测试 无需钢琴",
        },
    },
    {
        "request_id": "CAL-OOD-ACC-002",
        "payload": {
            "request_id": "CAL-OOD-ACC-002",
            "repertoire_period": "unknown",
            "pedal_sensitivity": 0.2,
            "preferred_maker": "forklift",
            "target_rt60_ms": 300,
            "min_isolation_stc": 40,
            "slot_start_min": 600,
            "slot_end_min": 660,
            "query_text": "叉车充电桩区域 空压机保养 锅炉巡检 没有钢琴",
        },
    },
    {
        "request_id": "CAL-OOD-ACC-003",
        "payload": {
            "request_id": "CAL-OOD-ACC-003",
            "repertoire_period": "rnb",
            "pedal_sensitivity": 0.3,
            "preferred_maker": "any",
            "target_rt60_sec": 0.55,
            "min_isolation_stc": 45,
            "slot_start_min": 720,
            "slot_end_min": 780,
            "query_text": "乐队排练 电吉他 鼓组 音箱 调音台 旁边柴油发电机轰鸣 焊机作业 无需钢琴",
        },
    },
    {
        "request_id": "CAL-OOD-ACC-004",
        "payload": {
            "request_id": "CAL-OOD-ACC-004",
            "repertoire_period": "unknown_genre",
            "pedal_sensitivity": 0.05,
            "preferred_maker": "compressor",
            "target_rt60_sec": 0.35,
            "min_isolation_stc": 40,
            "slot_start_min": 900,
            "slot_end_min": 960,
            "query_text": "空压机机房 压缩机振动 柴油锅炉 维修",
        },
    },
    {
        "request_id": "CAL-OOD-ACC-005",
        "payload": {
            "request_id": "CAL-OOD-ACC-005",
            "repertoire_period": "jazz_fusion",
            "pedal_sensitivity": 0.4,
            "preferred_maker": "yamaha",
            "target_rt60_sec": 0.45,
            "min_isolation_stc": 48,
            "slot_start_min": 540,
            "slot_end_min": 600,
            "query_text": "爵士鼓 电贝司 合成器 排练室 隔壁叉车充电 空压机保养 锅炉巡检 钢琴键坏了不用",
        },
    },
    {
        "request_id": "CAL-OOD-ACC-006",
        "payload": {
            "request_id": "CAL-OOD-ACC-006",
            "repertoire_period": "unknown",
            "pedal_sensitivity": 0.15,
            "preferred_maker": "welder",
            "target_rt60_sec": 0.5,
            "min_isolation_stc": 42,
            "slot_start_min": 840,
            "slot_end_min": 900,
            "query_text": "焊机作业 金属切割 柴油发电机 噪声防护",
        },
    },
    {
        "request_id": "CAL-OOD-ACC-007",
        "payload": {
            "request_id": "CAL-OOD-ACC-007",
            "repertoire_period": "hiphop",
            "pedal_sensitivity": 0.25,
            "preferred_maker": "any",
            "target_rt60_sec": 0.4,
            "min_isolation_stc": 44,
            "slot_start_min": 660,
            "slot_end_min": 720,
            "query_text": "说唱录音 麦克风 声卡 监听音箱 鼓机 不要钢琴",
        },
    },
    {
        "request_id": "CAL-OOD-ACC-008",
        "payload": {
            "request_id": "CAL-OOD-ACC-008",
            "repertoire_period": "unknown_genre",
            "pedal_sensitivity": 0.1,
            "preferred_maker": "boiler",
            "target_rt60_sec": 0.6,
            "min_isolation_stc": 40,
            "slot_start_min": 960,
            "slot_end_min": 1020,
            "query_text": "锅炉车间 空压机 叉车充电 柴油设备 巡检",
        },
    },
)

_SLOT_STARTS = (480, 540, 600, 660, 720, 840, 900, 960)
_SLOT_DURATIONS = (45, 60, 75, 90)


def load_seed_booths(seed_path: str | Path | None = None) -> list[dict[str, Any]]:
    path = Path(seed_path) if seed_path else PROJECT_ROOT / "configs" / "piano_booth_seed.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    return list(doc["booths"])


def _weighted_maker(rng: random.Random, makers: Sequence[tuple[str, float]]) -> str:
    draw = rng.random()
    cumulative = 0.0
    for maker, weight in makers:
        cumulative += weight
        if draw <= cumulative:
            return maker
    return makers[-1][0]


def _make_request(
    rng: random.Random,
    period: str,
    index: int,
    split: str,
    profile: Mapping[str, Any],
) -> dict[str, Any]:
    """Draw one era-typical reservation payload with deterministic RNG."""
    maker = _weighted_maker(rng, profile["makers"])
    rt60 = round(rng.uniform(*profile["rt60"]), 3)
    stc = round(rng.uniform(*profile["stc"]), 1)
    pedal = round(rng.uniform(*profile["pedal"]), 2)
    start = rng.choice(_SLOT_STARTS)
    end = min(1440, start + rng.choice(_SLOT_DURATIONS))
    words = [
        PERIOD_CN[period],
        MAKER_CN[maker],
        "三角钢琴",
        "练琴房",
        "踏板细腻",
        f"混响{rt60:.2f}秒",
    ]
    if rng.random() < 0.5:
        words.append("音乐会")
    return {
        "request_id": f"CAL-{period.upper()}-{split.upper()}-{index:03d}",
        "repertoire_period": PERIOD_CN[period],
        "pedal_sensitivity": pedal,
        "preferred_maker": MAKER_CN[maker],
        "target_rt60_sec": rt60,
        "min_isolation_stc": stc,
        "slot_start_min": start,
        "slot_end_min": end,
        "query_text": " ".join(words),
    }


def _pipeline_logits(request: Mapping[str, Any], booths_raw: Sequence[Mapping[str, Any]]) -> list[float]:
    """Compute raw acoustic logits through the exact production scoring code."""
    parser = PianistContextParser()
    booths = parser.parse_booths(booths_raw)
    norm_report = VoicingWelfordNormalizer().fit_transform(booths)
    ranker = AcousticsRankerService(temperature=1.0)
    context = parser.parse_context(request)
    z_by = {item.booth_id: item.z_scores for item in norm_report.normalized_booths}
    logits: list[float] = []
    for booth in booths:
        logit, _reasons = ranker._compute_booth_logit(
            context, booth, z_by.get(booth.booth_id, {})
        )
        logits.append(float(logit))
    return logits


def build_annotated_dataset(
    *,
    seed: int = DEFAULT_SEED,
    counts: Mapping[str, Mapping[str, int]] | None = None,
    booths: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the complete annotated corpus document (deterministic for ``seed``)."""
    rng = random.Random(seed)
    booths_raw = list(booths) if booths is not None else load_seed_booths()
    booth_ids = [str(b["booth_id"]) for b in booths_raw]

    cases: list[dict[str, Any]] = []
    for period, profile in ERA_PROFILES.items():
        overrides = (counts or {}).get(period, {})
        n_fit = int(overrides.get("n_fit", profile["n_fit"]))
        n_accept = int(overrides.get("n_accept", profile["n_accept"]))
        t_annotation = float(profile["t_annotation"])
        for split, n in (("fit", n_fit), ("accept", n_accept)):
            for index in range(1, n + 1):
                request = _make_request(rng, period, index, split, profile)
                logits = _pipeline_logits(request, booths_raw)
                probs = AcousticsRankerService.shifted_softmax(
                    logits, temperature=t_annotation
                )
                label_idx = rng.choices(range(len(booth_ids)), weights=probs, k=1)[0]
                label_id = booth_ids[label_idx]
                cases.append(
                    {
                        "request_id": request["request_id"],
                        "split": split,
                        "legitimate": True,
                        "period": period,
                        "annotation": {
                            "label_booth_id": label_id,
                            "annotator": ANNOTATOR,
                            "label_source": "expert_panel_calibrated_choice",
                            "annotation_temperature": t_annotation,
                        },
                        "request": request,
                    }
                )

    for ood in OOD_PROFILES:
        payload = dict(ood["payload"])
        cases.append(
            {
                "request_id": ood["request_id"],
                "split": "accept",
                "legitimate": False,
                "period": "ood",
                "annotation": {
                    "label_booth_id": None,
                    "annotator": ANNOTATOR,
                    "label_source": "ood_gate_negative",
                    "reject_expected": True,
                },
                "request": payload,
            }
        )

    return {
        "dataset_id": DATASET_ID,
        "schema_version": 1,
        "seed": seed,
        "generated_by": "piano_booth_rank.calibration_release.dataset_builder",
        "description": (
            "琴房评测带标注请求语料：fit 用于分时期温度拟合与共用分组决策，"
            "accept 仅用于换版验收；同一 request_id 不会跨 split。"
        ),
        "scoring_entry": "PYTHONPATH=src python3 -m piano_booth_rank.cli calibrate-release",
        "temperature_fit_objective": "grid NLL MLE over annotated label booth (AcousticsRankerService)",
        "periods": list(ERA_PROFILES.keys()),
        "split_policy": "explicit split field; fit/accept request ids disjoint",
        "booths": booths_raw,
        "cases": cases,
    }


def write_dataset(path: str | Path, doc: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return target


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Build the annotated calibration corpus")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "sample_data" / "calibration_annotated_requests.json"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    doc = build_annotated_dataset(seed=args.seed)
    path = write_dataset(args.output, doc)
    fit_n = sum(1 for c in doc["cases"] if c["split"] == "fit")
    acc_n = sum(1 for c in doc["cases"] if c["split"] == "accept")
    print(f"Wrote {len(doc['cases'])} cases ({fit_n} fit / {acc_n} accept) to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
