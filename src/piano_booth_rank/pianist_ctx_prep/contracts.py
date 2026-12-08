"""Data contracts and domain vocabularies for pianist reservation context."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

VALID_PERIODS: frozenset[str] = frozenset({
    "baroque",
    "classical",
    "romantic",
    "impressionist",
    "contemporary",
})

VALID_MAKERS: frozenset[str] = frozenset({
    "steinway",
    "bosendorfer",
    "yamaha",
    "fazioli",
})

TONE_FAMILY_BY_MAKER: dict[str, str] = {
    "steinway": "warm_orchestral",
    "bosendorfer": "viennese_dark",
    "yamaha": "bright_articulate",
    "fazioli": "crystalline_dynamic",
}

PERIOD_ALIASES: dict[str, str] = {
    "baroque": "baroque",
    "巴洛克": "baroque",
    "巴洛克时期": "baroque",
    "bach": "baroque",
    "classical": "classical",
    "古典": "classical",
    "古典派": "classical",
    "古典主义": "classical",
    "mozart": "classical",
    "beethoven": "classical",
    "romantic": "romantic",
    "浪漫": "romantic",
    "浪漫派": "romantic",
    "浪漫主义": "romantic",
    "chopin": "romantic",
    "liszt": "romantic",
    "impressionist": "impressionist",
    "印象": "impressionist",
    "印象派": "impressionist",
    "debussy": "impressionist",
    "ravel": "impressionist",
    "contemporary": "contemporary",
    "现代": "contemporary",
    "当代": "contemporary",
    "现代派": "contemporary",
}

MAKER_ALIASES: dict[str, str] = {
    "steinway": "steinway",
    "steinway & sons": "steinway",
    "施坦威": "steinway",
    "bosendorfer": "bosendorfer",
    "bösendorfer": "bosendorfer",
    "贝森朵夫": "bosendorfer",
    "yamaha": "yamaha",
    "雅马哈": "yamaha",
    "fazioli": "fazioli",
    "法齐奥里": "fazioli",
    "any": "any",
    "不限": "any",
    "任意": "any",
}

PEDAL_LEVEL_MAP: dict[str, float] = {
    "low": 0.25,
    "低": 0.25,
    "light": 0.30,
    "medium": 0.55,
    "mid": 0.55,
    "中": 0.55,
    "high": 0.88,
    "高": 0.88,
    "strict": 0.95,
    "细腻": 0.90,
}

PIANO_DOMAIN_TOKENS: frozenset[str] = frozenset({
    "piano", "grand", "steinway", "bosendorfer", "yamaha", "fazioli",
    "pedal", "sostenuto", "una", "corda", "damper", "rt60", "reverb",
    "voicing", "tuning", "acoustic", "baroque", "classical", "romantic",
    "impressionist", "contemporary", "concert", "recital", "booth",
    "钢琴", "三角", "三角钢琴", "施坦威", "贝森朵夫", "雅马哈", "法齐奥里",
    "踏板", "延音", "弱音", "混响", "隔音", "整音", "调律", "练琴房",
    "巴洛克", "古典", "浪漫", "印象", "现代", "音乐会", "曲目",
})

NON_PIANO_ANOMALY_TOKENS: frozenset[str] = frozenset({
    "diesel", "welder", "generator", "forklift", "compressor", "boiler",
    "柴油", "发电机", "焊机", "锅炉", "空压机", "叉车", "无需钢琴",
})


class ContextValidationError(ValueError):
    """Raised when a pianist reservation payload violates structural contracts."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ContextDiagnostics:
    """Sanitization and domain-coverage metadata produced during context prep."""

    normalized_fields: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()
    domain_hits: int = 0
    anomaly_hits: int = 0
    domain_coverage: float = 1.0


@dataclass(frozen=True)
class PianistContext:
    """Normalized pianist reservation intent and acoustic constraints."""

    request_id: str
    repertoire_period: str
    pedal_sensitivity: float
    preferred_maker: str
    target_rt60_sec: float
    min_isolation_stc: float
    slot_start_min: int
    slot_end_min: int
    query_text: str = ""
    diagnostics: ContextDiagnostics = field(default_factory=ContextDiagnostics)


@dataclass(frozen=True)
class BoothCandidate:
    """Normalized grand piano booth candidate record."""

    booth_id: str
    maker: str
    tone_family: str
    supported_periods: Tuple[str, ...]
    key_downweight_g: float
    pitch_center_mhz: float
    rt60_sec: float
    isolation_stc: float
    pedal_precision: float
    hours_since_tuning: float
    hall_wing: str = "Main-Wing"
    model: str = "Concert-Grand"
