"""Parser and sanitizer for pianist reservation context and booth candidates."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Mapping, Sequence

from .contracts import (
    BoothCandidate,
    ContextDiagnostics,
    ContextValidationError,
    MAKER_ALIASES,
    NON_PIANO_ANOMALY_TOKENS,
    PEDAL_LEVEL_MAP,
    PERIOD_ALIASES,
    PIANO_DOMAIN_TOKENS,
    PianistContext,
    TONE_FAMILY_BY_MAKER,
    VALID_MAKERS,
    VALID_PERIODS,
)

_TOKEN_SPLIT_RE = re.compile(r"[\s,;/|()\[\]{}]+")
_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def _clean_text(raw: Any) -> str:
    """Apply NFKC normalization and strip BOM and Unicode format characters."""
    text = str(raw if raw is not None else "")
    text = unicodedata.normalize("NFKC", text)
    cleaned = "".join(ch for ch in text if ch != "\ufeff" and unicodedata.category(ch) != "Cf")
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_minute_mark(raw: Any, field_name: str) -> int:
    """Convert integer minutes or HH:MM strings into [0, 1440] minute integers."""
    if isinstance(raw, bool):
        raise ContextValidationError("INVALID_TIME_WINDOW", f"{field_name} cannot be boolean")
    if isinstance(raw, (int, float)):
        val = int(raw)
        if val != raw or val < 0 or val > 1440:
            raise ContextValidationError("INVALID_TIME_WINDOW", f"{field_name} out of [0, 1440]: {raw}")
        return val
    text = _clean_text(raw)
    match = _HHMM_RE.match(text)
    if match:
        hour, minute = int(match.group(1)), int(match.group(2))
        if 0 <= hour <= 24 and 0 <= minute < 60 and (hour * 60 + minute) <= 1440:
            return hour * 60 + minute
    try:
        val = int(text)
    except ValueError as exc:
        raise ContextValidationError("INVALID_TIME_WINDOW", f"Invalid {field_name}: {raw}") from exc
    if val < 0 or val > 1440:
        raise ContextValidationError("INVALID_TIME_WINDOW", f"{field_name} out of [0, 1440]: {val}")
    return val


def _extract_tokens(text: str) -> list[str]:
    """Tokenize bilingual Chinese/English reservation strings cleanly."""
    lowered = _clean_text(text).lower()
    if not lowered:
        return []
    tokens = [tok for tok in _TOKEN_SPLIT_RE.split(lowered) if tok]
    # Also scan substrings for known CJK domain terms inside continuous phrases
    for term in PIANO_DOMAIN_TOKENS | NON_PIANO_ANOMALY_TOKENS:
        if any("\u4e00" <= ch <= "\u9fff" for ch in term) and term in lowered and term not in tokens:
            tokens.append(term)
    return tokens


class PianistContextParser:
    """Parses and validates pianist booking requests and booth feature dictionaries."""

    def parse_context(self, payload: Mapping[str, Any]) -> PianistContext:
        """Validate and normalize a raw pianist reservation dictionary."""
        if not isinstance(payload, Mapping):
            raise ContextValidationError("INVALID_PAYLOAD", "Request payload must be a JSON object")

        normalized_fields: list[str] = []
        warnings: list[str] = []

        request_id = _clean_text(payload.get("request_id", ""))
        if not request_id:
            raise ContextValidationError("MISSING_REQUEST_ID", "request_id is required and non-empty")

        raw_period = _clean_text(payload.get("repertoire_period", "")).lower()
        repertoire_period = PERIOD_ALIASES.get(raw_period, raw_period)
        if repertoire_period != raw_period:
            normalized_fields.append("repertoire_period")
        if repertoire_period not in VALID_PERIODS:
            warnings.append(f"unrecognized_period:{raw_period or 'empty'}")
            repertoire_period = "unknown"

        raw_maker = _clean_text(payload.get("preferred_maker", "any")).lower()
        preferred_maker = MAKER_ALIASES.get(raw_maker, raw_maker)
        if preferred_maker != raw_maker:
            normalized_fields.append("preferred_maker")
        if preferred_maker not in VALID_MAKERS and preferred_maker != "any":
            warnings.append(f"unrecognized_maker:{raw_maker}")
            preferred_maker = "unknown"

        pedal_sensitivity = self._parse_pedal(payload.get("pedal_sensitivity", 0.5), normalized_fields)
        target_rt60_sec = self._parse_rt60(payload, normalized_fields, warnings)
        min_isolation_stc = self._parse_isolation(payload.get("min_isolation_stc", 54.0), warnings)

        slot_start_min = _parse_minute_mark(payload.get("slot_start_min", 600), "slot_start_min")
        slot_end_min = _parse_minute_mark(payload.get("slot_end_min", 660), "slot_end_min")
        if slot_start_min >= slot_end_min:
            raise ContextValidationError(
                "INVALID_TIME_WINDOW",
                f"Half-open booking slot requires slot_start_min < slot_end_min ({slot_start_min} >= {slot_end_min})",
            )

        query_text = _clean_text(payload.get("query_text", ""))
        diagnostics = self._compute_diagnostics(
            repertoire_period=repertoire_period,
            preferred_maker=preferred_maker,
            query_text=query_text,
            normalized_fields=normalized_fields,
            warnings=warnings,
        )

        return PianistContext(
            request_id=request_id,
            repertoire_period=repertoire_period,
            pedal_sensitivity=pedal_sensitivity,
            preferred_maker=preferred_maker,
            target_rt60_sec=target_rt60_sec,
            min_isolation_stc=min_isolation_stc,
            slot_start_min=slot_start_min,
            slot_end_min=slot_end_min,
            query_text=query_text,
            diagnostics=diagnostics,
        )

    def parse_booths(self, items: Sequence[Mapping[str, Any]]) -> list[BoothCandidate]:
        """Parse and validate a list of raw piano booth candidate mappings."""
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            raise ContextValidationError("INVALID_BOOTHS", "booths must be a non-string list")
        result: list[BoothCandidate] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise ContextValidationError("INVALID_BOOTH_ITEM", f"Booth at index {idx} is not an object")
            booth_id = _clean_text(item.get("booth_id", ""))
            if not booth_id:
                raise ContextValidationError("MISSING_BOOTH_ID", f"Booth at index {idx} missing booth_id")
            if booth_id in seen_ids:
                raise ContextValidationError("DUPLICATE_BOOTH_ID", f"Duplicate booth_id: {booth_id}")
            seen_ids.add(booth_id)

            raw_maker = _clean_text(item.get("maker", "")).lower()
            maker = MAKER_ALIASES.get(raw_maker, raw_maker)
            if maker not in VALID_MAKERS:
                raise ContextValidationError("INVALID_MAKER", f"Unsupported maker '{raw_maker}' for {booth_id}")

            tone_family = _clean_text(item.get("tone_family", "")) or TONE_FAMILY_BY_MAKER[maker]
            raw_periods = item.get("supported_periods", ["classical", "romantic"])
            if not isinstance(raw_periods, Sequence) or isinstance(raw_periods, (str, bytes)):
                raise ContextValidationError("INVALID_PERIODS", f"supported_periods must be a list for {booth_id}")
            periods = tuple(
                PERIOD_ALIASES.get(_clean_text(p).lower(), _clean_text(p).lower())
                for p in raw_periods
                if _clean_text(p)
            )

            result.append(
                BoothCandidate(
                    booth_id=booth_id,
                    maker=maker,
                    tone_family=tone_family,
                    supported_periods=periods or ("classical", "romantic"),
                    key_downweight_g=self._parse_float(item.get("key_downweight_g", 52.0), "key_downweight_g"),
                    pitch_center_mhz=self._parse_float(item.get("pitch_center_mhz", 440000.0), "pitch_center_mhz"),
                    rt60_sec=self._parse_float(item.get("rt60_sec", 0.85), "rt60_sec"),
                    isolation_stc=self._parse_float(item.get("isolation_stc", 60.0), "isolation_stc"),
                    pedal_precision=max(0.0, min(1.0, self._parse_float(item.get("pedal_precision", 0.9), "pedal_precision"))),
                    hours_since_tuning=max(0.0, self._parse_float(item.get("hours_since_tuning", 24.0), "hours_since_tuning")),
                    hall_wing=_clean_text(item.get("hall_wing", "Main-Wing")) or "Main-Wing",
                    model=_clean_text(item.get("model", "Concert-Grand")) or "Concert-Grand",
                )
            )
        return result

    def _parse_pedal(self, raw: Any, normalized_fields: list[str]) -> float:
        if isinstance(raw, bool):
            raise ContextValidationError("INVALID_PEDAL", "pedal_sensitivity cannot be boolean")
        if isinstance(raw, (int, float)):
            return max(0.0, min(1.0, float(raw)))
        text = _clean_text(raw).lower()
        if text in PEDAL_LEVEL_MAP:
            normalized_fields.append("pedal_sensitivity")
            return PEDAL_LEVEL_MAP[text]
        val = self._parse_float(text, "pedal_sensitivity")
        return max(0.0, min(1.0, val))

    def _parse_rt60(
        self,
        payload: Mapping[str, Any],
        normalized_fields: list[str],
        warnings: list[str],
    ) -> float:
        if "target_rt60_ms" in payload and "target_rt60_sec" not in payload:
            ms_val = self._parse_float(payload["target_rt60_ms"], "target_rt60_ms")
            normalized_fields.append("target_rt60_ms->target_rt60_sec")
            sec_val = ms_val / 1000.0
        else:
            sec_val = self._parse_float(payload.get("target_rt60_sec", 0.90), "target_rt60_sec")
            if sec_val > 10.0:
                normalized_fields.append("target_rt60_sec_ms_inferred")
                sec_val = sec_val / 1000.0
        if sec_val < 0.35 or sec_val > 1.80:
            warnings.append(f"rt60_clamped:{sec_val:.3f}")
        return max(0.35, min(1.80, sec_val))

    def _parse_isolation(self, raw: Any, warnings: list[str]) -> float:
        stc = self._parse_float(raw, "min_isolation_stc")
        if stc < 40.0 or stc > 75.0:
            warnings.append(f"stc_clamped:{stc:.1f}")
        return max(40.0, min(75.0, stc))

    def _parse_float(self, raw: Any, field_name: str) -> float:
        if isinstance(raw, bool):
            raise ContextValidationError("INVALID_NUMBER", f"{field_name} cannot be boolean")
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ContextValidationError("INVALID_NUMBER", f"Invalid float for {field_name}: {raw}") from exc
        if val != val or val in (float("inf"), float("-inf")):
            raise ContextValidationError("INVALID_NUMBER", f"Non-finite float for {field_name}: {raw}")
        return val

    def _compute_diagnostics(
        self,
        *,
        repertoire_period: str,
        preferred_maker: str,
        query_text: str,
        normalized_fields: list[str],
        warnings: list[str],
    ) -> ContextDiagnostics:
        tokens = _extract_tokens(query_text)
        domain_hits = sum(1 for tok in tokens if tok in PIANO_DOMAIN_TOKENS)
        anomaly_hits = sum(1 for tok in tokens if tok in NON_PIANO_ANOMALY_TOKENS)

        structured_score = 0.0
        if repertoire_period in VALID_PERIODS:
            structured_score += 0.40
        if preferred_maker in VALID_MAKERS or preferred_maker == "any":
            structured_score += 0.30

        if tokens:
            text_ratio = domain_hits / max(1, len(tokens))
            coverage = max(0.0, min(1.0, structured_score + 0.30 * text_ratio - 0.45 * anomaly_hits))
        else:
            coverage = max(0.0, min(1.0, structured_score + (0.30 if structured_score >= 0.70 else 0.0)))

        return ContextDiagnostics(
            normalized_fields=tuple(normalized_fields),
            warnings=tuple(warnings),
            domain_hits=domain_hits,
            anomaly_hits=anomaly_hits,
            domain_coverage=round(coverage, 6),
        )
