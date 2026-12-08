"""Standard-library ThreadingHTTPServer JSON API for piano_booth_rank."""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from piano_booth_rank.booth_orchestrator import BoothOrchestrator
from piano_booth_rank.conservatory_vault import PolicyValidationError, StalePolicyVersionError
from piano_booth_rank.pianist_ctx_prep import ContextValidationError

ROUTE_CATALOG = [
    {"method": "GET", "path": "/healthz", "description": "Service health and active policy fingerprint"},
    {"method": "GET", "path": "/routes", "description": "Available HTTP JSON endpoints"},
    {"method": "POST", "path": "/api/piano/rank", "description": "Parse context, Welford norm, LogSumExp rank, OOD gate"},
    {"method": "POST", "path": "/api/piano/diversify", "description": "Sliding-window tone diversity and quota mixer"},
    {"method": "POST", "path": "/api/piano/tuner-filter", "description": "Half-open tuner maintenance filter and decay rerank"},
    {"method": "GET", "path": "/api/policy/state", "description": "Active policy version, history, and cache status"},
    {"method": "POST", "path": "/api/policy/publish", "description": "Optimistic-locked policy publish and cache invalidation"},
    {"method": "POST", "path": "/api/policy/rollback", "description": "Optimistic-locked policy rollback and cache invalidation"},
    {"method": "POST", "path": "/api/eval/suite", "description": "Offline NDCG@k, MRR, and maker diversity evaluation"},
    {"method": "GET", "path": "/api/ledger/chain", "description": "Hash-chained booth ledger and optional atomic export"},
]


class BadRequestError(ValueError):
    """Raised when an HTTP request has malformed JSON or missing/invalid parameters."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def create_handler_class(orchestrator: BoothOrchestrator) -> type[BaseHTTPRequestHandler]:
    """Bind a ThreadingHTTPServer request handler class to a BoothOrchestrator instance."""

    class PianoBoothHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            try:
                if path == "/healthz":
                    active = orchestrator.vault.get_active_policy()
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "service": "piano_booth_rank",
                            "active_version": active.version,
                            "config_hash": active.config_hash,
                        },
                    )
                    return
                if path == "/routes":
                    self._send_json(200, {"service": "piano_booth_rank", "routes": ROUTE_CATALOG})
                    return
                if path == "/api/policy/state":
                    self._send_json(200, orchestrator.get_policy_state())
                    return
                if path == "/api/ledger/chain":
                    export_flag = query.get("export", ["0"])[0] in ("1", "true", "yes")
                    self._send_json(200, orchestrator.get_ledger_chain(export_atomic=export_flag))
                    return
                self._send_json(404, {"error": f"Unknown GET route: {path}", "code": "NOT_FOUND"})
            except Exception as exc:  # pragma: no cover - defensive fallback
                self._send_json(500, {"error": str(exc), "code": "INTERNAL_ERROR"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_object()
                if path == "/api/piano/rank":
                    req_obj = body.get("request", body)
                    booths_raw = body.get("booths")
                    record_ledger = bool(body.get("record_ledger", True))
                    result = orchestrator.run_rank_pipeline(
                        req_obj,
                        booths_raw=booths_raw,
                        record_ledger=record_ledger,
                    )
                    self._send_json(200, result)
                    return

                if path == "/api/piano/diversify":
                    candidates = body.get("candidates")
                    if not isinstance(candidates, list):
                        raise BadRequestError("INVALID_CANDIDATES", "candidates must be a JSON array")
                    result = orchestrator.diversify_candidates(
                        candidates,
                        total_slots=body.get("total_slots"),
                        target_ratios=body.get("target_ratios"),
                        window_size=body.get("window_size"),
                        max_same_maker_per_window=body.get("max_same_maker_per_window"),
                    )
                    self._send_json(200, result)
                    return

                if path == "/api/piano/tuner-filter":
                    candidates = body.get("candidates")
                    if not isinstance(candidates, list):
                        raise BadRequestError("INVALID_CANDIDATES", "candidates must be a JSON array")
                    request_id = str(body.get("request_id", "REQ-HTTP-FILTER"))
                    slot_start_min = self._require_int(body, "slot_start_min")
                    slot_end_min = self._require_int(body, "slot_end_min")
                    result = orchestrator.filter_tuner_windows(
                        request_id=request_id,
                        slot_start_min=slot_start_min,
                        slot_end_min=slot_end_min,
                        candidates=candidates,
                        override_windows=body.get("maintenance_windows"),
                    )
                    self._send_json(200, result)
                    return

                if path == "/api/policy/publish":
                    expected_version = self._require_int(body, "expected_version")
                    policy_payload = body.get("policy")
                    if not isinstance(policy_payload, dict):
                        raise BadRequestError("MISSING_POLICY", "policy must be a JSON object")
                    author = str(body.get("author", "http_api"))
                    result = orchestrator.publish_policy(
                        policy_payload,
                        expected_version=expected_version,
                        author=author,
                    )
                    self._send_json(200, result)
                    return

                if path == "/api/policy/rollback":
                    expected_version = self._require_int(body, "expected_version")
                    target_version = self._require_int(body, "target_version")
                    author = str(body.get("author", "http_api"))
                    result = orchestrator.rollback_policy(
                        target_version=target_version,
                        expected_version=expected_version,
                        author=author,
                    )
                    self._send_json(200, result)
                    return

                if path == "/api/eval/suite":
                    cases = body.get("cases")
                    if not isinstance(cases, list):
                        raise BadRequestError("INVALID_CASES", "cases must be a JSON array")
                    k_val = int(body.get("k", 3))
                    result = orchestrator.run_eval_suite(cases, k=k_val)
                    self._send_json(200, result)
                    return

                self._send_json(404, {"error": f"Unknown POST route: {path}", "code": "NOT_FOUND"})
            except (BadRequestError, ContextValidationError, PolicyValidationError, ValueError, TypeError) as exc:
                code = getattr(exc, "code", "BAD_REQUEST")
                self._send_json(400, {"error": str(exc), "code": code})
            except StalePolicyVersionError as exc:
                self._send_json(
                    409,
                    {
                        "error": str(exc),
                        "code": exc.code,
                        "expected_version": exc.expected_version,
                        "active_version": exc.active_version,
                    },
                )
            except Exception as exc:  # pragma: no cover - defensive fallback
                self._send_json(500, {"error": str(exc), "code": "INTERNAL_ERROR"})

        def _read_json_object(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise BadRequestError("MISSING_BODY", "Content-Length header is required")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise BadRequestError("INVALID_CONTENT_LENGTH", "Invalid Content-Length header") from exc
            if length <= 0:
                raise BadRequestError("EMPTY_BODY", "Request body cannot be empty")
            raw_bytes = self.rfile.read(length)
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BadRequestError("INVALID_JSON", f"Malformed JSON payload: {exc}") from exc
            if not isinstance(parsed, dict):
                raise BadRequestError("INVALID_JSON_OBJECT", "JSON payload root must be an object")
            return parsed

        @staticmethod
        def _require_int(payload: dict[str, Any], key: str) -> int:
            if key not in payload:
                raise BadRequestError("MISSING_FIELD", f"Missing required integer field: {key}")
            val = payload[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise BadRequestError("INVALID_INTEGER", f"Field {key} must be an integer")
            return val

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return PianoBoothHandler


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    orchestrator: BoothOrchestrator | None = None,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer bound to the provided BoothOrchestrator."""
    orch = orchestrator or BoothOrchestrator()
    handler_cls = create_handler_class(orch)
    return ThreadingHTTPServer((host, int(port)), handler_cls)


def main() -> None:
    parser = argparse.ArgumentParser(description="piano_booth_rank HTTP API server")
    parser.add_argument("--host", default=os.environ.get("PIANO_HTTP_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PIANO_HTTP_PORT", "8000")))
    parser.add_argument("--db", help="Optional SQLite database path")
    args = parser.parse_args()

    orch = BoothOrchestrator(db_path=args.db)
    server = create_http_server(host=args.host, port=args.port, orchestrator=orch)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
