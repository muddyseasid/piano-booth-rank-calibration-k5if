"""End-to-end integration, CLI, and HTTP API tests for piano_booth_rank."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from piano_booth_rank.booth_orchestrator import BoothOrchestrator, default_project_root
from piano_booth_rank.server import create_http_server


class TestEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.orch = BoothOrchestrator(
            db_path=self.tmp_dir / "e2e.sqlite3",
            ledger_export_path=self.tmp_dir / "e2e_ledger.json",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_end_to_end_pipeline_diversifies_filters_maintenance_and_records_ledger(self) -> None:
        result = self.orch.run_rank_pipeline(
            {
                "request_id": "REQ-E2E-01",
                "repertoire_period": "浪漫派",
                "pedal_sensitivity": "high",
                "preferred_maker": "施坦威",
                "target_rt60_sec": 1.0,
                "min_isolation_stc": 58.0,
                "slot_start_min": 550,
                "slot_end_min": 610,
                "query_text": "浪漫派 施坦威 音乐会大三角 延音踏板",
            }
        )
        self.assertFalse(result["ood_rejected"])
        self.assertTrue(result["quota_allocation"]["conserved"])
        excluded_ids = {item["booth_id"] for item in result["excluded_booths"]}
        self.assertIn("BOOTH-A01", excluded_ids)
        kept_ids = {item["booth_id"] for item in result["final_booths"]}
        self.assertNotIn("BOOTH-A01", kept_ids)

        ledger = self.orch.get_ledger_chain(export_atomic=True)
        self.assertTrue(ledger["verification"]["valid"])
        self.assertEqual(ledger["verification"]["total_entries"], 1)
        self.assertTrue(Path(ledger["export"]["export_path"]).is_file())

    def test_end_to_end_policy_publish_invalidates_all_three_caches(self) -> None:
        state_before = self.orch.get_policy_state()
        self.orch.run_rank_pipeline(
            {
                "request_id": "REQ-CACHE-WARM",
                "repertoire_period": "classical",
                "preferred_maker": "bosendorfer",
            }
        )
        self.assertGreater(self.orch.acoustics_ranker.cache_size, 0)

        new_pol = dict(state_before["payload"])
        new_pol["temperature"] = 1.65
        new_pol["tuner_decay_half_life_hours"] = 36.0
        pub = self.orch.publish_policy(
            new_pol,
            expected_version=state_before["active_version"],
            author="e2e_test",
        )
        state_after = self.orch.get_policy_state()
        self.assertEqual(state_after["active_version"], 2)
        self.assertEqual(state_after["downstream_caches"]["acoustics_ranker"]["config_hash"], pub["config_hash"])
        self.assertEqual(state_after["downstream_caches"]["tuner_window_rerank"]["config_hash"], pub["config_hash"])
        self.assertEqual(state_after["downstream_caches"]["booth_rank_ledger"]["config_hash"], pub["config_hash"])
        self.assertEqual(state_after["downstream_caches"]["acoustics_ranker"]["cache_size"], 0)

    def test_cli_demo_and_degraded_commands_succeed(self) -> None:
        root = default_project_root()
        for cmd in ("demo", "degraded"):
            proc = subprocess.run(
                [sys.executable, "-m", "piano_booth_rank.cli", cmd],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["mode"], cmd)

    def test_cli_eval_on_sample_cases_returns_bucket_counts(self) -> None:
        root = default_project_root()
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "piano_booth_rank.cli",
                "--db",
                str(self.tmp_dir / "cli_eval.sqlite3"),
                "eval",
                "--cases",
                str(root / "sample_data" / "piano_eval_cases.json"),
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["bucket_counts"]["empty_relevant_set"], 1)
        self.assertEqual(summary["bucket_counts"]["empty_predictions"], 1)
        self.assertEqual(summary["bucket_counts"]["all_negative_bucket"], 1)

    def test_http_server_healthz_routes_and_rank_diversify_tuner_endpoints(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, orchestrator=self.orch)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(health["status"], "ok")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                routes = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(routes["routes"]), 10)

            rank_body = json.dumps(
                {
                    "request_id": "REQ-HTTP-01",
                    "repertoire_period": "romantic",
                    "preferred_maker": "steinway",
                    "slot_start_min": 600,
                    "slot_end_min": 660,
                    "query_text": "romantic steinway concert grand",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/piano/rank",
                data=rank_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                ranked = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(ranked["ood_rejected"])
                self.assertTrue(ranked["quota_allocation"]["conserved"])

            div_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/piano/diversify",
                data=json.dumps({"candidates": ranked["ranked_booths"], "total_slots": 6}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(div_req, timeout=3) as resp:
                div_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(div_res["items"]), 6)

            tuner_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/piano/tuner-filter",
                data=json.dumps(
                    {
                        "request_id": "REQ-HTTP-FILT",
                        "slot_start_min": 550,
                        "slot_end_min": 580,
                        "candidates": ranked["diversified_booths"],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(tuner_req, timeout=3) as resp:
                tuner_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(tuner_res["excluded_booths"][0]["booth_id"], "BOOTH-A01")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_http_server_rejects_malformed_requests_with_400_and_stale_version_with_409(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, orchestrator=self.orch)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/piano/rank",
                data=b"{not-valid-json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(bad_req, timeout=3)
            self.assertEqual(err.exception.code, 400)
            err_body = json.loads(err.exception.read().decode("utf-8"))
            self.assertEqual(err_body["code"], "INVALID_JSON")

            state = self.orch.get_policy_state()
            stale_pub = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/policy/publish",
                data=json.dumps({"expected_version": 999, "policy": state["payload"]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as conflict_err:
                urllib.request.urlopen(stale_pub, timeout=3)
            self.assertEqual(conflict_err.exception.code, 409)
            conflict_body = json.loads(conflict_err.exception.read().decode("utf-8"))
            self.assertEqual(conflict_body["code"], "STALE_POLICY_VERSION")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_http_server_policy_eval_and_ledger_endpoints(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, orchestrator=self.orch)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/policy/state", timeout=3) as resp:
                state = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(state["active_version"], 1)

            pol2 = dict(state["payload"])
            pol2["temperature"] = 1.5
            pub_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/policy/publish",
                data=json.dumps({"expected_version": 1, "policy": pol2}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(pub_req, timeout=3) as resp:
                pub_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(pub_res["version"], 2)

            rb_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/policy/rollback",
                data=json.dumps({"expected_version": 2, "target_version": 1}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(rb_req, timeout=3) as resp:
                rb_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(rb_res["version"], 3)

            eval_doc = json.loads(
                (default_project_root() / "sample_data" / "piano_eval_cases.json").read_text(encoding="utf-8")
            )
            eval_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/eval/suite",
                data=json.dumps(eval_doc).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(eval_req, timeout=3) as resp:
                eval_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(eval_res["bucket_counts"]["total_cases"], 5)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ledger/chain?export=1", timeout=3) as resp:
                ledger = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(ledger["verification"]["valid"])
                self.assertEqual(ledger["verification"]["total_entries"], 2)
                self.assertTrue(Path(ledger["export"]["export_path"]).is_file())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_batch_invariance_orchestrator_check_passes_for_sample_dirty_requests(self) -> None:
        root = default_project_root()
        dirty = json.loads((root / "sample_data" / "pianist_candidates_dirty.json").read_text(encoding="utf-8"))
        sc1 = dirty["scenarios"][0]
        res = self.orch.check_batch_invariance(
            [
                sc1["request"],
                {**sc1["request"], "request_id": "REQ-DIRTY-B"},
                {**sc1["request"], "request_id": "REQ-DIRTY-C", "slot_start_min": 780, "slot_end_min": 840},
            ],
            booths_raw=sc1["booths"],
        )
        self.assertTrue(res["invariant_within_1e_6"])
        self.assertLess(res["max_abs_diff"], 1e-6)


if __name__ == "__main__":
    unittest.main()
