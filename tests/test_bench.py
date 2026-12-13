import json
import subprocess
import sys
import unittest

from inference_black_box.bench import audit_tenant_gates, peak_queued_age_by_tenant
from inference_black_box.replay import Event, Request


class QueueAgingBenchTests(unittest.TestCase):
    def test_peak_includes_expirations_and_keeps_retry_ingress_age(self):
        requests = (Request("retry", "standard", 1, 100, 20, 20),
                    Request("expire", "standard", 2, 24, 20, 20),
                    Request("reject", "premium", 3, 10, 20, 20))
        events = (
            Event(1, 1, "admitted", "retry"), Event(2, 2, "admitted", "expire"),
            Event(3, 3, "rejected", "reject"), Event(4, 4, "started", "retry"),
            Event(5, 10, "requeued", "retry"), Event(6, 20, "expired", "expire"),
            Event(7, 40, "started", "retry"),
        )
        peak = lambda cutoff: peak_queued_age_by_tenant(requests, events, cutoff)
        self.assertEqual(peak(20), {"standard": 19, "premium": None})
        self.assertEqual(peak(40), {"standard": 39, "premium": None})
        self.assertEqual(peak(90), peak(40))  # Drained queue retains the historical peak.

    def test_cli_keeps_fifo_control_and_exposes_tenant_tradeoff(self):
        cmd = [sys.executable, "-m", "inference_black_box.bench", "--scenario", "worker_loss",
               "--seeds", "50", "--estimate-bps", "10000", "--aging-ms"]
        default, disabled = json.loads(subprocess.check_output(cmd + ["240", "2801"]))
        a, b = (x["offered_population_totals"] for x in (default, disabled))
        self.assertEqual(a["fifo"], b["fifo"])
        self.assertEqual(a["deadline"]["offered"], b["deadline"]["offered"])
        self.assertEqual(a["deadline"]["standard_on_time"] - b["deadline"]["standard_on_time"], 30)
        self.assertEqual(a["deadline"]["premium_on_time"] - b["deadline"]["premium_on_time"], -58)
        field = "peak_queued_ingress_age_ms_by_policy_and_tenant"
        self.assertEqual([x[field]["deadline"]["standard"] for x in (default, disabled)], [443, 468])
        invalid = subprocess.run(cmd + ["-1"], capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("nonnegative", invalid.stderr)

    def test_release_gate_exact_boundary_and_missing_evidence(self):
        report = {
            "offered_population_totals": {
                "deadline": {"standard_offered": 3, "standard_on_time": 2},
            },
            "peak_queued_ingress_age_ms_by_policy_and_tenant": {
                "deadline": {"standard": 450},
            },
        }
        gate = lambda minimum: audit_tenant_gates(report, {"standard": (minimum, 450)})
        self.assertTrue(gate(6666)["pass"])
        self.assertFalse(gate(6667)["pass"])
        report["peak_queued_ingress_age_ms_by_policy_and_tenant"]["deadline"]["standard"] = None
        self.assertFalse(gate(0)["tenants"]["standard"]["queue_age_pass"])
        report["offered_population_totals"]["deadline"] = {"standard_offered": 0, "standard_on_time": 0}
        self.assertFalse(gate(0)["tenants"]["standard"]["on_time_pass"])

    def test_release_gate_cli_reports_all_candidates_and_uses_exit_status(self):
        cmd = [sys.executable, "-m", "inference_black_box.bench", "--scenario", "worker_loss",
               "--seeds", "50", "--estimate-bps", "10000",
               "--tenant-gate", "standard:5800:450", "--tenant-gate", "premium:5100:250"]
        switch = ["--require-pass", "--aging-ms"]
        result = subprocess.run(cmd + switch + ["0", "240", "2801"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        reports = [r["tenant_release_gate"] for r in json.loads(result.stdout)]
        self.assertEqual([r["pass"] for r in reports], [False, True, False])
        self.assertFalse(reports[0]["tenants"]["premium"]["on_time_pass"])
        self.assertFalse(reports[2]["tenants"]["standard"]["queue_age_pass"])
        result = subprocess.run(cmd + switch + ["240"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertTrue(json.loads(result.stdout)[0]["tenant_release_gate"]["pass"])
        duplicate = subprocess.run(cmd[:-1] + ["standard:5800:450"], capture_output=True, text=True)
        self.assertEqual(duplicate.returncode, 2)
        self.assertIn("exactly one --tenant-gate per tenant", duplicate.stderr)


if __name__ == "__main__":
    unittest.main()
