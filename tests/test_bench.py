import json
import subprocess
import sys
import unittest

from inference_black_box.bench import peak_queued_age_by_tenant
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


if __name__ == "__main__":
    unittest.main()
