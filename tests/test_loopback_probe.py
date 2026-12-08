import unittest

from inference_black_box.loopback_probe import exercise, fixture_server, probe


class LoopbackProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exercise()
        cls.requests = cls.result["requests"]

    def test_completed_and_rejected_share_the_offer_denominator(self):
        self.assertEqual(self.result["summary"]["offered"], 6)
        self.assertEqual(self.requests["ok"]["status"], "completed")
        self.assertIsNotNone(self.requests["ok"]["completion_ms"])
        self.assertEqual(self.requests["busy"]["status"], "rejected")
        self.assertIsNone(self.requests["busy"]["first_visible_ms"])
        self.assertEqual(sum(self.result["summary"]["deadline_outcomes"].values()), 6)

    def test_clean_http_eof_does_not_supply_a_protocol_stop(self):
        clean = self.requests["clean-eof"]
        self.assertEqual(clean["status"], "incomplete")
        self.assertIsNotNone(clean["first_visible_ms"])
        self.assertIsNone(clean["completion_ms"])

    def test_short_http_body_invalidates_even_an_observed_stop(self):
        for name in ("short-body", "short-after-stop"):
            with self.subTest(name=name):
                cut = self.requests[name]
                self.assertEqual(cut["status"], "transport_error")
                self.assertIsNotNone(cut["first_visible_ms"])
                self.assertIsNone(cut["completion_ms"])

    def test_provider_error_is_not_a_transport_error(self):
        result = self.requests["provider-error"]
        self.assertEqual(result["status"], "provider_error")
        self.assertIsNotNone(result["first_visible_ms"])
        self.assertIsNone(result["completion_ms"])

    def test_unexpected_http_status_fails_closed(self):
        with fixture_server() as port:
            result = probe(port, "/unknown")
        self.assertEqual(result.status, "protocol_error")
        self.assertIsNone(result.first_visible_ms)
