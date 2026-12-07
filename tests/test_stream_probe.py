import unittest

from inference_black_box.stream_probe import Trace, adapt, compare, frame, score


class StreamProbeTests(unittest.TestCase):
    def test_chunk_boundaries_utf8_crlf_and_multiline(self):
        wire = b'\xef\xbb\xbf: note\r\ndata: {"kind":"text",\r\ndata: "text":"caf\xc3\xa9"}\r\n\r\n'
        done = frame("done", reason="stop")
        for split in range(1, len(wire)):
            with self.subTest(split=split):
                out = adapt(Trace(10, ((20, wire[:split]), (30, wire[split:]), (40, done))))
                self.assertEqual(out.first_visible_ms, 10 if wire[:split].endswith(b"\r\n\r") else 20)
                self.assertEqual(out.completion_ms, 30)

    def test_invalid_utf8_after_valid_frame_preserves_visible_evidence(self):
        token = frame("text", text="v")
        for wire in (token + b"data: \xff", token + b"data: \xc3"):
            out = adapt(Trace(0, ((20, wire),)))
            self.assertEqual((out.status, out.first_visible_ms), ("protocol_error", 20))

    def test_bare_cr_and_lf_boundaries(self):
        for newline in (b"\r", b"\n"):
            wire = frame("text", text="v") + frame("done", reason="stop")
            self.assertEqual(adapt(Trace(0, ((20, wire.replace(b"\n", newline)),))).status,
                             "completed")

    def test_metadata_and_empty_delta_are_not_text(self):
        out = adapt(Trace(0, ((10, frame("metadata")), (20, frame("text", text="")),
                              (25, frame("reasoning", text="internal")),
                              (70, frame("text", text="visible")))))
        self.assertEqual((out.first_text_ms, out.first_visible_ms), (25, 70))
        self.assertEqual(out.status, "incomplete")

    def test_open_frame_at_eof_never_dispatches(self):
        token = frame("text", text="visible")
        done = frame("done", reason="stop")
        out = adapt(Trace(0, ((20, token), (40, done[:-1]))))
        self.assertEqual((out.status, out.completion_ms), ("incomplete", None))

    def test_terminal_outcomes_do_not_count_as_complete(self):
        token = frame("text", text="visible")
        cases = {
            frame("done", reason="length"): "truncated",
            frame("error"): "provider_error",
            "cancelled": "cancelled",
            "transport_error": "transport_error",
            b"data: {broken}\n\n": "protocol_error",
            b"data: \xff\n\n": "protocol_error",
            b"data: " + b"x" * 65536 + b"\n\n": "protocol_error",
        }
        for terminal, expected in cases.items():
            with self.subTest(expected=expected):
                out = adapt(Trace(0, ((85, token), (90, terminal))))
                self.assertEqual((out.status, out.first_visible_ms, out.completion_ms),
                                 (expected, 85, None))
                self.assertEqual(score([out], 150, 300)["joint_on_time"], 0)

    def test_empty_success_and_reject_remain_offered(self):
        empty = adapt(Trace(0, ((30, frame("done", reason="stop")),)))
        reject = adapt(Trace(0, ((30, "rejected"),)))
        self.assertEqual((empty.status, reject.status), ("empty", "rejected"))
        scored = score([empty, reject], 150, 300)
        self.assertEqual(scored["offered"], 2)
        self.assertEqual(scored["joint_on_time"], 0)
        self.assertEqual(scored["deadline_outcomes"]["no_visible"], 2)
        self.assertEqual(scored["terminal_statuses"], {"empty": 1, "rejected": 1})
        for metric in ("first_text_p95", "first_visible_p95"):
            self.assertEqual(scored[metric], {"ms": None, "n": 0})

    def test_misses_partition_offered_load_without_counting_failed_streams_as_late(self):
        token = frame("text", text="visible")
        done = frame("done", reason="stop")
        cases = [
            ((150, token), (300, done)),
            ((151, token), (300, done)),
            ((150, token), (301, done)),
            ((151, token), (301, done)),
            ((151, token), (301, "transport_error")),
            ((40, frame("reasoning", text="hidden")), (80, frame("error"))),
        ]
        offers = [adapt(Trace(0, events)) for events in cases]
        scored = score(offers, 150, 300)
        self.assertEqual(scored["deadline_outcomes"], {
            "on_time": 1, "no_visible": 1, "no_completion": 1,
            "visible_late": 1, "completion_late": 1, "both_late": 1,
        })
        self.assertEqual(sum(scored["deadline_outcomes"].values()), scored["offered"])
        self.assertEqual(scored["terminal_statuses"],
                         {"completed": 4, "transport_error": 1, "provider_error": 1})
        self.assertEqual(scored["joint_on_time"], 1)
        self.assertEqual(score([], 150, 300)["terminal_statuses"], {})

    def test_deadlines_inclusive_and_offer_clock_does_not_reset(self):
        out = adapt(Trace(20, ((170, frame("text", text="visible")),
                               (320, frame("done", reason="stop")))))
        self.assertEqual(score([out], 150, 300)["joint_on_time"], 1)
        self.assertEqual(score([out], 149, 300)["joint_on_time"], 0)
        self.assertEqual(score([out], 150, 299)["joint_on_time"], 0)

    def test_bad_recording_clock_rejected(self):
        with self.assertRaises(ValueError):
            adapt(Trace(50, ((55, frame("metadata")), (54, "rejected"))))

    def test_fixed_offers_reverse_signal_ranking(self):
        result = compare()
        a, b = (result[key]["score"] for key in ("early_hidden", "earlier_visible"))
        self.assertEqual((a["offered"], b["offered"]), (4, 4))
        self.assertEqual((a["first_text_p95"], b["first_text_p95"]),
                         ({"ms": 110, "n": 3}, {"ms": 150, "n": 4}))
        self.assertEqual((a["first_visible_p95"], b["first_visible_p95"]),
                         ({"ms": 210, "n": 3}, {"ms": 150, "n": 4}))
        self.assertEqual((a["joint_on_time"], b["joint_on_time"]), (1, 3))
        self.assertEqual(a["deadline_outcomes"]["visible_late"], 2)
        self.assertEqual(a["deadline_outcomes"]["no_visible"], 1)
        self.assertEqual(b["deadline_outcomes"]["completion_late"], 1)
        self.assertEqual(result["failure_control"]["status"], "provider_error")
