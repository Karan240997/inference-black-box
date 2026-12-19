from dataclasses import replace
import random
import unittest

from inference_black_box.replay import Event, Request, Scenario, export, make_scenario, nearest_rank, run, snapshot


def request(id, tenant="standard", at=0, deadline=200, prefill=30, decode=30):
    return Request(id, tenant, at, deadline, prefill, decode)


class ReplayTests(unittest.TestCase):
    def test_p95_and_offered_denominator_are_different_populations(self):
        requests = tuple(request(i, "premium" if i.startswith("p") else "standard") for i in ("p1", "p2", "s1", "s2"))

        def fixture(reject, tokens):
            events = []
            for r in requests:
                events += [Event(1, 0, "offered", r.id), Event(1, 0, "rejected" if r.id in reject else "admitted", r.id)]
            for worker, (rid, token_ms) in enumerate(tokens.items()):
                events += [Event(1, 0, "started", rid, worker, 1), Event(1, token_ms, "first_token", rid, worker, 1)]
            return [replace(e, seq=i) for i, e in enumerate(sorted(events, key=lambda e: e.time_ms), 1)]

        a = snapshot(requests, fixture({"s1", "s2"}, {"p1": 100, "p2": 150}), 250)
        b = snapshot(requests, fixture(set(), {"p1": 110, "p2": 170, "s1": 190}), 250)
        self.assertEqual([a["metrics"][k] for k in ("p95_ttft_ms", "with_token", "on_time", "offered")], [150, 2, 2, 4])
        self.assertEqual([b["metrics"][k] for k in ("p95_ttft_ms", "with_token", "on_time", "offered")], [190, 3, 3, 4])
        self.assertEqual([a["tenants"]["standard"][k] for k in ("on_time", "offered")], [0, 2])
        self.assertEqual([b["tenants"]["standard"][k] for k in ("on_time", "offered", "oldest_queue_age_ms")], [1, 2, 250])

    def test_replay_is_arrival_order_independent_and_idempotent(self):
        s = make_scenario("worker_loss")
        orig = run(s, "fifo")
        copies = list(orig + orig)
        random.Random(3).shuffle(copies)
        self.assertEqual(snapshot(s.requests, orig, s.cutoff_ms), snapshot(s.requests, copies, s.cutoff_ms))

    def test_conflicting_identity_refuses_snapshot_even_if_late(self):
        s = make_scenario("baseline")
        orig = run(s, "fifo")
        with self.assertRaisesRegex(ValueError, "identity collision"):
            snapshot(s.requests, orig + (replace(orig[0], time_ms=3000),), 0)

    def test_reversed_receipts_allow_sparse_sequences_and_same_time_ties(self):
        s = Scenario("one", "One", 0, 100, 1, 1, (request("s"),))
        events = run(s, "fifo")
        sparse = tuple(replace(event, seq=event.seq * 10) for event in events)
        self.assertEqual(
            snapshot(s.requests, events, 30),
            snapshot(s.requests, tuple(reversed(sparse)) + sparse[:1], 30),
        )

    def test_nonmonotonic_producer_clock_rejects_even_beyond_cutoff(self):
        s = Scenario("one", "One", 0, 100, 1, 1, (request("s"),))
        offer, admit, start, token, done = run(s, "fifo")
        # Timestamp sorting alone would hide a backwards clock in producer order.
        invalid = (offer, admit, replace(start, seq=token.seq), replace(token, seq=start.seq), done)
        for cutoff in (0, 30, 100):
            with self.subTest(cutoff=cutoff):
                with self.assertRaisesRegex(ValueError, "event time regressed at sequence 4 after 3"):
                    snapshot(s.requests, invalid, cutoff)

    def test_cutoff_does_not_import_future_tokens(self):
        s = Scenario("one", "One", 0, 100, 1, 1, (request("s"),))
        events = run(s, "fifo")
        early, exact = (snapshot(s.requests, events, time)["metrics"] for time in (29, 30))
        self.assertEqual(early["with_token"], 0)
        self.assertIsNone(early["p95_ttft_ms"])
        self.assertEqual(exact["p95_ttft_ms"], 30)

    def test_outage_before_first_token_retries_and_ignores_stale_emissions(self):
        s = Scenario("retry", "Retry", 0, 100, 2, 3, (request("s"),), ((0, 10, 80),))
        events = run(s, "fifo")
        row, = snapshot(s.requests, events, s.cutoff_ms)["requests"]
        self.assertEqual((row["attempts"], row["first_token_ms"], row["completed_ms"]), (2, 40, 70))
        self.assertEqual([(e.attempt, e.worker) for e in events if e.kind == "first_token"], [(2, 1)])

    def test_outage_after_first_token_does_not_retry_stream(self):
        s = Scenario("failed", "Failed", 0, 100, 2, 3, (request("s"),), ((0, 35, 80),))
        data = snapshot(s.requests, run(s, "fifo"), s.cutoff_ms)
        row, = data["requests"]
        self.assertEqual((row["attempts"], row["status"], row["reason"]), (1, "failed", "lost_after_first_token"))
        self.assertEqual((data["metrics"]["on_time"], data["metrics"]["failed"]), (1, 1))

    def test_deadline_boundary_inclusive_at_first_token(self):
        s = Scenario("boundary", "Boundary", 0, 50, 2, 3, (request("exact", deadline=30), request("miss", deadline=29)))
        d = snapshot(s.requests, run(s, "deadline"), s.cutoff_ms)
        self.assertEqual((d["metrics"]["on_time"], d["metrics"]["rejected"]), (1, 1))

    def test_estimator_error_changes_admission_not_actual_token_time(self):
        s = Scenario("bias", "Bias", 0, 100, 1, 3, (request("x", deadline=25),))
        low = snapshot(s.requests, run(s, "deadline", estimate_bps=7_000), s.cutoff_ms)
        self.assertEqual((low["metrics"]["on_time"], low["metrics"]["with_token"], low["metrics"]["p95_ttft_ms"]), (0, 1, 30))
        s = replace(s, requests=(request("x", deadline=35),))
        high = snapshot(s.requests, run(s, "deadline", estimate_bps=13_000), s.cutoff_ms)
        actual = snapshot(s.requests, run(s, "deadline"), s.cutoff_ms)
        self.assertEqual((high["metrics"]["rejected"], actual["metrics"]["on_time"]), (1, 1))

    def test_aging_queue_promotes_older_tenant(self):
        s = Scenario(
            "aging", "Aging", 0, 100, 1, 3,
            (request("initial", at=0, prefill=15, decode=45),
             request("old", at=5, deadline=200),
             request("urgent", at=50, deadline=95)),
            aging_ms=50,
        )
        for age, chosen in [(50, "old"), (1000, "urgent")]:
            e = run(replace(s, aging_ms=age), "deadline")
            self.assertEqual(next(x.request_id for x in e if x.kind == "started" and x.time_ms == 60), chosen)

    def test_accounting_and_queue_cap_for_multiple_seeds(self):
        for seed in range(10):
            for s in export(seed)["scenarios"]:
                for result in s["policies"].values():
                    m = result["metrics"]
                    self.assertEqual(m["offered"], sum(m[k] for k in ("rejected", "expired", "queued", "running", "completed", "failed")))
                    self.assertEqual(m["offered"], sum(t["offered"] for t in result["tenants"].values()))
                    self.assertLessEqual(m["on_time"], m["with_token"])
                    self.assertLessEqual(m["with_token"], m["admitted"])
                    self.assertLessEqual(max(v["depth"] for v in result["queue"]), s["queue_limit"])
                a, b = (s["policies"][p]["requests"] for p in ("fifo", "deadline"))
                self.assertEqual([(r["id"], r["arrival_ms"], r["deadline_ms"]) for r in a],
                                 [(r["id"], r["arrival_ms"], r["deadline_ms"]) for r in b])

    def test_nearest_rank_ignores_no_values_but_not_tail(self):
        self.assertIsNone(nearest_rank([], 95))
        self.assertEqual(nearest_rank(range(1, 101), 95), 95)
        self.assertEqual(nearest_rank([10, 500], 95), 500)

    def test_baseline_same_and_outage_has_expected_regression_numbers(self):
        steady, burst, loss = export()["scenarios"]
        self.assertEqual(steady["policies"]["fifo"]["metrics"], steady["policies"]["deadline"]["metrics"])
        self.assertEqual([burst["policies"][p]["metrics"]["on_time"] for p in ("fifo", "deadline")], [27, 45])
        self.assertEqual([loss["policies"][p]["metrics"]["on_time"] for p in ("fifo", "deadline")], [17, 42])


if __name__ == "__main__":
    unittest.main()
