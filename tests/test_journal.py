from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import unittest

from inference_black_box.journal import ReceiptJournal, decode, encode
from inference_black_box.replay import make_scenario, run, snapshot


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "trace.sqlite"
        self.journal = ReceiptJournal(self.path)
        self.scenario = make_scenario("worker_loss")
        self.events = run(self.scenario, "deadline")
        self.deliveries = list(enumerate(map(encode, self.events)))

    def test_process_reopen_and_replay_after_commit_before_ack(self):
        first, after = self.deliveries[:13], self.deliveries[13:]
        self.assertEqual(self.journal.append(first)["receipts"], 13)
        recovered = ReceiptJournal(self.path)
        self.assertEqual(recovered.append(first), {"receipts": 0, "logical_events": 0, "repeated_offsets": 13})
        self.assertEqual(recovered.append(after)["receipts"], len(after))
        self.assertEqual(recovered.append([(len(self.events), first[0][1])])["logical_events"], 0)
        self.assertEqual(recovered.read_prefix(len(self.events) + 1), self.events)

    def test_incomplete_prefix_fails_closed_and_recovers(self):
        copy = self.deliveries[1:]
        random.Random(17).shuffle(copy)
        self.journal.append(copy)
        with self.assertRaisesRegex(ValueError, "incomplete transport prefix"):
            self.journal.read_prefix(len(self.events))
        self.journal.append([self.deliveries[0]])
        recovered = self.journal.read_prefix(len(self.events))
        self.assertEqual(snapshot(self.scenario.requests, recovered, 1730),
                         snapshot(self.scenario.requests, self.events, 1730))

    def test_collision_at_offset_rolls_back_earlier_valid_insert_in_same_batch(self):
        self.journal.append(self.deliveries[:1])
        with self.assertRaisesRegex(ValueError, "offset collision"):
            self.journal.append([self.deliveries[1], (0, self.deliveries[2][1])])
        self.assertEqual(self.journal.read_prefix(1), self.events[:1])
        with self.assertRaises(ValueError):
            self.journal.read_prefix(2)

    def test_conflicting_logical_event_at_new_offset_is_rejected(self):
        self.journal.append(self.deliveries[:1])
        with self.assertRaisesRegex(ValueError, "logical event collision"):
            self.journal.append([(1, encode(replace(self.events[0], reason="mutated")))])
        with self.assertRaises(ValueError):
            self.journal.read_prefix(2)

    def test_canonical_encoding_rejects_malformed_and_equivalent_noncanonical_bytes(self):
        payload = self.deliveries[0][1]
        self.assertEqual(decode(payload), self.events[0])
        for data in (b'"not an object"', b'{broken', payload + b' ', b'\xff'):
            with self.assertRaises(ValueError):
                decode(data)


if __name__ == "__main__":
    unittest.main()
