import unittest

import numpy as np

from paged_kv.reference import build_plan, fixture, materialized_reference, split_reference


class DecodeReferenceTests(unittest.TestCase):
    def check_parity(self, query, key, value, table, lengths, **options):
        plan = build_plan(table, lengths, key.shape, query.shape, **options)
        reference = materialized_reference(query, key, value, plan)
        actual = split_reference(query, key, value, plan)
        np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=1e-12)
        return actual, plan

    def check_case(self, batch=3, q_heads=8, kv_heads=2, dim=64, page=16, length=259, **options):
        return self.check_parity(*fixture(batch, q_heads, kv_heads, dim, page, length, 7), **options)

    def test_partial_tail_and_ragged_batch(self):
        output, plan = self.check_case(pages_per_split=2)
        self.assertEqual(plan.splits, 9)
        self.assertEqual(plan.scratch_bytes, 57024)
        np.testing.assert_array_equal(output[2], np.zeros((8, 64)))

    def test_all_empty_with_no_page_table_columns(self):
        output, plan = self.check_case(length=0)
        self.assertEqual(plan.page_table.shape, (3, 1))
        np.testing.assert_array_equal(output, np.zeros(plan.query_shape))

    def test_layout_matrix(self):
        for dim in (32, 64, 128):
            for page in (16, 32):
                for q_heads, kv_heads in ((4, 1), (4, 4)):
                    with self.subTest(dim=dim, page=page, q_heads=q_heads, kv_heads=kv_heads):
                        self.check_case(q_heads=q_heads, kv_heads=kv_heads, dim=dim, page=page, length=66)

    def test_uniform_logits_have_hand_computable_mean(self):
        query = np.zeros((1, 2, 32), dtype=np.float32)
        key = np.zeros((1, 1, 16, 32), dtype=np.float32)
        value = np.full_like(key, np.nan)
        value[0, 0, :3] = np.array([1, 3, 5])[:, None]
        actual, _ = self.check_parity(query, key, value, [[0]], [3])
        np.testing.assert_array_equal(actual, np.full((1, 2, 32), 3.0))

    def test_running_max_moves_across_splits(self):
        query = np.ones((1, 1, 32), dtype=np.float32)
        key = np.ones((4, 1, 16, 32), dtype=np.float32)
        value = np.zeros_like(key)
        for page in range(4):
            key[page] *= page * 500
            value[page] = page
        result, _ = self.check_parity(query, key, value, [[0, 1, 2, 3]], [64], pages_per_split=1)
        np.testing.assert_array_equal(result, np.full((1, 1, 32), 3.0))

    def test_seeded_fixture_shares_prefix_and_reorders_physical_pages(self):
        _, _, _, table, lengths = fixture(3, 8, 2, 64, 16, 259, 7)
        self.assertEqual(table[0, 0], table[1, 0])
        self.assertNotEqual(table[0, :17].tolist(), sorted(table[0, :17].tolist()))
        self.assertEqual(lengths.tolist(), [259, 129, 0])

    def test_invalid_active_metadata_fails_before_launch(self):
        query, key, _, table, lengths = fixture(3, 8, 2, 64, 16, 259, 7)
        table[0, 0] = key.shape[0]
        with self.assertRaisesRegex(ValueError, "active page id"):
            build_plan(table, lengths, key.shape, query.shape)
        with self.assertRaisesRegex(ValueError, "length exceeds"):
            build_plan(table, [1, 3, 1000], key.shape, query.shape)

    def test_inactive_metadata_can_be_stale(self):
        query, key, value, table, lengths = fixture(3, 8, 2, 64, 16, 259, 7)
        table[2] = np.iinfo(np.int32).max
        _, plan = self.check_parity(query, key, value, table, lengths)
        np.testing.assert_array_equal(plan.page_table[2], np.zeros(17))
        self.assertFalse(plan.page_table.flags.writeable)
        self.assertFalse(plan.lengths.flags.writeable)

    def test_plan_uses_sm_count_to_expose_parallel_work(self):
        _, plan = self.check_case(batch=1, length=4097, sm_count=120)
        self.assertEqual(plan.pages_per_split, 9)
        self.assertEqual(plan.splits, 29)

    def test_split_override_respects_merge_limit(self):
        with self.assertRaisesRegex(ValueError, "split count"):
            build_plan(np.zeros((1, 129), dtype=np.int32), [2064], (1, 1, 16, 32), (1, 1, 32), pages_per_split=1)


if __name__ == "__main__":
    unittest.main()
