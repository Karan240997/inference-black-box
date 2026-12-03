import unittest
from importlib.util import find_spec

import numpy as np

from paged_kv.__main__ import bandwidth_summary, logical_kv_bytes
from paged_kv.reference import build_plan, fixture, materialized_reference
from paged_kv.runtime import bind, torch_sdpa


class BandwidthTests(unittest.TestCase):
    def test_logical_live_bytes_and_decimal_units(self):
        q, k, _, table, lengths = fixture(3, 4, 2, 32, 16, 21, 9)
        plan = build_plan(table, lengths, k.shape, q.shape)
        self.assertEqual(logical_kv_bytes(plan, 2), (21 + 10) * 2 * 32 * 2 * 2)
        report = bandwidth_summary([1., 3.], 200_000_000, 400.)
        self.assertEqual(report["logical_kv_gbps_at_p50"], 100.)
        self.assertEqual(report["logical_kv_pct_of_peak"], 25.)


@unittest.skipUnless(find_spec("torch"), "requires PyTorch with native SDPA GQA")
class SDPATests(unittest.TestCase):
    def test_paged_sdpa_against_reference(self):
        import torch

        for length, kv_heads in [(37, 2), (37, 4), (0, 1)]:
            with self.subTest(length=length, kv_heads=kv_heads):
                q, k, v, table, lengths = fixture(4, 4, kv_heads, 32, 16, length, 91)
                plan = build_plan(table, lengths, k.shape, q.shape)
                # Poison slots unused by every request, accounting for shared prefixes.
                live = np.zeros((k.shape[0], 16), dtype=bool)
                for row, n in zip(table, lengths):
                    for token in range(n):
                        live[row[token // 16], token % 16] = True
                for cache in (k, v):
                    np.copyto(cache, np.nan, where=~live[:, None, :, None])
                expected = materialized_reference(q, k, v, plan)
                actual = torch_sdpa(*(torch.from_numpy(x) for x in (q, k, v)), bind(plan, "cpu"))
                np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-5, atol=1e-6)
